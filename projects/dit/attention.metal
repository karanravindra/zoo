// TiTok: unmasked, noncausal attention with 64 channels per head. Scalar and
// KEYS are specialized by mps_attention.py. One SIMD group owns eight rows.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
using Tile = simdgroup_matrix<Scalar, 8, 8>;
using Acc = simdgroup_float8x8;
constant int tiles = KEYS / 8;

// Input tensors are B,H,N,64 views (including packed QKV and post-RoPE).
// The stride triples are in elements. Output is packed B,N,H,64.
inline device const Scalar* head(device const Scalar* x, constant ulong* strides, uint b, uint h) {
    return x + b * strides[0] + h * strides[1];
}

inline void store(Acc x, device Scalar* dest, uint stride) {
    Tile y;
    y.thread_elements()[0] = Scalar(x.thread_elements()[0]);
    y.thread_elements()[1] = Scalar(x.thread_elements()[1]);
    simdgroup_store(y, dest, stride);
}

// Each lane owns two columns. Lanes differing in bits 0 and 3 share a row.
inline float row_sum(float x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}

// Forward: P = softmax(Q K^T / 8), O = P V.
// Backward: dP = dO V^T, dS = softmax_backward(dP, P) / 8, dQ = dS K.
// Fuse both products and the row operation. Only P (or dS) leaves registers.
template<bool backward>
inline void rows(device const Scalar* a, uint sa, device const Scalar* b, uint sb,
                 device const Scalar* c, uint sc, device const float* saved,
                 device float* weights, device Scalar* out, uint so) {
    Tile left[8];
    for (int d = 0; d < 8; ++d)
        simdgroup_load(left[d], a + 8*d, sa);
    Acc scores[tiles];
    float maximum = -INFINITY;
    float sum = 0;
    for (int j = 0; j < tiles; ++j) {
        Acc s = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (int d = 0; d < 8; ++d) {
            Tile right;
            simdgroup_load(right, b + 8*j*sb + 8*d, sb, ulong2(0), true);
            simdgroup_multiply_accumulate(s, left[d], right, s);
        }
        if (backward) {
            Acc p;
            simdgroup_load(p, saved + 8*j, KEYS);
            for (int i = 0; i < 2; ++i)
                sum += p.thread_elements()[i] * s.thread_elements()[i];
        } else {
            maximum = max(maximum, max(s.thread_elements()[0], s.thread_elements()[1]));
        }
        scores[j] = s;
    }
    if (!backward) {
        maximum = max(maximum, simd_shuffle_xor(maximum, 1));
        maximum = max(maximum, simd_shuffle_xor(maximum, 8));
        for (int j = 0; j < tiles; ++j) {
            for (int i = 0; i < 2; ++i) {
                float e = exp2((scores[j].thread_elements()[i] - maximum) * (M_LOG2E_F / 8));
                scores[j].thread_elements()[i] = e;
                sum += e;
            }
        }
    }
    sum = row_sum(sum);
    Acc result[8];
    for (int d = 0; d < 8; ++d)
        result[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (int j = 0; j < tiles; ++j) {
        Acc s = scores[j];
        if (backward) {
            Acc p;
            simdgroup_load(p, saved + 8*j, KEYS);
            for (int i = 0; i < 2; ++i)
                s.thread_elements()[i] = (s.thread_elements()[i] - sum) * p.thread_elements()[i] * 0.125f;
        } else {
            for (int i = 0; i < 2; ++i)
                s.thread_elements()[i] /= sum;
        }
        simdgroup_store(s, weights + 8*j, KEYS);
        for (int d = 0; d < 8; ++d) {
            Tile right;
            simdgroup_load(right, c + 8*j*sc + 8*d, sc);
            simdgroup_multiply_accumulate(result[d], s, right, result[d]);
        }
    }
    for (int d = 0; d < 8; ++d)
        store(result[d], out + 8*d, so);
}

kernel void attention(device const Scalar* q, device const Scalar* k, device const Scalar* v,
                      device Scalar* out, device float* p, constant ulong* args,
                      uint id [[threadgroup_position_in_grid]]) {
    uint n = args[0], heads = args[1], bh = id / (n / 8), r = (id * 8) % n;
    uint b = bh / heads, h = bh % heads;
    rows<false>(head(q, args+2, b, h) + r*args[4], args[4], head(k, args+5, b, h), args[7],
                head(v, args+8, b, h), args[10], nullptr, p + (bh*n+r)*KEYS,
                out + ((b*n+r)*heads+h)*64, heads*64);
}

kernel void query_grad(device const Scalar* g, device const Scalar* k, device const Scalar* v,
                       device const float* p, device Scalar* dq, device float* ds, constant ulong* args,
                       uint id [[threadgroup_position_in_grid]]) {
    uint n = args[0], heads = args[1], bh = id / (n / 8), r = (id * 8) % n;
    uint b = bh / heads, h = bh % heads, offset = ((b*n+r)*heads+h)*64;
    rows<true>(g + offset, heads*64, head(v, args+8, b, h), args[10], head(k, args+5, b, h), args[7],
               p + (bh*n+r)*KEYS, ds + (bh*n+r)*KEYS, dq + offset, heads*64);
}

// Key-major traversal: dK = dS^T Q and dV = P^T dO, with no atomics.
kernel void kv_grad(device const Scalar* q, device const Scalar* g, device const float* p,
                    device const float* ds, device Scalar* dk, device Scalar* dv, constant ulong* args,
                    uint id [[threadgroup_position_in_grid]]) {
    uint n = args[0], heads = args[1], bh = id / tiles, r = (id * 8) % KEYS;
    uint b = bh / heads, h = bh % heads, stride = heads*64;
    q = head(q, args+2, b, h);
    g += (b*n*heads+h)*64;
    Acc ak[8], av[8];
    for (int d = 0; d < 8; ++d)
        ak[d] = av[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint i = 0; i < n; i += 8) {
        Acc s, prob;
        simdgroup_load(s, ds + (bh*n+i)*KEYS+r, KEYS, ulong2(0), true);
        simdgroup_load(prob, p + (bh*n+i)*KEYS+r, KEYS, ulong2(0), true);
        for (int d = 0; d < 8; ++d) {
            Tile x, y;
            simdgroup_load(x, q + i*args[4]+8*d, args[4]);
            simdgroup_load(y, g + i*stride+8*d, stride);
            simdgroup_multiply_accumulate(ak[d], s, x, ak[d]);
            simdgroup_multiply_accumulate(av[d], prob, y, av[d]);
        }
    }
    uint offset = ((b*KEYS+r)*heads+h)*64;
    for (int d = 0; d < 8; ++d) {
        store(ak[d], dk + offset + 8*d, stride);
        store(av[d], dv + offset + 8*d, stride);
    }
}

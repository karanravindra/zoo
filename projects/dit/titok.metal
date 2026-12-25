// Eager TiTok training, Apple Silicon. Mixed precision: float residual stream
// and normalization, bfloat linear/conv outputs, float reductions.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Rotate packed Q or K directly into dense BHND. Backward is the transpose.
kernel void rotate_pairs(device const bfloat* x, device const float* cosine, device const float* sine,
                         device bfloat* y, constant ulong* layout, uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    uint heads = layout[0], tokens = layout[1];
    uint row = i / 32, d = i % 32, n = row % tokens, bh = row / tokens;
    ulong src = (bh/heads)*layout[2] + (bh%heads)*layout[3] + n*layout[4] + d;
    bfloat a = x[src], b = x[src+32], c = bfloat(cosine[n*32+d]), s = bfloat(sine[n*32+d]);
    if (layout[5]) s = -s;
    y[row*64+d] = a*c - b*s;
    y[row*64+d+32] = b*c + a*s;
}

// Prediction is packed NHWC; target is contiguous NCHW. Read each once,
// saving only the sign for backward. The scalar loss is accumulated in fp32.
kernel void rgb_l1(device const bfloat* pred, device const float* target,
                   device bfloat* signs, device float* partial, constant uint& pixels,
                   uint p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint base = (p/pixels)*(3*pixels) + p%pixels;
    float total = 0;
    for (uint c = 0; c < 3; ++c) {
        float diff = float(pred[3*p+c]) - target[base+c*pixels];
        total += abs(diff);
        signs[3*p+c] = bfloat(sign(diff));
    }
    total = simd_sum(total);
    if (!lane) partial[p/32] = total;
}

// One SIMD group per 128-wide row. In standalone mode x is already the residual.
kernel void rms(device const float4* x, device const bfloat4* branch, device const float4* weight,
                device float4* residual, device float4* y, constant uint& add,
                uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float4 z = x[i];
    if (add) {
        z += float4(branch[i]);
        residual[i] = z;
    }
    float inv = rsqrt(simd_sum(dot(z, z)) / 128.f + 1e-6f);
    y[i] = (z * inv) * weight[lane];
}

kernel void rms_grad(device const float4* z, device const float4* weight, device const float4* dy,
                     device const float4* dr, device float4* dx, device bfloat4* db, device float4* dw,
                     constant uint& add, uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float4 x = z[i], g = dy[i];
    float inv = rsqrt(simd_sum(dot(x, x)) / 128.f + 1e-6f);
    float4 normalized = x * inv;
    dw[i] = g * normalized;
    float4 grad = g * weight[lane];
    grad = (grad - normalized * (simd_sum(dot(normalized, grad)) / 128.f)) * inv;
    if (add) {
        grad += dr[i];
        db[i] = bfloat4(grad);
    }
    dx[i] = grad;
}

// Single packed projection [gate | up]; match the two bf16 rounding points
// of silu(gate) * up while avoiding a materialized activation.
kernel void gate(device const bfloat* x, device bfloat* y, constant uint& width,
                 uint i [[thread_position_in_grid]]) {
    uint j = i + (i / width) * width;
    float a = float(x[j]);
    y[i] = bfloat(a / (1.f + exp(-a))) * x[j + width];
}

kernel void gate_grad(device const bfloat* x, device const bfloat* dy, device bfloat* dx,
                      constant uint& width, uint i [[thread_position_in_grid]]) {
    uint j = i + (i / width) * width;
    float a = float(x[j]), sigmoid = 1.f / (1.f + exp(-a));
    dx[j] = bfloat(float(dy[i] * x[j + width]) * sigmoid * (1.f + a * (1.f - sigmoid)));
    dx[j + width] = dy[i] * bfloat(a * sigmoid);
}

// Input and output are NHWC. PyTorch PixelShuffle stores channel c and
// subpixel s at 4*c+s. Compute the inverse permutation directly in backward.
inline uint shuffled(uint i, uint width, uint channels) {
    uint p = i / (4 * channels), s = i % 4;
    uint dst = ((2 * (p / width) + s / 2) * width + p % width) * 2 + s % 2;
    return dst * channels + (i / 4) % channels;
}

kernel void shuffle_silu(device const bfloat* z, device bfloat* y, constant uint& width,
                         constant uint& channels, uint i [[thread_position_in_grid]]) {
    float a = float(z[i]);
    y[shuffled(i, width, channels)] = bfloat(a / (1.f + exp(-a)));
}

kernel void activation_grad(device const bfloat* z, device const bfloat* dy, device bfloat* dz,
                            constant uint& width, constant uint& channels, uint i [[thread_position_in_grid]]) {
    uint j = width ? shuffled(i, width, channels) : i;
    float a = float(z[i]), s = 1.f / (1.f + exp(-a));
    dz[i] = bfloat(float(dy[j]) * s * (1.f + a * (1.f - s)));
}

// Narrow 3x3 convolutions. Reuse each weight tile across four rows, or
// reuse the same inputs for the four output phases of a 2x upsample.
// RGB uses three columns of an 8x8 tile; weights are contiguous OHWI.
using Tile = simdgroup_matrix<bfloat, 8, 8>;
using Acc = simdgroup_float8x8;
template<int inC, int outC, bool up, bool residual>
inline void conv3(device const bfloat* x, device const bfloat* w, device const bfloat* bias,
                  device const bfloat* skip, device bfloat* y, device bfloat* pre,
                  uint height, uint width, uint group, uint lane) {
    constexpr int phases = up ? 4 : 1;
    constexpr int blocks = (outC + 7) / 8;
    constexpr int rows = up ? 1 : 4;
    uint p = group * (8 * rows);
    uint row = (lane >> 4) * 4 + (lane & 6) / 2, col = (lane & 8) / 2 + (lane & 1) * 2;
    int py = (p / width) % height, px = p % width;
    Acc acc[blocks * phases * rows];
    for (int o = 0; o < blocks * phases * rows; ++o)
        acc[o] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (int tap = 0; tap < 9; ++tap) {
        int dy = tap / 3 - 1, dx = tap % 3 - 1;
        if (uint(py + dy) >= height) continue;
        for (int c = 0; c < inC; c += 8) {
            Tile a[rows];
            for (int r = 0; r < rows; ++r) {
                int src = (int(p + 8*r) + dy * int(width) + dx) * inC;
                if (inC == 16 && px+dx+8*r >= 0 && px+dx+8*r+8 <= int(width)) {
                    simdgroup_load(a[r], x+src+c, inC);
                } else {
                    for (int i = 0; i < 2; ++i)
                        a[r].thread_elements()[i] = uint(px + 8*r + row + dx) < width && c+col+i < inC
                            ? x[src+row*inC+c+col+i] : bfloat(0);
                }
            }
            for (int j = 0; j < blocks * phases; ++j) {
                int o = j / phases, phase = j % phases;
                Tile b;
                if (inC == 16 && outC == 16) {
                    simdgroup_load(b, w + ((8*o*phases+phase)*9 + tap)*inC+c, phases*9*inC, ulong2(0), true);
                } else {
                    for (int i = 0; i < 2; ++i) {
                        uint oc = o*8+col+i;
                        b.thread_elements()[i] = oc < outC && c+row < inC ? w[(oc*9+tap)*inC+c+row] : bfloat(0);
                    }
                }
                for (int r = 0; r < rows; ++r)
                    simdgroup_multiply_accumulate(acc[j*rows+r], a[r], b, acc[j*rows+r]);
            }
        }
    }
    for (int j = 0; j < blocks * phases * rows; ++j) {
        uint phase = (j / rows) % phases, o = j / (rows*phases), r = (j % rows)*8 + row;
        uint dst = up ? ((2*(p/width)+phase/2)*width+p%width+r)*2+phase%2 : p+r;
        for (int i = 0; i < 2; ++i) {
            uint oc = o*8 + col + i;
            if (oc >= outC) continue;
            uint idx = dst*outC+oc, k = oc*phases+phase;
            bfloat z = bfloat(acc[j].thread_elements()[i] + float(bias[k]));
            if (outC == 16) {
                pre[(p+r)*outC*phases+k] = z;
                y[idx] = bfloat(float(z) / (1.f + exp(-float(z))));
            } else {
                y[idx] = residual ? skip[idx]+z : z;
            }
        }
    }
}

#define CONV(name, ci, co, up, skip) \
kernel void name(device const bfloat* x, device const bfloat* w, device const bfloat* bias, \
                 device const bfloat* r, device bfloat* y, device bfloat* pre, \
                 constant uint& h, constant uint& width, \
                 uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    conv3<ci, co, up, skip>(x, w, bias, r, y, pre, h, width, group, lane); \
}
CONV(rgb_in, 3, 16, false, false)
CONV(hidden, 16, 16, false, false)
CONV(upsample, 16, 16, true, false)
CONV(rgb_out, 16, 3, false, false)
CONV(rgb_skip, 16, 3, false, true)

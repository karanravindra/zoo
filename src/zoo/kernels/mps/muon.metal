// Batched Muon for matrices with a side of 128 (a width-128 transformer). Work in [128, cols] orientation
// throughout. Gram and polynomial are symmetric: compute ten 32x32 tiles,
// mirroring off-diagonal tiles instead of evaluating all sixteen.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
using Tile = simdgroup_matrix<bfloat, 8, 8>;
using Acc = simdgroup_float8x8;

enum Operation { Gram, Polynomial, Update };

template<Operation op>
inline void product(device const bfloat* a, device const bfloat* b, device bfloat* dst,
                    uint cols, float alpha, float beta, uint group) {
    uint width = op == Update ? cols : 128;
    uint count = op == Update ? width / 8 : 10;
    uint batch = group / count, tile = group % count;
    uint r, c;
    if (op == Update) {
        r = (tile / (width/32)) * 32;
        c = (tile % (width/32)) * 32;
    } else {
        uint row = uint(tile >= 1) + uint(tile >= 3) + uint(tile >= 6);
        r = row * 32;
        c = (tile - row*(row+1)/2) * 32;
    }
    uint depth = op == Gram ? cols : 128;
    a += batch*128*depth;
    b += batch*128*(op == Gram ? depth : width);
    dst += batch*128*width;
    Acc acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint k = 0; k < depth; k += 8) {
        Tile right[4];
        for (int j = 0; j < 4; ++j) {
            if (op == Gram)
                simdgroup_load(right[j], b+(c+8*j)*depth+k, depth, ulong2(0), true);
            else
                simdgroup_load(right[j], b+k*width+c+8*j, width);
        }
        for (int i = 0; i < 4; ++i) {
            Tile left;
            simdgroup_load(left, a+(r+8*i)*depth+k, depth);
            for (int j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], left, right[j], acc[i][j]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            uint offset = (r+8*i)*width+c+8*j;
            Tile y;
            if (op != Gram) simdgroup_load(y, b+offset, width);
            for (int t = 0; t < 2; ++t) {
                float val = acc[i][j].thread_elements()[t];
                // MPS baddbmm rounds both scalar coefficients to the input dtype.
                if (op != Gram) val = float(bfloat(alpha))*val + float(bfloat(beta))*float(y.thread_elements()[t]);
                y.thread_elements()[t] = bfloat(val);
            }
            simdgroup_store(y, dst+offset, width);
            if (op != Update && r != c)
                simdgroup_store(y, dst+(c+8*j)*width+r+8*i, width, ulong2(0), true);
        }
    }
}

kernel void gram(device const bfloat* x, device bfloat* g, constant uint& cols,
                 uint group [[threadgroup_position_in_grid]]) {
    product<Gram>(x, x, g, cols, 1, 0, group);
}

kernel void polynomial(device const bfloat* g, device bfloat* p, constant float& b, constant float& c,
                       uint group [[threadgroup_position_in_grid]]) {
    product<Polynomial>(g, g, p, 128, c, b, group);
}

kernel void update(device const bfloat* p, device const bfloat* x, device bfloat* y,
                   constant uint& cols, constant float& a, uint group [[threadgroup_position_in_grid]]) {
    product<Update>(p, x, y, cols, 1, a, group);
}

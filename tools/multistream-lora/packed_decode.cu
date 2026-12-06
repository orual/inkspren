#include "dense_dequant.h"
#include "routed_codebooks.h"
#include "routed_gu_layout.h"
#ifdef INK_FAST_WMMA
#include "gpu_compat.h"
#endif

namespace {
using namespace ink_quant;
using namespace ink_routed_gu;

__device__ __forceinline__ float half_at(const uint8_t *p) {
    return __half2float(__ushort_as_half(uint16_t(le16(p))));
}

template<class Block>
__device__ __forceinline__ ScaleMin block_scale(const Block &b, uint j) {
    if constexpr (std::is_same_v<Block, block_q5_K>) {
        return q5k_scale_min(b, j, __half2float(b.d), __half2float(b.dmin));
    } else {
        const auto *s = b.scales;
        const uint scale = j < 4 ? s[j] & 63u : (s[j + 4] & 15u) | (s[j - 4] >> 6u) << 4u;
        const uint minimum = j < 4 ? s[j + 4] & 63u : (s[j + 4] >> 4u) | (s[j] >> 6u) << 4u;
        return {__half2float(b.d) * scale, __half2float(b.dmin) * minimum};
    }
}

template<class Block>
__device__ __forceinline__ float decode_k(const uint8_t *src, uint at) {
    const auto &b = reinterpret_cast<const Block *>(src)[at / QK_K];
    const uint j = (at % QK_K) / 32, i = at % 32;
    if constexpr (std::is_same_v<Block, block_q6_K>) {
        const uint side = j / 4, g = j % 4;
        const uint lo = b.ql[64 * side + 32 * (g % 2) + i];
        const uint hi = b.qh[32 * side + i];
        const uint q = ((lo >> (4 * (g / 2))) & 15) | (((hi >> (2 * g)) & 3) << 4);
        return (float(q) - 32) * (__half2float(b.d) * b.scales[2 * j + i / 16]);
    } else {
        const auto sm = block_scale(b, j);
        uint code = (b.qs[32 * (j / 2) + i] >> (4 * (j % 2))) & 15;
        if constexpr (std::is_same_v<Block, block_q5_K>) code |= ((b.qh[i] >> j) & 1) << 4;
        return sm.scale * code - sm.min;
    }
}

template<Format F>
__device__ __forceinline__ float decode_iq(const uint8_t *src, uint at) {
    const auto *b = src + at / block_cols * block_bytes<F>;
    const uint i = at % 8;
    const auto code = unpack<F>(b, at % block_cols / 8);
    uint word;
    if constexpr (F == Format::iq3_xxs) word = grid_iq3_xxs[(code.grid >> (8 * (i / 4))) & 255];
    else if constexpr (F == Format::iq2_xxs) word = uint32_t(grid_iq2_xxs[code.grid] >> (32 * (i / 4)));
    else if constexpr (F == Format::iq2_xs) word = uint32_t(grid_iq2_xs[code.grid] >> (32 * (i / 4)));
    else word = uint32_t(grid_iq2_s[code.grid] >> (32 * (i / 4)));
    return scale<F>(half_at(b), code.twice_scale) * level(word, code.signs, i);
}

template<int Type>
__device__ __forceinline__ float value_at(const uint8_t *s, uint i) {
    if constexpr (Type == 0) return reinterpret_cast<const float *>(s)[i];
    if constexpr (Type == 1) return half_at(s + i * 2);
    if constexpr (Type == 30) return __uint_as_float(le16(s + i * 2) << 16);
    if constexpr (Type == 8) {
        const auto &b = reinterpret_cast<const block_q8_0 *>(s)[i / QK8_0];
        return __half2float(b.d) * b.qs[i % QK8_0];
    }
    if constexpr (Type == 12) return decode_k<block_q4_K>(s, i);
    if constexpr (Type == 13) return decode_k<block_q5_K>(s, i);
    if constexpr (Type == 14) return decode_k<block_q6_K>(s, i);
    if constexpr (Type == 16) return decode_iq<Format::iq2_xxs>(s, i);
    if constexpr (Type == 17) return decode_iq<Format::iq2_xs>(s, i);
    if constexpr (Type == 18) return decode_iq<Format::iq3_xxs>(s, i);
    if constexpr (Type == 22) return decode_iq<Format::iq2_s>(s, i);
    if constexpr (Type == 20) {
        const auto *b = s + i / 32 * down_block_bytes<Down::iq4_nl>;
        return half_at(b) * levels_iq4_nl[iq4_nl_code(b, i % 32)];
    }
    if constexpr (Type == 40) {
        const auto *b = s + i / 64 * down_block_bytes<Down::nvfp4>;
        const uint c = i % 64;
        return nvfp4_scale(b[c / 16]) * nvfp4_level(nvfp4_code(b, c));
    }
}

template<int Type>
__device__ __forceinline__ void decode(const uint8_t *src, float *out, uint count) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = value_at<Type>(src, i);
}

// X is [rows, depth]; W is [outputs, inputs] in GGUF row order. Both cases
// stage one coalesced tile from W and use FP32 accumulation.
template<int Type>
__device__ __forceinline__ float tile_weight(const void *w, uint index) {
    if constexpr (Type < 0) return static_cast<const float *>(w)[index];
    else return value_at<Type>(static_cast<const uint8_t *>(w), index);
}

constexpr uint PROJECT_TILE = 16;

template<bool InputGrad, int Type = -1>
__device__ __forceinline__ void project_tile(const float *x, const void *w, float *out,
                                             uint first, uint rows, uint inputs, uint outputs) {
    constexpr uint Tile = PROJECT_TILE;
    const uint tx = threadIdx.x, ty = threadIdx.y;
    const uint depth = InputGrad ? outputs : inputs, width = InputGrad ? inputs : outputs;
#ifdef INK_FAST_WMMA
    // 4-wave FP16->FP32 hardware WMMA over K_STEP=64 (16x16 output tile, same block (16,16) ABI).
    constexpr uint K_STEP = 64;
    __shared__ _Float16 a_h[Tile][K_STEP + 8];
    __shared__ _Float16 b_h[Tile][K_STEP + 8];
    __shared__ float acc_lds[4][Tile][Tile + 1];
    const uint tid = ty * Tile + tx;
    const uint wave = tid >> 5, lane = tid & 31u;
    const uint col_lane = lane & 15u, plane = lane >> 4;
    const uint col0 = blockIdx.x * Tile;
    const uint lr = tid >> 4, lc0 = (tid & 15u) * 4u;
    F32x8 acc = {};
    for (uint k = 0; k < depth; k += K_STEP) {
        const uint a_row = first + lr;
        const bool a_row_ok = a_row < rows;
        const uint b_wrow = col0 + lr;
        const bool b_col_ok = b_wrow < width;
#pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            const uint kk = k + lc0 + j;
            const bool k_ok = kk < depth;
            a_h[lr][lc0 + j] = (a_row_ok && k_ok)
                ? static_cast<_Float16>(x[size_t(a_row) * depth + kk])
                : static_cast<_Float16>(0.0f);
            if constexpr (InputGrad) {
                b_h[lr][lc0 + j] = (b_col_ok && k_ok)
                    ? static_cast<_Float16>(tile_weight<Type>(w, size_t(kk) * inputs + b_wrow))
                    : static_cast<_Float16>(0.0f);
            } else {
                b_h[lr][lc0 + j] = (b_col_ok && k_ok)
                    ? static_cast<_Float16>(tile_weight<Type>(w, size_t(b_wrow) * inputs + kk))
                    : static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();
        if (wave < 4u) {
            const uint k_off = wave * 16u;
            const WmmaF16Frag bf = ink_wmma_f16_from_planes(
                [&](uint32_t pl) {
                    F16x8 v;
                    ink_memcpy(&v, &b_h[col_lane][k_off + pl * 8u], sizeof(v));
                    return v;
                },
                plane);
            const WmmaF16Frag af = ink_wmma_f16_from_planes(
                [&](uint32_t pl) {
                    F16x8 v;
                    ink_memcpy(&v, &a_h[col_lane][k_off + pl * 8u], sizeof(v));
                    return v;
                },
                plane);
            // C[m=col_idx, n=row_idx] = sum_k B[col_idx, k] * A[row_idx, k]
            acc = ink_wmma_f16_native(bf, af, acc);
        }
        __syncthreads();
    }
    if (wave < 4u) {
        acc = ink_wmma_finish(acc);
        const uint m0 = plane * 8u;
#pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            acc_lds[wave][col_lane][m0 + i] = acc[i];
        }
    }
    __syncthreads();
    const uint row = first + ty, col = col0 + tx;
    if (row < rows && col < width) {
        out[size_t(row) * width + col] =
            acc_lds[0][ty][tx] + acc_lds[1][ty][tx] + acc_lds[2][ty][tx] + acc_lds[3][ty][tx];
    }
#else
    __shared__ float a[Tile][Tile], b[Tile][Tile + 1];
    const uint row = first + ty, col = blockIdx.x * Tile + tx;
    float sum = 0.0f, error = 0.0f;
    for (uint k = 0; k < depth; k += Tile) {
        a[ty][tx] = row < rows && k + tx < depth ? x[size_t(row) * depth + k + tx] : 0.0f;
        if constexpr (InputGrad) {
            b[ty][tx] = k + ty < depth && col < width ? tile_weight<Type>(w, (k + ty) * inputs + col) : 0.0f;
        } else {
            const uint wrow = blockIdx.x * Tile + ty;
            b[tx][ty] = wrow < width && k + tx < depth ? tile_weight<Type>(w, wrow * inputs + k + tx) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint i = 0; i < Tile; ++i) {
            // Recover product and addition roundoff separately. Some expert
            // weights span enough range for cancellation to dominate a dot.
            const float x_i = a[ty][i], w_i = b[i][tx];
            const float product = x_i * w_i;
            const float next = sum + product, z = next - sum;
            error += ((sum - (next - z)) + (product - z)) + fmaf(x_i, w_i, -product);
            sum = next;
        }
        __syncthreads();
    }
    if (row < rows && col < width) out[size_t(row) * width + col] = sum + error;
#endif
}
template<bool InputGrad, int Type = -1>
__device__ __forceinline__ void project(const float *x, const void *w, float *out,
                                        uint rows, uint inputs, uint outputs) {
    project_tile<InputGrad, Type>(x, w, out, blockIdx.y * PROJECT_TILE, rows, inputs, outputs);
}
} // namespace

#define INK_DECODE(Type) \
extern "C" __global__ void ink_decode_##Type(const uint8_t *src, float *dst, uint count) { \
    decode<Type>(src, dst, count); \
}
INK_DECODE(0)
INK_DECODE(1)
INK_DECODE(8)
INK_DECODE(12)
INK_DECODE(13)
INK_DECODE(14)
INK_DECODE(16)
INK_DECODE(17)
INK_DECODE(18)
INK_DECODE(20)
INK_DECODE(22)
INK_DECODE(30)
INK_DECODE(40)
#undef INK_DECODE

extern "C" __global__ void ink_packed_forward(const float *x, const float *w, float *out,
                                              uint rows, uint inputs, uint outputs) {
    project<false>(x, w, out, rows, inputs, outputs);
}

extern "C" __global__ void ink_packed_input_grad(const float *dy, const float *w, float *dx,
                                                 uint rows, uint inputs, uint outputs) {
    project<true>(dy, w, dx, rows, inputs, outputs);
}


#define INK_FUSED(Type) \
extern "C" __global__ void ink_packed_forward_##Type(const float *x, const uint8_t *w, float *y, \
                                                     uint rows, uint inputs, uint outputs) { \
    project<false, Type>(x, w, y, rows, inputs, outputs); \
} \
extern "C" __global__ void ink_packed_input_grad_##Type(const float *dy, const uint8_t *w, float *dx, \
                                                        uint rows, uint inputs, uint outputs) { \
    project<true, Type>(dy, w, dx, rows, inputs, outputs); \
}
INK_FUSED(8)
INK_FUSED(12)
INK_FUSED(13)
INK_FUSED(14)
INK_FUSED(16)
INK_FUSED(17)
INK_FUSED(18)
INK_FUSED(20)
INK_FUSED(22)
INK_FUSED(40)
#undef INK_FUSED

#include "routed_train_tiles.h"

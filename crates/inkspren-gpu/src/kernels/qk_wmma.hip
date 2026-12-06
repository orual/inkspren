#include "dense_dequant.h"
#include "cuda_dense_fp16.h"

namespace {
#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
using namespace ink_cuda_dense;

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q4_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 / 2;
    const auto sm = ink_quant::q4k_scale_min(b, j, d, dm);
    const uint l = k16 % 2 * 16 + frag;
    const auto get = [&](uint i) {
        const uint q = (b.qs[j / 2 * 32 + i] >> (j % 2 * 4)) & 15;
        return float(q) * sm.scale - sm.min;
    };
    return pair(get(l), get(l + 1));
}

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q5_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 / 2;
    const auto sm = ink_quant::q5k_scale_min(b, j, d, dm);
    const uint l = k16 % 2 * 16 + frag;
    const auto get = [&](uint i) {
        const uint lo = b.qs[j / 2 * 32 + i], hi = b.qh[i];
        const uint q = ((lo >> (j % 2 * 4)) & 15) | (((hi >> j) & 1) << 4);
        return float(q) * sm.scale - sm.min;
    };
    return pair(get(l), get(l + 1));
}

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q6_K &b, uint k16, uint frag, float d, float) {
    const uint n = k16 / 8, g = k16 / 2 % 4, l0 = k16 % 2 * 16;
    const float scale = d * float(b.scales[8 * n + 2 * g + l0 / 16]);
    const auto get = [&](uint i) {
        const uint lo = b.ql[64 * n + (g & 1) * 32 + i], hi = b.qh[32 * n + i];
        const uint q = ((lo >> (g / 2 * 4)) & 15) | (((hi >> (g * 2)) & 3) << 4);
        return (float(q) - 32.0f) * scale;
    };
    return pair(get(l0 + frag), get(l0 + frag + 1));
}

template<class Block>
__device__ __forceinline__ uint32_t dequant_pair(const Block &b, uint k16, uint frag, float d, float) {
    float w[2];
    ink_quant::lowbit_weights(b, k16 * 16 + frag, d, w);
    return pair(w[0], w[1]);
}

template<bool TwoTiles, class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane_id, const uchar *base, float *A) {
    const Lane lane(lane_id);
    const auto *w0 = reinterpret_cast<const Block *>(base + (row0 + lane.group) * s.row_bytes);
    const auto *w1 = reinterpret_cast<const Block *>(base + (row0 + lane.group + 8) * s.row_bytes);
    const float *x = A + (token + lane.group) * stride + s.in_off + lane.pair_k;
    Tile c, c2;
    for (uint k = 0; k < s.K; k += 256, ++w0, ++w1) {
        const float d0 = __half2float(w0->d), d1 = __half2float(w1->d);
        float dm0 = 0, dm1 = 0;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) {
            dm0 = __half2float(w0->dmin);
            dm1 = __half2float(w1->dmin);
        }
        // Keep each K16 dependent on the previous one without unrolling an
        // entire 256-column block into overlapping weight/activation lifetimes.
#pragma unroll 1
        for (uint i = 0; i < 16; ++i) {
            const uint f = lane.pair_k;
            const Weights w{dequant_pair(*w0, i, f, d0, dm0), dequant_pair(*w1, i, f, d1, dm1),
                            dequant_pair(*w0, i, f + 8, d0, dm0), dequant_pair(*w1, i, f + 8, d1, dm1)};
            const float *lo = x + k + i * 16, *hi = lo + 8 * stride;
            c.add(w, lo, hi);
            if constexpr (TwoTiles) c2.add(w, lo + 16 * stride, hi + 16 * stride);
        }
    }
    float *y = A + token * stride + s.out_off + row0;
    c.store(y, stride, lane);
    if constexpr (TwoTiles) c2.store(y + 16 * stride, stride, lane);
}
#else
__device__ __forceinline__ U8x8 bytes(const uchar *p) {
    U8x8 result;
    ink_memcpy(&result, p, sizeof(result));
    return result;
}

__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q4_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 >> 1;
    const auto sm = ink_quant::q4k_scale_min(b, j, d, dm);
    const uint l = (k16 & 1u) * 16u + frag;
    const U8x8 q = (bytes(b.qs + (j >> 1) * 32u + l) >> ((j & 1u) * 4u)) & 15;
    const F32x8 fq = ink_u8x8_to_f32x8(q);
    return ink_f32x8_to_f16x8(fq * sm.scale - sm.min);
}

// Within a K block all eight lanes' values belong to the same scale group.
__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q5_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 >> 1;
    const auto sm = ink_quant::q5k_scale_min(b, j, d, dm);
    const uint l = (k16 & 1u) * 16u + frag;
    const U8x8 lo = bytes(b.qs + (j >> 1) * 32u + l), hi = bytes(b.qh + l);
    const U8x8 q = ((lo >> ((j & 1u) * 4u)) & 15) | (((hi >> j) & 1) << 4);
    const F32x8 fq = ink_u8x8_to_f32x8(q);
    return ink_f32x8_to_f16x8(fq * sm.scale - sm.min);
}

__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q6_K &b, uint k16, uint frag, float d, float) {
    const uint n = k16 >> 3, g = (k16 >> 1) & 3u, l0 = (k16 & 1u) * 16u;
    const uint l = l0 + frag;
    const U8x8 lo = bytes(b.ql + 64u * n + (g & 1u) * 32u + l), hi = bytes(b.qh + 32u * n + l);
    const U8x8 q = ((lo >> ((g >> 1) * 4u)) & 15) | (((hi >> (g * 2u)) & 3) << 4);
    const F32x8 fq = ink_u8x8_to_f32x8(q) - 32.0f;
    const float scale = d * float(b.scales[8u * n + 2u * g + (l0 >> 4)]);
    return ink_f32x8_to_f16x8(fq * scale);
}

template<class Block>
__device__ __forceinline__ F16x8 fragment(const Block &b, uint k16, uint frag, float d, float) {
    float w[8];
    ink_quant::lowbit_weights(b, k16 * 16u + frag, d, w);
    F32x8 v;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) v[i] = w[i];
    return ink_f32x8_to_f16x8(v);
}

__device__ __forceinline__ uint4 activation_u4(const float *x) {
    const auto *p = reinterpret_cast<const float4 *>(x);
    const float4 lo = p[0], hi = p[1];
    F32x8 v;
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
    v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    return __builtin_bit_cast(uint4, ink_f32x8_to_f16x8(v));
}

// 4-tile (up to 64 tokens/CTA) LDS-staged FP16 WMMA on RDNA4:
// stages 4 K16 sub-blocks (64 cols) x NT tiles in 8 KB LDS so all 4 waves reuse FP16
// activations and every weight row is read half as often with ~100 VGPRs instead of 184.
template<uint NT, class Block>
__device__ __forceinline__ void project_lds(
    const Seg &s, uint stride, uint row0, uint token0, uint lane,
    const uchar *base, float *A, uint4 (&x_lds)[4][4][2][16]
) {
    const uint tid = threadIdx.x;
    const uint col = lane & 15u, plane = lane >> 4, frag = plane * 8u;
    const uint load_tok = tid >> 3;     // 0..15
    const uint load_kc = tid & 7u;      // 0..7 (4 k16 x 2 planes = 64 floats)
    const uint load_kl = load_kc >> 1;  // 0..3
    const uint load_pl = load_kc & 1u;  // 0..1

    const auto *w = reinterpret_cast<const Block *>(base + (row0 + col) * s.row_bytes);
    F32x8 c[NT]{};

    for (uint k = 0; k < s.K; k += 256u, ++w) {
        const float d = __half2float(w->d);
        float dm = 0.0f;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) {
            dm = __half2float(w->dmin);
        }
        #pragma unroll 1
        for (uint k_base = 0; k_base < 16u; k_base += 4u) {
            const float *xp = A + (token0 + load_tok) * stride + s.in_off + k + k_base * 16u + load_kc * 8u;
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                x_lds[load_kl][t][load_pl][load_tok] = activation_u4(xp + t * 16u * stride);
            }
            __syncthreads();

            #pragma unroll 1
            for (uint kl = 0; kl < 4u; ++kl) {
                const WmmaF16Frag wf = ink_wmma_prep_f16(fragment(*w, k_base + kl, frag, d, dm));
#if defined(__GFX10__)
                ink_wmma_f16_multi<NT>(
                    wf,
                    [&](uint32_t t, uint32_t pl) {
                        return __builtin_bit_cast(F16x8, x_lds[kl][t][pl][col]);
                    },
                    c);
#else
                #pragma unroll
                for (uint t = 0; t < NT; ++t) {
                    const WmmaF16Frag xf = ink_wmma_f16_from_planes(
                        [&](uint32_t pl) { return __builtin_bit_cast(F16x8, x_lds[kl][t][pl][col]); }, plane);
                    c[t] = ink_wmma_f16_native(wf, xf, c[t]);
                    __builtin_amdgcn_sched_barrier(0);
                }
#endif
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        c[t] = ink_wmma_finish(c[t]);
        float *y = A + (token0 + t * 16u + col) * stride + s.out_off + row0 + frag;
        ink_memcpy(y, &c[t], sizeof(c[t]));
    }
}

template<class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane, uint tokens, const uchar *base, float *A,
                                       uint4 (&x_lds)[4][4][2][16]) {
    const uint rem = tokens - token;
    if (rem >= 64u) project_lds<4, Block>(s, stride, row0, token, lane, base, A, x_lds);
    else if (rem >= 48u) project_lds<3, Block>(s, stride, row0, token, lane, base, A, x_lds);
    else if (rem >= 32u) project_lds<2, Block>(s, stride, row0, token, lane, base, A, x_lds);
    else project_lds<1, Block>(s, stride, row0, token, lane, base, A, x_lds);
}
#endif

#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
template<class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane, uint tokens, const uchar *base, float *A) {
    if (token + 32 <= tokens) project<true, Block>(s, stride, row0, token, lane, base, A);
    else project<false, Block>(s, stride, row0, token, lane, base, A);
}
#endif
} // namespace

#if defined(__GFX10__)
extern "C" __global__ __launch_bounds__(128, 1) void k_mv_qk_wmma(
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB,
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS,
    [[maybe_unused]] int *toks, INK_PACK_PARAM
) {
#else
INK_KERNEL(k_mv_qk_wmma) {
#endif
    (void)KV; (void)CS; (void)toks;
    const auto &batch = arg_view<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * 64 + threadIdx.x / 32 * 16;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint lane = threadIdx.x % 32;
#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
    const uint token = blockIdx.y * 32;
    if (s.wtype == 12) project<ink_quant::block_q4_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 13) project<ink_quant::block_q5_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 18) project<ink_quant::block_iq3_xxs>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 23) project<ink_quant::block_iq4_xs>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else project<ink_quant::block_q6_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
#else
    __shared__ uint4 x_lds[4][4][2][16];
    const uint token = blockIdx.y * 64u;
    if (s.wtype == 12) project<ink_quant::block_q4_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
    else if (s.wtype == 13) project<ink_quant::block_q5_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
    else if (s.wtype == 18) project<ink_quant::block_iq3_xxs>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
    else if (s.wtype == 23) project<ink_quant::block_iq4_xs>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
    else project<ink_quant::block_q6_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A, x_lds);
#endif
}

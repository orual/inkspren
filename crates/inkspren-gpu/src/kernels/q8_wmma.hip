#include "decode_common.h"
#include "cuda_dense_fp16.h"

namespace {
#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
using namespace ink_cuda_dense;

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q8_0 &w, uint k, float d) {
    return pair(float(w.qs[k]) * d, float(w.qs[k + 1]) * d);
}

template<bool TwoTiles>
__device__ __forceinline__ void project(
    const Seg &s, const uint stride, const uint row0, const uint token, const uint lane_id,
    const uchar *base, float *A
) {
    const Lane lane(lane_id);
    using Block = ink_quant::block_q8_0;
    const auto *w0 = reinterpret_cast<const Block *>(base + (row0 + lane.group) * s.row_bytes);
    const auto *w1 = reinterpret_cast<const Block *>(base + (row0 + lane.group + 8) * s.row_bytes);
    const float *x = A + (token + lane.group) * stride + s.in_off + lane.pair_k;
    Tile c, c2;
    for (uint k = 0; k < s.K; k += 32, ++w0, ++w1) {
        const float d0 = __half2float(w0->d), d1 = __half2float(w1->d);
#pragma unroll
        for (uint j = 0; j < 32; j += 16) {
            const uint i = j + lane.pair_k;
            const Weights w{dequant_pair(*w0, i, d0), dequant_pair(*w1, i, d1),
                            dequant_pair(*w0, i + 8, d0), dequant_pair(*w1, i + 8, d1)};
            const float *lo = x + k + j, *hi = lo + 8 * stride;
            c.add(w, lo, hi);
            if constexpr (TwoTiles) c2.add(w, lo + 16 * stride, hi + 16 * stride);
        }
    }
    float *y = A + token * stride + s.out_off + row0;
    c.store(y, stride, lane);
    if constexpr (TwoTiles) c2.store(y + 16 * stride, stride, lane);
}

// Shared-memory staging per 64-column chunk: 2 Q8_0 blocks of the CTA's 64 weight rows and the
// f32 activations of its 32 tokens, both double-buffered. The 4 warps share one copy of the
// activations instead of each re-reading them from global memory.
constexpr uint stage_rows = 64, stage_blocks = 2, stage_cols = stage_blocks * 32;
constexpr uint stage_bytes = stage_blocks * sizeof(ink_quant::block_q8_0);  // 68
// 72-float pitch: the 8 token groups of each 16-lane float2 phase hit disjoint bank octets.
constexpr uint x_pitch = stage_cols + 8, x_rows = 32;
struct Stage {
    float x[2][x_rows * x_pitch];
    uchar w[2][stage_rows * stage_bytes];
};

__device__ __forceinline__ void async_copy(void *dst, const void *src, uint bytes) {
#if __CUDA_ARCH__ >= 800
    const uint d = uint(__cvta_generic_to_shared(dst));
    if (bytes == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
    else if (bytes == 8) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(d), "l"(src));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src));
#else
    if (bytes == 16) *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
    else if (bytes == 8) *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(src);
    else *reinterpret_cast<uint *>(dst) = *reinterpret_cast<const uint *>(src);
#endif
}

__device__ __forceinline__ void async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template<int N>
__device__ __forceinline__ void async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

template<bool TwoTiles>
__device__ __forceinline__ void stage_chunk(Stage &st, uint buf, const uchar *rows, uint row_bytes,
                                            uint first_block, uint nblocks, uint unit, const float *x,
                                            uint stride, bool x_aligned) {
    const uint bytes = nblocks * sizeof(ink_quant::block_q8_0);
    const uchar *src = rows + first_block * sizeof(ink_quant::block_q8_0);
    if (unit >= 4) {
        const uint units = bytes / unit;
        for (uint u = threadIdx.x; u < stage_rows * units; u += blockDim.x) {
            const uint r = u / units, o = u % units;
            async_copy(st.w[buf] + r * stage_bytes + o * unit, src + ulong(r) * row_bytes + o * unit, unit);
        }
    } else {
        const uint units = bytes / 2;
        for (uint u = threadIdx.x; u < stage_rows * units; u += blockDim.x) {
            const uint r = u / units, o = u % units;
            *reinterpret_cast<unsigned short *>(st.w[buf] + r * stage_bytes + o * 2) =
                *reinterpret_cast<const unsigned short *>(src + ulong(r) * row_bytes + o * 2);
        }
    }
    // Activations: tokens x (nblocks * 32) floats, 16 B per copy (stride and in_off are 4-aligned).
    constexpr uint tokens = TwoTiles ? 32 : 16;
    const uint quads = nblocks * 8;
    const float *xs = x + first_block * 32;
    if (x_aligned) {
        for (uint u = threadIdx.x; u < tokens * quads; u += blockDim.x) {
            const uint t = u / quads, q = u % quads;
            async_copy(&st.x[buf][t * x_pitch + 4 * q], xs + ulong(t) * stride + 4 * q, 16);
        }
    } else {
        const uint cols = nblocks * 32;
        for (uint u = threadIdx.x; u < tokens * cols; u += blockDim.x) {
            const uint t = u / cols, c = u % cols;
            async_copy(&st.x[buf][t * x_pitch + c], xs + ulong(t) * stride + c, 4);
        }
    }
}

// Same tile, K order and arithmetic as `project<TwoTiles>` above: weights and activations come from
// double-buffered shared-memory stages filled by coalesced async copies.
template<bool TwoTiles>
__device__ __forceinline__ void project_staged(const Seg &s, const uint stride, const uint block_row,
                                              const uint token, const uint lane_id, const uchar *base,
                                              float *A, Stage &st) {
    using Block = ink_quant::block_q8_0;
    const Lane lane(lane_id);
    const uint warp_row = threadIdx.x / 32 * 16;
    const uchar *rows = base + ulong(block_row) * s.row_bytes;
    const float *x = A + token * stride + s.in_off;
    const uint nb = s.K / 32, chunks = (nb + stage_blocks - 1) / stage_blocks;
    // Chunk starts are multiples of 68 B; a 1-block tail is 34 B.
    const ulong align = reinterpret_cast<ulong>(rows) | s.row_bytes
        | (nb % stage_blocks ? sizeof(Block) : stage_bytes);
    const uint unit = (align & 15) == 0 ? 16 : (align & 7) == 0 ? 8 : (align & 3) == 0 ? 4 : 2;
    const bool x_aligned = ((reinterpret_cast<ulong>(x) | ulong(stride) * sizeof(float)) & 15) == 0;
    Tile c, c2;
    stage_chunk<TwoTiles>(st, 0, rows, s.row_bytes, 0, min(stage_blocks, nb), unit, x, stride, x_aligned);
    async_commit();
    for (uint ch = 0; ch < chunks; ++ch) {
        if (ch + 1 < chunks) {
            const uint first = (ch + 1) * stage_blocks;
            stage_chunk<TwoTiles>(st, (ch + 1) & 1, rows, s.row_bytes, first, min(stage_blocks, nb - first),
                                  unit, x, stride, x_aligned);
            async_commit();
            async_wait<1>();
        } else {
            async_wait<0>();
        }
        __syncthreads();
        const uint buf = ch & 1;
        const auto *w0 = reinterpret_cast<const Block *>(st.w[buf] + (warp_row + lane.group) * stage_bytes);
        const auto *w1 = reinterpret_cast<const Block *>(st.w[buf] + (warp_row + lane.group + 8) * stage_bytes);
        const float *xl = st.x[buf] + lane.group * x_pitch + lane.pair_k;
        const uint count = min(stage_blocks, nb - ch * stage_blocks);
        for (uint b = 0; b < count; ++b, ++w0, ++w1) {
            const float d0 = __half2float(w0->d), d1 = __half2float(w1->d);
#pragma unroll
            for (uint j = 0; j < 32; j += 16) {
                const uint i = j + lane.pair_k;
                const Weights w{dequant_pair(*w0, i, d0), dequant_pair(*w1, i, d1),
                                dequant_pair(*w0, i + 8, d0), dequant_pair(*w1, i + 8, d1)};
                const float *lo = xl + b * 32 + j, *hi = lo + 8 * x_pitch;
                c.add(w, lo, hi);
                if constexpr (TwoTiles) c2.add(w, lo + 16 * x_pitch, hi + 16 * x_pitch);
            }
        }
        __syncthreads();
    }
    float *y = A + token * stride + s.out_off + block_row + warp_row;
    c.store(y, stride, lane);
    if constexpr (TwoTiles) c2.store(y + 16 * stride, stride, lane);
}
#else
// LDS-tiled INT8 WMMA (wmma_i32_16x16x16_iu8) for Q8_0 dense prefill projections on RDNA4.
// Each 128-thread CTA (4 waves) computes 64 output rows x NT*16 tokens (NT in 1..4, up to 64
// tokens/CTA), reusing quantized int8 activations across all 4 waves via 2.5 KB bank-conflict-free
// LDS and reusing raw int8 Q8_0 weight bytes directly in INT8 WMMA with zero weight dequantization.
__device__ __forceinline__ uint32_t pack_q8_4(float4 v, float inv_d) {
    const uint32_t b0 = uint32_t(uint8_t(int8_t(rintf(v.x * inv_d))));
    const uint32_t b1 = uint32_t(uint8_t(int8_t(rintf(v.y * inv_d))));
    const uint32_t b2 = uint32_t(uint8_t(int8_t(rintf(v.z * inv_d))));
    const uint32_t b3 = uint32_t(uint8_t(int8_t(rintf(v.w * inv_d))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

union Q8WmmaShared {
    struct {
        // Pad inner dimension to 9 dwords so lane col=0..15 hits 16 distinct LDS banks.
        int32_t x_q[4][16][9];
        float x_d[4][16];
    } live;
    uint32_t staged[4][4][16][9]; // [kg 0..3][tile 0..3][tok 0..15][9 dwords] = 9216 B
};

template <class Word>
__device__ __forceinline__ WmmaS8Frag load_q8_b(const Word *xt, uint32_t half_group, uint32_t plane) {
    const uint32_t base = half_group * 4u;
    return ink_wmma_s8_from_planes(
        [&](uint32_t pl) { return I32x2{int32_t(xt[base + pl * 2u]), int32_t(xt[base + pl * 2u + 1u])}; },
        plane);
}

template<uint NT>
__device__ __forceinline__ void project(
    const Seg &s, const uint stride, const uint row0, const uint token0, const uint lane,
    const uchar *base, float *A, Q8WmmaShared &sh
) {
    auto &x_q = sh.live.x_q;
    auto &x_d = sh.live.x_d;

    const uint tid = threadIdx.x;
    const uint col = lane & 15u, plane = lane >> 4;
    const uint q_tok = tid >> 2;     // 0..31 (4 threads quantize 1 token's 32 floats)
    const uint q_part = tid & 3u;    // 0..3  (each thread owns 8 contiguous floats)

    const auto *w = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + col) * s.row_bytes);
    F32x8 c[NT]{};

    for (uint k = 0; k < s.K; k += 32u, ++w) {
        // 1. Cooperatively load & quantize NT*16 tokens x 32 floats into LDS.
        constexpr uint passes = (NT + 1u) / 2u;
        #pragma unroll
        for (uint p = 0; p < passes; ++p) {
            const uint tok_idx = p * 32u + q_tok;
            if (NT == 4u || NT == 2u || tok_idx < NT * 16u) {
                const float *xp = A + (token0 + tok_idx) * stride + s.in_off + k + q_part * 8u;
                const float4 v0 = *reinterpret_cast<const float4 *>(xp);
                const float4 v1 = *reinterpret_cast<const float4 *>(xp + 4u);
                float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                amax = fmaxf(amax, ink_shfl_xor32(amax, 1));
                amax = fmaxf(amax, ink_shfl_xor32(amax, 2));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const uint ti = tok_idx >> 4;
                const uint tl = tok_idx & 15u;
                x_q[ti][tl][q_part * 2u] = int32_t(pack_q8_4(v0, inv_d));
                x_q[ti][tl][q_part * 2u + 1u] = int32_t(pack_q8_4(v1, inv_d));
                if (q_part == 0u) x_d[ti][tl] = d;
            }
        }
        __syncthreads();

        // 2. Load raw Q8_0 int8 weights directly (zero dequant!) and run INT8 WMMA.
        I32x2 a0_raw, a1_raw;
        ink_memcpy(&a0_raw, w->qs + plane * 8u, sizeof(a0_raw));
        ink_memcpy(&a1_raw, w->qs + 16u + plane * 8u, sizeof(a1_raw));
        const WmmaS8Frag a0 = ink_wmma_prep_s8(a0_raw);
        const WmmaS8Frag a1 = ink_wmma_prep_s8(a1_raw);
        const float my_dw = __half2float(w->d);
        float dw[8];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            dw[i] = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
        }

        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            const int32_t *xt = x_q[t][col];
            const WmmaS8Frag b0 = load_q8_b(xt, 0u, plane);
            const WmmaS8Frag b1 = load_q8_b(xt, 1u, plane);
            const I32x8 dots = ink_wmma_s8_native(
                a1, b1, ink_wmma_s8_native(a0, b0, I32x8{}));
            const float xd = x_d[t][col];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                c[t][i] = fmaf(float(dots[i]) * dw[i], xd, c[t][i]);
            }
        }
        __syncthreads();
    }

    // Operand A is one Q8_0 weight row per lane pair; B is one physical token.
    // C holds eight contiguous output channels for that same token.
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        c[t] = ink_wmma_finish(c[t]);
        float *y = A + (token0 + t * 16u + col) * stride + s.out_off + row0 + plane * 8u;
        ink_memcpy(y, &c[t], sizeof(c[t]));
    }
}

// Fast pre-quantized Q8Group path (s.in2_off >= 0): activations were quantized ONCE per
// unique input into ar.act (9 words = 36 bytes per 32-element group, 4x smaller than f32
// and 100% MALL-resident). Stages 4 K-groups x NT tiles in 9.2 KB bank-conflict-free LDS.
template<uint NT>
__device__ __forceinline__ void project_prequant(
    const Seg &s, const uint stride, const uint row0, const uint token0, const uint lane,
    const uchar *base, float *A, Q8WmmaShared &sh
) {
    auto &staged = sh.staged;

    const uint tid = threadIdx.x;
    const uint col = lane & 15u, plane = lane >> 4;
    const uint load_tok = tid & 15u;
    const uint load_slot = tid >> 4; // 0..7
    const uint load_kg = load_slot & 3u;
    const uint load_t0 = load_slot >> 2; // 0..1
    const uint q_off = uint(s.in2_off);
    const uint nb = s.K >> 5;

    const auto *w = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + col) * s.row_bytes);
    F32x8 c[NT]{};

    auto load_group = [&](uint tile_i, uint k_idx) {
        uint32_t *dst = staged[load_kg][tile_i][load_tok];
        if (k_idx < nb) {
            const uint32_t *src = reinterpret_cast<const uint32_t *>(
                A + (token0 + tile_i * 16u + load_tok) * stride + q_off + k_idx * 9u);
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) dst[j] = src[j];
        }
    };

    for (uint k_base = 0; k_base < nb; k_base += 4u) {
        if constexpr (NT == 1u) {
            if (load_t0 == 0u) load_group(0u, k_base + load_kg);
        } else {
            load_group(load_t0, k_base + load_kg);
            if constexpr (NT == 4u) {
                load_group(load_t0 + 2u, k_base + load_kg);
            } else if constexpr (NT == 3u) {
                if (load_t0 == 0u) load_group(2u, k_base + load_kg);
            }
        }
        __syncthreads();

        const uint kg_end = min(4u, nb - k_base);
        #pragma unroll 1
        for (uint kg = 0; kg < kg_end; ++kg) {
            const auto &blk = w[k_base + kg];
            I32x2 a0_raw, a1_raw;
            ink_memcpy(&a0_raw, blk.qs + plane * 8u, sizeof(a0_raw));
            ink_memcpy(&a1_raw, blk.qs + 16u + plane * 8u, sizeof(a1_raw));
            const WmmaS8Frag a0 = ink_wmma_prep_s8(a0_raw);
            const WmmaS8Frag a1 = ink_wmma_prep_s8(a1_raw);
            const float my_dw = __half2float(blk.d);
            float dw[8];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) dw[i] = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));

            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                const uint32_t *xt = staged[kg][t][col];
                const WmmaS8Frag b0 = load_q8_b(xt, 0u, plane);
                const WmmaS8Frag b1 = load_q8_b(xt, 1u, plane);
                const I32x8 dots = ink_wmma_s8_native(
                    a1, b1, ink_wmma_s8_native(a0, b0, I32x8{}));
                const float xd = __uint_as_float(xt[8u]);
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    c[t][i] = fmaf(float(dots[i]) * dw[i], xd, c[t][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        c[t] = ink_wmma_finish(c[t]);
        float *y = A + (token0 + t * 16u + col) * stride + s.out_off + row0 + plane * 8u;
        ink_memcpy(y, &c[t], sizeof(c[t]));
    }
}
#endif
} // namespace

INK_KERNEL(k_quant_x_q8) {
    (void)W; (void)PB; (void)KV; (void)CS; (void)toks;
#if !defined(__CUDACC__) || defined(INK_CUDA_DENSE_GFX12_LAYOUT)
    const auto &batch = arg_view<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    const Seg &s = args.seg[blockIdx.z];
    const uint tok = blockIdx.y;
    const uint g = blockIdx.x * 64u + (threadIdx.x >> 2);
    const uint part = threadIdx.x & 3u;
    if (tok >= batch.tokens || g >= (s.K >> 5)) return;
    const float *xp = A + tok * args.tstride + s.in_off + g * 32u + part * 8u;
    const float4 v0 = *reinterpret_cast<const float4 *>(xp);
    const float4 v1 = *reinterpret_cast<const float4 *>(xp + 4u);
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, ink_shfl_xor32(amax, 1));
    amax = fmaxf(amax, ink_shfl_xor32(amax, 2));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    uint32_t *dst = reinterpret_cast<uint32_t *>(A + tok * args.tstride + uint(s.in2_off) + g * 9u);
    const uint32_t w0 = pack_q8_4(v0, inv_d);
    const uint32_t w1 = pack_q8_4(v1, inv_d);
    dst[part * 2u] = w0;
    dst[part * 2u + 1u] = w1;
    if (part == 0u) A[tok * args.tstride + uint(s.in2_off) + g * 9u + 8u] = d;
#else
    (void)A; (void)packed_args;
#endif
}

INK_KERNEL(k_mv_q8_wmma) {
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
    (void)row0;
    __shared__ __align__(16) Stage stage;
    const uint token = blockIdx.y * 32, block_row = (blockIdx.x - s.tg_start) * 64;
    if (token + 32 <= batch.tokens) project_staged<true>(s, args.tstride, block_row, token, lane, base, A, stage);
    else project_staged<false>(s, args.tstride, block_row, token, lane, base, A, stage);
#else
    __shared__ Q8WmmaShared sh;
    const uint token = blockIdx.y * 64u;
    const uint rem = batch.tokens - token;
    if (s.in2_off >= 0) {
        if (rem >= 64u) project_prequant<4>(s, args.tstride, row0, token, lane, base, A, sh);
        else if (rem >= 48u) project_prequant<3>(s, args.tstride, row0, token, lane, base, A, sh);
        else if (rem >= 32u) project_prequant<2>(s, args.tstride, row0, token, lane, base, A, sh);
        else project_prequant<1>(s, args.tstride, row0, token, lane, base, A, sh);
        return;
    }
    if (rem >= 64u) project<4>(s, args.tstride, row0, token, lane, base, A, sh);
    else if (rem >= 48u) project<3>(s, args.tstride, row0, token, lane, base, A, sh);
    else if (rem >= 32u) project<2>(s, args.tstride, row0, token, lane, base, A, sh);
    else project<1>(s, args.tstride, row0, token, lane, base, A, sh);
#endif
}

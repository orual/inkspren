#define INK_FULL_ATTN_ONLY
#define INK_TENSOR_ATTN_ONLY
#include "attention.hip"

namespace {
constexpr float PScale = 2048.0f;

#if defined(__CUDACC__)
constexpr uint QTile = 16, KTile = 64, Wave = 32, Waves = 4, Fragment = 8;

template<class Lds>
__device__ __forceinline__ void pack_queries(
    const FullAttentionArgs &chunk, const uchar *pb, float *act, uint head,
    uint start, uint valid, uint warp, uint lane, Lds &lds
) {
    const auto &a = chunk.attn;
    const auto *qclip = reinterpret_cast<const float *>(pb + a.qclip_w) + head * HD;
    const auto *rclip = reinterpret_cast<const float *>(pb + a.relclip_w) + head * NREL;
    for (uint q = warp; q < QTile; q += Waves) {
        // The tail still initializes all fragment rows used by the matrix lane groups.
        const bool active = q < valid;
        const float *query = chunk.arena(act, start + min(q, valid - 1));
        const float tau = active ? chunk.tau[start + q] : 0.0f;
        float raw[4], norm[4];
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint d = i * Wave + lane;
            raw[i] = query[a.q_off + head * HD + d] * qclip[d];
            norm[i] = simd_sum(raw[i] * raw[i]);
        }
        const float factor = clamp(QK_CLIP / (sqrtf(norm[0] + norm[1] + norm[2] + norm[3]) + 1e-6f),
                                   0.0f, 1.0f) * tau * 0.08838834764831845f;
        float own = 0.0f;
        auto *packed = reinterpret_cast<ink_f16 *>(lds.q[q]);
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint d = i * Wave + lane;
            const float f = raw[i] * factor;
            packed[d] = ink_to_f16(f);
            own += f * query[a.k_off + (head / 3) * HD + d];
        }
        own = simd_sum(own);
        if (lane == 0) lds.diagonal[q] = own;
        if (lane < NREL) {
            const float r = query[a.r_off + head * NREL + lane] * rclip[lane];
            float n = r * r;
#pragma unroll
            for (uint i = 1; i < NREL; i *= 2) n += ink_subwarp_xor<16>(n, int(i));
            lds.relative[q][lane] = r * clamp(REL_CLIP / (sqrtf(n) + 1e-6f), 0.0f, 1.0f) * tau;
        }
    }
}

__device__ __forceinline__ float relative(const float *r, const float *basis, uint distance) {
    float bias = 0.0f;
    if (distance < EXT) {
        const float *b = basis + distance * NREL;
#pragma unroll
        for (uint i = 0; i < NREL; ++i) bias += r[i] * b[i];
    }
    return bias;
}

__device__ __forceinline__ F16x8 history8(const half *row, uint fragment) {
#ifdef INK_KV8
    const auto *p = ink_kv8::row(row);
    const float scale = ink_kv8::scale(ink_kv8::stored_code(p));
    F16x8 v;
#pragma unroll
    for (uint i = 0; i < Fragment; ++i) v[i] = ink_to_f16(p[fragment * Fragment + i] * scale);
    return v;
#else
    return reinterpret_cast<const F16x8 *>(row)[fragment];
#endif
}
#endif

template<bool Sliding>
struct TensorHistory {
    const half *keys, *values;
    SlidingHistory staged;
    uint cache_head, stride;

    template<bool Value>
    __device__ __forceinline__ const half *row(uint key) const {
        if constexpr (Sliding) {
            if (key >= staged.start) {
                return staged.row(key) + (cache_head + (Value ? NKV : 0)) * stride;
            }
            static_assert((EXT & (EXT - 1)) == 0);
            key %= EXT; // Fixed-16k SWA uses exactly EXT physical rows.
        }
        return (Value ? values : keys) + key * stride;
    }
};
} // namespace

#if defined(__CUDACC__)
#include "cuda_tensor_attention.h"
#else
namespace {
constexpr uint BM = 128, BN = 32, GQA = NH / NKV, ND = HD / 16, NT = BN / 16;
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
static_assert(GQA == 3 && ND == 8 && NT == 2);

__device__ __forceinline__ uint k_swiz(uint ki, uint chunk16) {
    return chunk16 ^ (ki & 7u);
}

__device__ __forceinline__ uint v_swiz32(uint d, uint chunk16) {
    return chunk16 ^ ((d >> 1) & 3u) ^ ((d >> 3) & 3u);
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return __builtin_bit_cast(uint32_t, h2);
}

#ifdef INK_KV8
__device__ __forceinline__ I8x8 load_kv8_raw(const half *row_ptr, uint c) {
    I8x8 q{};
    if (row_ptr != nullptr) {
        ink_memcpy(&q, ink_kv8::row(row_ptr) + c * 8u, sizeof(q));
    }
    return q;
}

__device__ __forceinline__ unsigned stored_code_i8x8(const I8x8 &q) {
    uint32_t lo, hi;
    ink_memcpy(&lo, &q, 4);
    ink_memcpy(&hi, reinterpret_cast<const char *>(&q) + 4, 4);
    return ((lo & 1u) << 7) | (((lo >> 8) & 1u) << 6) | (((lo >> 16) & 1u) << 5) | (((lo >> 24) & 1u) << 4)
         | ((hi & 1u) << 3) | (((hi >> 8) & 1u) << 2) | (((hi >> 16) & 1u) << 1) | ((hi >> 24) & 1u);
}

__device__ __forceinline__ int32_t pack_q8_4(float a, float b, float c, float d, float inv_d) {
    const uint32_t b0 = uint32_t(uint8_t(int8_t(rintf(a * inv_d))));
    const uint32_t b1 = uint32_t(uint8_t(int8_t(rintf(b * inv_d))));
    const uint32_t b2 = uint32_t(uint8_t(int8_t(rintf(c * inv_d))));
    const uint32_t b3 = uint32_t(uint8_t(int8_t(rintf(d * inv_d))));
    return int32_t(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ uint4 dequant_kv8_wave(const I8x8 &q, bool valid, uint c, uint lane) {
    const float s = (c == 0u && valid) ? ink_kv8::scale(stored_code_i8x8(q)) : 0.0f;
    const ink_f16 sh = ink_to_f16(ink_shfl32(s, int(lane & 16u)));
    if (!valid) return make_uint4(0u, 0u, 0u, 0u);
    const F16x8 vh = ink_i8x8_scaled_to_f16x8(q, sh);
    return __builtin_bit_cast(uint4, vh);
}
#endif

__device__ __forceinline__ void store_v_4rows32(
    _Float16 *KV_lds, uint d0, uint g,
    uint4 r0, uint4 r1, uint4 r2, uint4 r3
) {
    const uint ch16 = g >> 1;
    const uint sub4 = (g & 1u) * 4u;
    auto write_pair = [&](uint u_base, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
        const uint2 lo = make_uint2((w0 & 0xFFFFu) | (w1 << 16), (w2 & 0xFFFFu) | (w3 << 16));
        const uint2 hi = make_uint2((w0 >> 16) | (w1 & 0xFFFF0000u), (w2 >> 16) | (w3 & 0xFFFF0000u));
        const uint d_lo = d0 + u_base;
        const uint d_hi = d0 + u_base + 1u;
        *reinterpret_cast<uint2 *>(KV_lds + d_lo * BN + v_swiz32(d_lo, ch16) * 8u + sub4) = lo;
        *reinterpret_cast<uint2 *>(KV_lds + d_hi * BN + v_swiz32(d_hi, ch16) * 8u + sub4) = hi;
    };
    write_pair(0u, r0.x, r1.x, r2.x, r3.x);
    write_pair(2u, r0.y, r1.y, r2.y, r3.y);
    write_pair(4u, r0.z, r1.z, r2.z, r3.z);
    write_pair(6u, r0.w, r1.w, r2.w, r3.w);
}
} // namespace

// GQA-packed BM=128 x BN=32 Wave32 WMMA prefill FlashAttention for RDNA4 (gfx1201):
// 8 waves per CTA (256 threads), 3 query heads packed per KV head (3x less KV HBM reads),
// Q stays in VGPRs, KV shares one XOR-swizzled 8 KB LDS tile, online softmax via exp2f + shfl_xor.
template<bool Sliding>
__device__ __forceinline__ void tensor_attention(
    const FullAttentionArgs &chunk, uint stage_off, const uchar *PB, float *A, half *KV
) {
    const auto &a = chunk.attn;
    const uint tid = threadIdx.x;
    const uint wave = tid >> 5;   // 0..7
    const uint lane = tid & 31u;  // 0..31
    const uint r = lane & 15u;    // 0..15
    const uint hi = lane >> 4;    // 0..1

    const uint q_base = blockIdx.x * BM;
    const uint kv_head = blockIdx.y;
    const uint total_q = chunk.tokens * GQA;

    const uint row_idx = q_base + wave * 16u + r;
    const bool valid_q = row_idx < total_q;
    const uint q_tok = valid_q ? (row_idx / GQA) : 0u;
    const uint head = valid_q ? (kv_head * GQA + (row_idx - q_tok * GQA)) : 0u;
    const uint q_pos = a.pos + q_tok;

    const uint tile_qtok_min = q_base / GQA;
    const uint tile_qtok_max = min(chunk.tokens - 1u, (q_base + BM - 1u) / GQA);
    const uint tile_pos_min = a.pos + tile_qtok_min;
    const uint tile_k_begin = Sliding ? (tile_pos_min + 1u - min(tile_pos_min + 1u, (uint)EXT)) : 0u;
    const uint tile_k_end = a.pos + tile_qtok_max + 1u;

    __shared__ __align__(16) _Float16 KV_lds[BN * HD];
    __shared__ __align__(16) float rel_lds[BM][NREL];
#ifdef INK_KV8
    __shared__ float k_scales[BN];
#endif

    const float *query = chunk.arena(A, q_tok);
#ifdef INK_KV8
    I32x2 Q_i8[ND];
    float q_scale = 0.0f;
#else
    F16x8 Q_reg[ND];
#endif
    float sink = 0.0f;
    if (valid_q) {
        const float tau = Sliding
            ? 1.0f
            : (1.0f + chunk.tau[0] * logf(fmaxf(float(q_pos + 1u) / chunk.tau[1], 1.0f)));
        sink = query[a.sink_off + head];
        const float *qp = query + a.q_off + head * HD;
        const float *qclip = reinterpret_cast<const float *>(PB + a.qclip_w) + head * HD;
        float norm2 = 0.0f;
#ifdef INK_KV8
        float q_amax = 0.0f;
#endif
#pragma unroll
        for (uint kt = 0; kt < ND; ++kt) {
            const uint d = kt * 16u + hi * 8u;
            const float4 q0 = *reinterpret_cast<const float4 *>(qp + d);
            const float4 q1 = *reinterpret_cast<const float4 *>(qp + d + 4u);
            const float4 c0 = *reinterpret_cast<const float4 *>(qclip + d);
            const float4 c1 = *reinterpret_cast<const float4 *>(qclip + d + 4u);
            const float v0 = q0.x * c0.x, v1 = q0.y * c0.y, v2 = q0.z * c0.z, v3 = q0.w * c0.w;
            const float v4 = q1.x * c1.x, v5 = q1.y * c1.y, v6 = q1.z * c1.z, v7 = q1.w * c1.w;
            norm2 += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7;
#ifdef INK_KV8
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
#endif
        }
        norm2 += ink_shfl_xor32(norm2, 16);
        const float factor = clamp(QK_CLIP / (sqrtf(norm2) + 1e-6f), 0.0f, 1.0f)
                             * tau * kInvSqrt128 * kLog2E;
#ifdef INK_KV8
        q_amax = fmaxf(q_amax, ink_shfl_xor32(q_amax, 16));
        q_scale = (q_amax * (1.0f / 127.0f)) * factor;
        const float q_inv = q_amax > 0.0f ? (127.0f / q_amax) : 0.0f;
#pragma unroll
        for (uint kt = 0; kt < ND; ++kt) {
            const uint d = kt * 16u + hi * 8u;
            const float4 q0 = *reinterpret_cast<const float4 *>(qp + d);
            const float4 q1 = *reinterpret_cast<const float4 *>(qp + d + 4u);
            const float4 c0 = *reinterpret_cast<const float4 *>(qclip + d);
            const float4 c1 = *reinterpret_cast<const float4 *>(qclip + d + 4u);
            Q_i8[kt] = I32x2{
                pack_q8_4(q0.x * c0.x, q0.y * c0.y, q0.z * c0.z, q0.w * c0.w, q_inv),
                pack_q8_4(q1.x * c1.x, q1.y * c1.y, q1.z * c1.z, q1.w * c1.w, q_inv),
            };
        }
#else
#pragma unroll
        for (uint kt = 0; kt < ND; ++kt) {
            const uint d = kt * 16u + hi * 8u;
            const float4 q0 = *reinterpret_cast<const float4 *>(qp + d);
            const float4 q1 = *reinterpret_cast<const float4 *>(qp + d + 4u);
            const float4 c0 = *reinterpret_cast<const float4 *>(qclip + d);
            const float4 c1 = *reinterpret_cast<const float4 *>(qclip + d + 4u);
            const uint4 qu = make_uint4(
                pack_f16x2(q0.x * c0.x * factor, q0.y * c0.y * factor),
                pack_f16x2(q0.z * c0.z * factor, q0.w * c0.w * factor),
                pack_f16x2(q1.x * c1.x * factor, q1.y * c1.y * factor),
                pack_f16x2(q1.z * c1.z * factor, q1.w * c1.w * factor));
            Q_reg[kt] = __builtin_bit_cast(F16x8, qu);
        }
#endif

        // Clip relative query (16 elements split 8+8 across hi=0,1) and premultiply by tau*kLog2E.
        const float *rp = query + a.r_off + head * NREL + hi * 8u;
        const float *rclip = reinterpret_cast<const float *>(PB + a.relclip_w) + head * NREL + hi * 8u;
        const float4 r0 = *reinterpret_cast<const float4 *>(rp);
        const float4 r1 = *reinterpret_cast<const float4 *>(rp + 4u);
        const float4 rc0 = *reinterpret_cast<const float4 *>(rclip);
        const float4 rc1 = *reinterpret_cast<const float4 *>(rclip + 4u);
        const float4 rv0 = make_float4(r0.x * rc0.x, r0.y * rc0.y, r0.z * rc0.z, r0.w * rc0.w);
        const float4 rv1 = make_float4(r1.x * rc1.x, r1.y * rc1.y, r1.z * rc1.z, r1.w * rc1.w);
        float rn2 = rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w
                  + rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w;
        rn2 += ink_shfl_xor32(rn2, 16);
        const float rfac = clamp(REL_CLIP / (sqrtf(rn2) + 1e-6f), 0.0f, 1.0f) * tau * kLog2E;
        *reinterpret_cast<float4 *>(rel_lds[wave * 16u + r] + hi * 8u) =
            make_float4(rv0.x * rfac, rv0.y * rfac, rv0.z * rfac, rv0.w * rfac);
        *reinterpret_cast<float4 *>(rel_lds[wave * 16u + r] + hi * 8u + 4u) =
            make_float4(rv1.x * rfac, rv1.y * rfac, rv1.z * rfac, rv1.w * rfac);
    } else {
#pragma unroll
        for (uint kt = 0; kt < ND; ++kt) {
#ifdef INK_KV8
            Q_i8[kt] = I32x2{0, 0};
#else
            Q_reg[kt] = F16x8{};
#endif
        }
    }

    const TensorHistory<Sliding> history{
        KV + a.k_base + kv_head * a.gstr, KV + a.v_base + kv_head * a.gstr,
        {chunk.arena(A, 0) + stage_off, a.pos, chunk.arena_stride}, kv_head, a.istr,
    };
    const auto *bias = reinterpret_cast<const float *>(PB + a.relbias_w);

    F32x8 O[ND];
#pragma unroll
    for (uint dt = 0; dt < ND; ++dt) O[dt] = F32x8{};
    float m_max = sink * kLog2E;
    float l_sum = 1.0f;

    for (uint kb = tile_k_begin; kb < tile_k_end; kb += BN) {
        // 1. Load K[kb .. kb+31] into XOR-swizzled KV_lds
        {
            const uint ki0 = tid >> 4;         // 0..15
            const uint ki1 = ki0 + 16u;        // 16..31
            const uint c = tid & 15u;          // 0..15
            const uint kp0 = kb + ki0;
            const uint kp1 = kb + ki1;
            const half *kr0 = kp0 < tile_k_end ? history.template row<false>(kp0) : nullptr;
            const half *kr1 = kp1 < tile_k_end ? history.template row<false>(kp1) : nullptr;
#ifdef INK_KV8
            // Zero-dequant raw int8 K load into 4 KB XOR-swizzled LDS + 32-float scale array.
            const I8x8 q0 = load_kv8_raw(kr0, c);
            const I8x8 q1 = load_kv8_raw(kr1, c);
            if (c == 0u) {
                k_scales[ki0] = kr0 ? ink_kv8::scale(stored_code_i8x8(q0)) : 0.0f;
                k_scales[ki1] = kr1 ? ink_kv8::scale(stored_code_i8x8(q1)) : 0.0f;
            }
            uint2 *K_lds = reinterpret_cast<uint2 *>(KV_lds);
            K_lds[ki0 * 16u + k_swiz(ki0, c)] = __builtin_bit_cast(uint2, q0);
            K_lds[ki1 * 16u + k_swiz(ki1, c)] = __builtin_bit_cast(uint2, q1);
#else
            const uint4 v0 = kr0 ? *reinterpret_cast<const uint4 *>(kr0 + c * 8u) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v1 = kr1 ? *reinterpret_cast<const uint4 *>(kr1 + c * 8u) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(KV_lds + ki0 * HD + k_swiz(ki0, c) * 8u) = v0;
            *reinterpret_cast<uint4 *>(KV_lds + ki1 * HD + k_swiz(ki1, c) * 8u) = v1;
#endif
        }
        __syncthreads();

        // 2. S = K * Q^T via Wave32 WMMA (2x-rate INT8 WMMA for KV8, FP16 WMMA for FP16)
        F32x8 S[NT];
#ifdef INK_KV8
        {
            const uint2 *K_lds = reinterpret_cast<const uint2 *>(KV_lds);
            I32x8 S_i32[NT];
            S_i32[0] = I32x8{};
            S_i32[1] = I32x8{};
#pragma unroll
            for (uint kt = 0; kt < ND; ++kt) {
                const WmmaS8Frag qb = ink_wmma_prep_s8(Q_i8[kt]);
#pragma unroll
                for (uint t = 0; t < NT; ++t) {
                    const uint ki = t * 16u + r;
                    const WmmaS8Frag ka = ink_wmma_s8_from_planes(
                        [&](uint32_t p) {
                            return __builtin_bit_cast(I32x2, K_lds[ki * 16u + k_swiz(ki, kt * 2u + p)]);
                        },
                        hi);
                    S_i32[t] = ink_wmma_s8_native(ka, qb, S_i32[t]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (uint t = 0; t < NT; ++t) {
#pragma unroll
                for (uint e = 0; e < 8u; ++e) {
                    S[t][e] = float(S_i32[t][e]) * (q_scale * k_scales[t * 16u + ink_wmma_row(hi, e)]);
                }
            }
        }
#else
        S[0] = F32x8{};
        S[1] = F32x8{};
#pragma unroll
        for (uint kt = 0; kt < ND; ++kt) {
            const WmmaF16Frag qb = ink_wmma_prep_f16(Q_reg[kt]);
#pragma unroll
            for (uint t = 0; t < NT; ++t) {
                const uint ki = t * 16u + r;
                const WmmaF16Frag ka = ink_wmma_f16_from_planes(
                    [&](uint32_t p) {
                        return __builtin_bit_cast(
                            F16x8,
                            *reinterpret_cast<const uint4 *>(KV_lds + ki * HD + k_swiz(ki, kt * 2u + p) * 8u));
                    },
                    hi);
                S[t] = ink_wmma_f16_native(ka, qb, S[t]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#endif

        // 3. Causal + SWA mask + inline relative-position bias (fast-skipped when dist >= EXT)
        // Keep the Sliding branch opaque to LLVM so constant-folding doesn't merge Step 3
        // into Steps 2/4 and blow past the VGPR budget (saves 24 VGPRs / +1 wave on gfx1201
        // and eliminates 477 VGPR spills / 1832 B/lane scratch on gfx1030).
        const bool opaque_sliding = Sliding && (a.pos != 0xFFFFFFFFu);
        const bool tile_has_rel = opaque_sliding || (tile_pos_min < kb + (BN - 1u) + (uint)EXT);
        const bool tile_interior = !opaque_sliding && !tile_has_rel && (kb + BN - 1u) <= tile_pos_min;
        if (!tile_interior) {
            float4 r0{}, r1{}, r2{}, r3{};
            if (tile_has_rel && valid_q) {
                const float4 *rp = reinterpret_cast<const float4 *>(rel_lds[wave * 16u + r]);
                r0 = rp[0]; r1 = rp[1]; r2 = rp[2]; r3 = rp[3];
            }
#pragma unroll
            for (uint t = 0; t < NT; ++t) {
#pragma unroll
                for (uint e = 0; e < 8u; ++e) {
                    const uint kp = kb + t * 16u + ink_wmma_row(hi, e);
                    if (!valid_q || kp > q_pos || (Sliding && (q_pos - kp) >= (uint)EXT)) {
                        S[t][e] = -INFINITY;
                    } else if (tile_has_rel) {
                        const uint dist = q_pos - kp;
                        if (dist < (uint)EXT) {
                            const float4 *bp = reinterpret_cast<const float4 *>(bias + dist * NREL);
                            const float4 b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
                            S[t][e] += (r0.x * b0.x + r0.y * b0.y + r0.z * b0.z + r0.w * b0.w)
                                     + (r1.x * b1.x + r1.y * b1.y + r1.z * b1.z + r1.w * b1.w)
                                     + (r2.x * b2.x + r2.y * b2.y + r2.z * b2.z + r2.w * b2.w)
                                     + (r3.x * b3.x + r3.y * b3.y + r3.z * b3.z + r3.w * b3.w);
                        }
                    }
                }
            }
        } else if (!valid_q) {
#pragma unroll
            for (uint t = 0; t < NT; ++t) {
#pragma unroll
                for (uint e = 0; e < 8u; ++e) S[t][e] = -INFINITY;
            }
        }

        // 4. Online Softmax (hardware v_exp_f32 via exp2f, single shfl_xor across hi=0,1)
        float m_tile = m_max;
#pragma unroll
        for (uint t = 0; t < NT; ++t) {
#pragma unroll
            for (uint e = 0; e < 8u; ++e) m_tile = fmaxf(m_tile, S[t][e]);
        }
        m_tile = fmaxf(m_tile, ink_shfl_xor32(m_tile, 16));

        const float alpha = exp2f(m_max - m_tile);
        m_max = m_tile;
        l_sum *= alpha;
#pragma unroll
        for (uint dt = 0; dt < ND; ++dt) O[dt] *= alpha;

        F16x8 P[NT];
        float p_sum = 0.0f;
        if (tile_interior && valid_q) {
#pragma unroll
            for (uint t = 0; t < NT; ++t) {
                float pv[8];
#pragma unroll
                for (uint e = 0; e < 8u; ++e) {
                    const float w = exp2f(S[t][e] - m_max);
                    p_sum += w;
                    pv[e] = w * PScale;
                }
                const uint4 pu = make_uint4(
                    pack_f16x2(pv[0], pv[1]), pack_f16x2(pv[2], pv[3]),
                    pack_f16x2(pv[4], pv[5]), pack_f16x2(pv[6], pv[7]));
                P[t] = __builtin_bit_cast(F16x8, pu);
            }
        } else {
#pragma unroll
            for (uint t = 0; t < NT; ++t) {
                float pv[8];
#pragma unroll
                for (uint e = 0; e < 8u; ++e) {
                    const float w = isfinite(S[t][e]) ? exp2f(S[t][e] - m_max) : 0.0f;
                    p_sum += w;
                    pv[e] = w * PScale;
                }
                const uint4 pu = make_uint4(
                    pack_f16x2(pv[0], pv[1]), pack_f16x2(pv[2], pv[3]),
                    pack_f16x2(pv[4], pv[5]), pack_f16x2(pv[6], pv[7]));
                P[t] = __builtin_bit_cast(F16x8, pu);
            }
        }
        p_sum += ink_shfl_xor32(p_sum, 16);
        l_sum += p_sum;
        __syncthreads();

        // 5. Load V[kb .. kb+31] transposed into XOR-swizzled KV_lds[128][32]
        if (tid < 128u) {
            const uint g = tid >> 4;   // 0..7
            const uint c = tid & 15u;  // 0..15
            const uint ki0 = g * 4u;
            const uint d0 = c * 8u;
            const half *r0p = (kb + ki0 + 0u) < tile_k_end ? history.template row<true>(kb + ki0 + 0u) : nullptr;
            const half *r1p = (kb + ki0 + 1u) < tile_k_end ? history.template row<true>(kb + ki0 + 1u) : nullptr;
            const half *r2p = (kb + ki0 + 2u) < tile_k_end ? history.template row<true>(kb + ki0 + 2u) : nullptr;
            const half *r3p = (kb + ki0 + 3u) < tile_k_end ? history.template row<true>(kb + ki0 + 3u) : nullptr;
#ifdef INK_KV8
            // Issue all four 128-byte row loads upfront in one parallel burst, then dequant in registers.
            const I8x8 q0 = load_kv8_raw(r0p, c);
            const I8x8 q1 = load_kv8_raw(r1p, c);
            const I8x8 q2 = load_kv8_raw(r2p, c);
            const I8x8 q3 = load_kv8_raw(r3p, c);
            const uint4 vr0 = dequant_kv8_wave(q0, r0p != nullptr, c, lane);
            const uint4 vr1 = dequant_kv8_wave(q1, r1p != nullptr, c, lane);
            const uint4 vr2 = dequant_kv8_wave(q2, r2p != nullptr, c, lane);
            const uint4 vr3 = dequant_kv8_wave(q3, r3p != nullptr, c, lane);
#else
            const uint4 vr0 = r0p ? *reinterpret_cast<const uint4 *>(r0p + c * 8u) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 vr1 = r1p ? *reinterpret_cast<const uint4 *>(r1p + c * 8u) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 vr2 = r2p ? *reinterpret_cast<const uint4 *>(r2p + c * 8u) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 vr3 = r3p ? *reinterpret_cast<const uint4 *>(r3p + c * 8u) : make_uint4(0u, 0u, 0u, 0u);
#endif
            store_v_4rows32(KV_lds, d0, g, vr0, vr1, vr2, vr3);
        }
        __syncthreads();

        // 6. O += V^T * P via Wave32 WMMA
#pragma unroll
        for (uint t = 0; t < NT; ++t) {
            const WmmaF16Frag pt = ink_wmma_prep_prob(P[t]);
#pragma unroll
            for (uint dt = 0; dt < ND; ++dt) {
                const uint d = dt * 16u + r;
                const WmmaF16Frag v = ink_wmma_f16_from_planes(
                    [&](uint32_t p) {
                        return __builtin_bit_cast(
                            F16x8,
                            *reinterpret_cast<const uint4 *>(KV_lds + d * BN + v_swiz32(d, t * 2u + p) * 8u));
                    },
                    hi);
                O[dt] = ink_wmma_f16_native(v, pt, O[dt]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }

    // 7. Epilogue: normalize + fused sigmoid output gate
    if (valid_q) {
        const float inv_l = 1.0f / (l_sum * PScale);
        float *out = chunk.arena(A, q_tok) + a.out_off + head * HD;
        const float *gate = query + a.gate_off + head * HD;
#pragma unroll
        for (uint dt = 0; dt < ND; ++dt) {
            const F32x8 o_dt = ink_wmma_finish(O[dt]);
#pragma unroll
            for (uint e = 0; e < 8u; ++e) {
                const uint d = dt * 16u + hi * 8u + e;
                out[d] = (o_dt[e] * inv_l) * sigm(gate[d]);
            }
        }
    }
}

#endif

#if !defined(__CUDACC__)
#define INK_TENSOR_KERNEL(name) extern "C" __global__ __launch_bounds__(256, 1) void name( \
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB, \
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS, \
    [[maybe_unused]] int *toks, INK_PACK_PARAM)
#else
#define INK_TENSOR_KERNEL(name) INK_KERNEL(name)
#endif

#ifdef INK_SWA_TENSOR
INK_TENSOR_KERNEL(k_swa_attn_tensor) {
    const auto &args = arg_view<SlidingAttentionArgs>(packed_args);
    tensor_attention<true>(args.chunk, args.kv_stage_off, PB, A, KV);
}
#else
INK_TENSOR_KERNEL(k_full_attn_tensor) {
    const auto &chunk = arg_view<FullAttentionArgs>(packed_args);
    tensor_attention<false>(chunk, 0, PB, A, KV);
}
#endif

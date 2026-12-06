// Inkling 2 Mini (inkling2_loop) decode matvec and MoE experts for ROCm/HIP.
//
// Port of k_mv, k_moe_gu and k_moe_down from kernels.metal. k_mv multiplies one pre-normalized
// activation by a chain of Q4_K, Q5_K, Q6_K, Q8_0 or BF16 matrix segments. Each segment selects W
// or PB and writes each output row straight out or through the short-conv + residual
// epilogue. k_moe_gu computes the gate and up rows of the TOPK routed experts (SiTU activation);
// k_moe_down down-projects them, sums the weighted expert outputs and applies the same post-conv +
// residual epilogue.
//
// The Metal k_mv's fused router top-k (post == 1: the last workgroup of the dispatch, found with the
// last_tg atomic counter, runs topk_sg) is not ported. The baseline sets post = 0 and dispatches
// k_topk separately, so no workgroup ever waits on another workgroup. MvArgs keeps the fused-path
// fields (post, ctr, bias_off, sel_off, wscale) because engine.rs packs that layout.
//
// ABI (decode_common.h): buffers W, PB, A, KV, CS, toks and an ArgPack. KV and toks are unused here.
// ArgPack index 0 carries this dispatch's argument struct, as engine.rs hands one struct per
// dispatch to buffer 5.
//
// k_mv:       grid (sum of ceil(seg.nrows / 8)), 128 threads (4 waves of 32). Wave sg of a
//             workgroup computes MV_NR = 2 rows of its segment; the 32 lanes split each 256-value
//             quantized block, BF16 rows 8 floats per lane per step.
// k_moe_gu:   grid (FF / 4, TOPK), 128 threads. Each wave computes gate row i and up row i of the
//             expert routed in slot k.
// k_moe_down: grid (E / 4), 64 threads (2 waves). Each wave accumulates 2 output rows over all TOPK
//             experts; lane + 32*s enumerates the (expert, 32-value block) items, TOPK*36 = 288.
//
// HIP notes:
//  * HIP vector types have no operators or scalar constructors: the float4 math of the reference is
//    spelled with make_float4 and components, same accumulation order.
//  * Q4_K scale ushorts stay 2-byte aligned (GGUF tensor bases are 32-byte aligned, block strides
//    even), so the ushort casts of the reference remain. Q8_0 / Q5_0 payload quads sit at 2-mod-4
//    offsets inside their 34/22-byte blocks and are read as bytes.
#include "dense_dequant.h"
#include "verifier_prefix.h"
#include "routed_q4_layout.h"
#include "routed_q4_scratch.h"

namespace {

using ink_quant::block_iq3_xxs;
using ink_quant::block_iq4_xs;
using ink_quant::block_q4_K;
using ink_quant::block_q5_0;
using ink_quant::block_q5_K;
using ink_quant::block_q6_K;
using ink_quant::block_q8_0;
using ink_quant::load_q8_pair;
using ink_quant::QK8_0;
using ink_quant::QK_K;

// quantized row dot products against x in device memory. NR rows, row pointers w[r]. all 32 lanes
// participate; leaves per-lane partial sums in sumf[r] (caller simd_sums).
template <int NR>
__device__ void dot_q4k(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const int ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    float yl[16], yh[16];
    for (int ib = ix; ib < nb; ib += 4) {
        const float *y4 = x + ib * 256 + 64 * iq + 8 * ir;
        float sumy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];   sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];  sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        for (int row = 0; row < NR; ++row) {
            const block_q4_K *b = (const block_q4_K *) w[row] + ib;
            const ushort *sc = (const ushort *) b->scales + iq;
            const ushort *q1 = (const ushort *) b->qs + 16 * iq + 4 * ir;
            const ushort *q2 = q1 + 32;
            ushort sc16[4];
            const uchar *sc8 = (const uchar *) sc16;
            sc16[0] = sc[0] & 0x3f3f;
            sc16[1] = sc[2] & 0x3f3f;
            sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2);
            sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2);
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }
            sumf[row] += __half2float(b->d) *
                         ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                          (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                          (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                          (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                         __half2float(b->dmin) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
    }
}

struct block_q3_K {
    uchar hmask[32];
    uchar qs[64];
    uchar scales[12];
    half d;
};
static_assert(sizeof(block_q3_K) == 110);

struct block_q2_K {
    uchar scales[16];
    uchar qs[64];
    half d;
    half dmin;
};
static_assert(sizeof(block_q2_K) == 84);

template <int NR>
__device__ void dot_q3k(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const uint sub = lane >> 4;
    for (int ib = 0; ib < nb; ++ib) {
        const float *xb = x + ib * 256 + lane;
        const float x0 = xb[0],   x1 = xb[32],  x2 = xb[64],  x3 = xb[96];
        const float x4 = xb[128], x5 = xb[160], x6 = xb[192], x7 = xb[224];
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            const uchar *raw = w[row] + (ulong) ib * 110u;
            const uchar hm = raw[lane];
            const uchar q0 = raw[32u + lane];
            const uchar q1 = raw[64u + lane];
            const uint32_t s0 = ink_routed_gu::le32(raw + 96u);
            const uint32_t s1 = ink_routed_gu::le32(raw + 100u);
            const uint32_t s2 = ink_routed_gu::le32(raw + 104u);
            const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            uint32_t aux[4];
            aux[0] = (s0 & km2) | (((s2 >> 0u) & km1) << 4u);
            aux[1] = (s1 & km2) | (((s2 >> 2u) & km1) << 4u);
            aux[2] = ((s0 >> 4u) & km2) | (((s2 >> 4u) & km1) << 4u);
            aux[3] = ((s1 >> 4u) & km2) | (((s2 >> 6u) & km1) << 4u);
            const uchar *sc = reinterpret_cast<const uchar *>(aux);
            const float d = __half2float(__ushort_as_half(ushort(ink_routed_gu::le16(raw + 108u))));
            const float acc =
                float(int(sc[0u + sub]) - 32) * float(int((q0 >> 0u) & 3u) - ((hm & 0x01u) ? 0 : 4)) * x0 +
                float(int(sc[2u + sub]) - 32) * float(int((q0 >> 2u) & 3u) - ((hm & 0x02u) ? 0 : 4)) * x1 +
                float(int(sc[4u + sub]) - 32) * float(int((q0 >> 4u) & 3u) - ((hm & 0x04u) ? 0 : 4)) * x2 +
                float(int(sc[6u + sub]) - 32) * float(int((q0 >> 6u) & 3u) - ((hm & 0x08u) ? 0 : 4)) * x3 +
                float(int(sc[8u + sub]) - 32) * float(int((q1 >> 0u) & 3u) - ((hm & 0x10u) ? 0 : 4)) * x4 +
                float(int(sc[10u + sub]) - 32) * float(int((q1 >> 2u) & 3u) - ((hm & 0x20u) ? 0 : 4)) * x5 +
                float(int(sc[12u + sub]) - 32) * float(int((q1 >> 4u) & 3u) - ((hm & 0x40u) ? 0 : 4)) * x6 +
                float(int(sc[14u + sub]) - 32) * float(int((q1 >> 6u) & 3u) - ((hm & 0x80u) ? 0 : 4)) * x7;
            sumf[row] = fmaf(d, acc, sumf[row]);
        }
    }
}

template <int NR>
__device__ void dot_q2k(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const uint sub = lane >> 4;
    for (int ib = 0; ib < nb; ++ib) {
        const float *xb = x + ib * 256 + lane;
        const float x0 = xb[0],   x1 = xb[32],  x2 = xb[64],  x3 = xb[96];
        const float x4 = xb[128], x5 = xb[160], x6 = xb[192], x7 = xb[224];
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            const block_q2_K *b = reinterpret_cast<const block_q2_K *>(w[row]) + ib;
            const uchar q0 = b->qs[lane];
            const uchar q1 = b->qs[32u + lane];
            const uchar s0 = b->scales[0u + sub],  s1 = b->scales[2u + sub];
            const uchar s2 = b->scales[4u + sub],  s3 = b->scales[6u + sub];
            const uchar s4 = b->scales[8u + sub],  s5 = b->scales[10u + sub];
            const uchar s6 = b->scales[12u + sub], s7 = b->scales[14u + sub];
            const float d = __half2float(b->d);
            const float dm = __half2float(b->dmin);
            const float pos =
                float(s0 & 15u) * float((q0 >> 0u) & 3u) * x0 +
                float(s1 & 15u) * float((q0 >> 2u) & 3u) * x1 +
                float(s2 & 15u) * float((q0 >> 4u) & 3u) * x2 +
                float(s3 & 15u) * float((q0 >> 6u) & 3u) * x3 +
                float(s4 & 15u) * float((q1 >> 0u) & 3u) * x4 +
                float(s5 & 15u) * float((q1 >> 2u) & 3u) * x5 +
                float(s6 & 15u) * float((q1 >> 4u) & 3u) * x6 +
                float(s7 & 15u) * float((q1 >> 6u) & 3u) * x7;
            const float neg =
                float(s0 >> 4u) * x0 + float(s1 >> 4u) * x1 +
                float(s2 >> 4u) * x2 + float(s3 >> 4u) * x3 +
                float(s4 >> 4u) * x4 + float(s5 >> 4u) * x5 +
                float(s6 >> 4u) * x6 + float(s7 >> 4u) * x7;
            sumf[row] += d * pos - dm * neg;
        }
    }
}

template <int NR>
__device__ void dot_q6k(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const int tid = lane / 2, ix = lane % 2, ip = tid / 8, il = tid % 8, l0 = 4 * il, is = 8 * ip + l0 / 16;
    const int y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    float yl[16];
    for (int i = ix; i < nb; i += 2) {
        const float *y = x + i * 256 + y_offset;
        for (int l = 0; l < 4; ++l) {
            yl[4 * l + 0] = y[l + 0]; yl[4 * l + 1] = y[l + 32]; yl[4 * l + 2] = y[l + 64]; yl[4 * l + 3] = y[l + 96];
        }
        for (int row = 0; row < NR; ++row) {
            const block_q6_K *b = (const block_q6_K *) w[row] + i;
            const uchar *q1 = b->ql + q_offset_l;
            const uchar *q2 = q1 + 32;
            const uchar *qh = b->qh + q_offset_h;
            const int8_t *sc = b->scales + is;
            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int l = 0; l < 4; ++l) {
                sums[0] += yl[4 * l + 0] * ((int8_t) ((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32);
                sums[1] += yl[4 * l + 1] * ((int8_t) ((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32);
                sums[2] += yl[4 * l + 2] * ((int8_t) ((q1[l] >> 4)  | ((qh[l] & 0x30) << 0)) - 32);
                sums[3] += yl[4 * l + 3] * ((int8_t) ((q2[l] >> 4)  | ((qh[l] & 0xC0) >> 2)) - 32);
            }
            sumf[row] += __half2float(b->d) * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
        }
    }
}

#ifdef INK_ROCM_IQ3
template <int NR>
__device__ void dot_q5k(const uchar *const *w, int nb, const float *x, uint lane,
                        [[maybe_unused]] float *tile, float *sumf) {
    const uint i = 64 * (lane / 8) + 4 * (lane % 8);
    for (int ib = 0; ib < nb; ++ib) {
        const float *v = x + ib * QK_K + i;
        const float4 v0 = *reinterpret_cast<const float4 *>(v);
        const float4 v1 = *reinterpret_cast<const float4 *>(v + 32);
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            float4 lo, hi;
            ink_quant::load_q5k_lane_reg(reinterpret_cast<const block_q5_K *>(w[row])[ib], lane, lo, hi);
            sumf[row] += dot(v0, lo) + dot(v1, hi);
        }
    }
}

#endif

template <class Block, int RHS>
__device__ __forceinline__ void lowbit_rhs(const uchar *row, int nb, const float *x, uint stride,
                                          uint lane, float (&acc)[RHS]) {
    const auto *blocks = reinterpret_cast<const Block *>(row);
    for (int b = 0; b < nb; ++b) {
        float w[8];
        ink_quant::lowbit_weights(blocks[b], lane * 8, __half2float(blocks[b].d), w);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = x + b * QK_K + lane * 8 + t * stride;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) acc[t] = fmaf(w[i], v[i], acc[t]);
        }
    }
}

template <class Block, int NR>
__device__ __forceinline__ void dot_lowbit(const uchar *const *w, int nb, const float *x,
                                           uint lane, float *sum) {
    #pragma unroll
    for (int row = 0; row < NR; ++row) {
        float acc[1]{};
        lowbit_rhs<Block>(w[row], nb, x, 0, lane, acc);
        sum[row] = acc[0];
    }
}

template <int NR>
__device__ void dot_q8_0(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const uint grp = lane & 3u;
    for (int ib = int(lane >> 2); ib < nb; ib += 8) {
        const float *xp = x + ib * QK8_0 + grp * 8u;
        const float4 v0 = *reinterpret_cast<const float4 *>(xp);
        const float4 v1 = *reinterpret_cast<const float4 *>(xp + 4);
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            const auto &b = reinterpret_cast<const block_q8_0 *>(w[row])[ib];
            int8_t qs[8];
            ink_memcpy(qs, b.qs + grp * 8u, 8);
            const float p = fmaf(v0.x, float(qs[0]), fmaf(v0.y, float(qs[1]),
                                 fmaf(v0.z, float(qs[2]), v0.w * float(qs[3]))))
                          + fmaf(v1.x, float(qs[4]), fmaf(v1.y, float(qs[5]),
                                 fmaf(v1.z, float(qs[6]), v1.w * float(qs[7]))));
            sumf[row] = fmaf(__half2float(b.d), p, sumf[row]);
        }
    }
}

template <int NR>
__device__ void dot_bf16(const uchar *const *w, int K, const float *x, uint lane, float *sumf) {
    for (int i = lane * 8; i < K; i += 256) {
        const float4 xa = *(const float4 *) (x + i), xb = *(const float4 *) (x + i + 4);
        for (int row = 0; row < NR; ++row) {
            const ushort4 a = *(const ushort4 *) (w[row] + 2 * i);
            const ushort4 b = *(const ushort4 *) (w[row] + 2 * i + 8);
            sumf[row] += dot(xa, make_float4(bf16f(a.x), bf16f(a.y), bf16f(a.z), bf16f(a.w))) +
                         dot(xb, make_float4(bf16f(b.x), bf16f(b.y), bf16f(b.z), bf16f(b.w)));
        }
    }
}

// one 32-value Q8_0 quad as float4 (signed bytes at 2-mod-4 offsets inside 34-byte blocks)
__device__ __forceinline__ float4 q8_quad(const int8_t *q) {
    return make_float4(q[0], q[1], q[2], q[3]);
}
// one Q5_0 quad: nibbles of q, each ORed with bit j of h as its high bit
__device__ __forceinline__ float4 q5_quad(uchar4 q, uint h) {
    return make_float4(float((q.x & 0xF) | ((h & 1) << 4)) - 16.0f,
                       float((q.y & 0xF) | (((h >> 1) & 1) << 4)) - 16.0f,
                       float((q.z & 0xF) | (((h >> 2) & 1) << 4)) - 16.0f,
                       float((q.w & 0xF) | (((h >> 3) & 1) << 4)) - 16.0f);
}

// down projection rows: Q8_0 or Q5_0 (K = FF); b indexes the 36 32-value blocks of a row
template <int NR>
__device__ void down_rows(const uchar *eb, uint row0, uint row_bytes, uint type, int b,
                          const float4 *xv, float wk, float *acc) {
    for (int rr = 0; rr < NR; rr++) {
        const uchar *rowp = eb + (ulong) (row0 + rr) * row_bytes;
        float sum = 0;
        if (type == 8) {
            const block_q8_0 *bq = (const block_q8_0 *) rowp + b;
            for (int i = 0; i < 8; i++) sum += dot(xv[i], q8_quad(bq->qs + 4 * i));
            sum *= __half2float(bq->d);
        } else {
            const block_q5_0 *bq = (const block_q5_0 *) rowp + b;
            const uint qh = as_type<uint>(make_uchar4(bq->qh[0], bq->qh[1], bq->qh[2], bq->qh[3]));
            for (int i = 0; i < 4; i++) {
                const uchar4 q = make_uchar4(bq->qs[4 * i + 0], bq->qs[4 * i + 1], bq->qs[4 * i + 2], bq->qs[4 * i + 3]);
                const uint hl = qh >> (4 * i), hh = qh >> (4 * i + 16);
                const float4 lo = q5_quad(q, hl);
                const float4 hi = q5_quad(make_uchar4((uchar) (q.x >> 4), (uchar) (q.y >> 4), (uchar) (q.z >> 4), (uchar) (q.w >> 4)), hh);
                sum += dot(xv[i], lo) + dot(xv[4 + i], hi);
            }
            sum *= __half2float(bq->d);
        }
        acc[rr] += wk * sum;
    }
}

__device__ void mv_epilogue(const Seg &S, uint row, float y, float *A, float *CS, const uchar *PB) {
    if (S.epi == 0) { A[S.out_off + row] = y; return; }
    // post short-conv (static taps) over channel `row`
    float *h = CS + S.cs_off + row * 3;
    const float *w = (const float *) (PB + S.convw_off) + row * 4;
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
    h[0] = h1; h[1] = h2; h[2] = y;
    float o = (y + conv) * 0.4472135954999579f;  // 1/sqrt(5)
    if (S.res_off >= 0) o += A[S.res_off + row];
    A[S.out_off + row] = o;
}

} // namespace

#define MV_NSG 4
#define MV_NR  2
#define MV_ROWS (MV_NSG * MV_NR)

// inputs are pre-normalized; x is read straight from device memory (L1/L2 cached), no staging/barriers
static __device__ __forceinline__ void mv(const MvArgs &args, const uchar *W, const uchar *PB,
                                          float *A, float *CS, [[maybe_unused]] float *quant_tiles) {
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
    const Seg &S = args.seg[si];
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 < S.nrows) {
        const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
        const uchar *base = S.weight_src == 1 ? PB : W;
        const uchar *wp[MV_NR];
        for (int rr = 0; rr < MV_NR; rr++) wp[rr] = base + wbase + (ulong) min(row0 + rr, S.nrows - 1) * S.row_bytes;
        float sumf[MV_NR] = {0.0f, 0.0f};
        const float *x = A + S.in_off;
        if (S.wtype == 12) dot_q4k<MV_NR>(wp, S.K / 256, x, lane, sumf);
#ifdef INK_ROCM_IQ3
        else if (S.wtype == 13) dot_q5k<MV_NR>(wp, S.K / QK_K, x, lane, quant_tiles + sg * QK_K, sumf);
#endif
        else if (S.wtype == 14) dot_q6k<MV_NR>(wp, S.K / 256, x, lane, sumf);
        else if (S.wtype == 18) dot_lowbit<block_iq3_xxs, MV_NR>(wp, S.K / QK_K, x, lane, sumf);
        else if (S.wtype == 23) dot_lowbit<block_iq4_xs, MV_NR>(wp, S.K / QK_K, x, lane, sumf);
        else if (S.wtype == 8) dot_q8_0<MV_NR>(wp, S.K / QK8_0, x, lane, sumf);
        else if (S.wtype == 30) dot_bf16<MV_NR>(wp, S.K, x, lane, sumf);
        else ink_trap();
        for (int rr = 0; rr < MV_NR; rr++) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0 && row0 + rr < S.nrows) mv_epilogue(S, row0 + rr, y, A, CS, PB);
        }
    }
}

INK_KERNEL(k_mv) {
    extern __shared__ float quant_tiles[];
    mv(arg_view<MvArgs>(packed_args), W, PB, A, CS, quant_tiles);
}

// Controlled B1 FFN only. Each router CTA independently normalizes the
// controller vector; CTA 0 also publishes it for the later expert consumer.
INK_KERNEL(k_ffn_norm_router) {
    const FfnRouterArgs args = arg<FfnRouterArgs>(packed_args);
    const Seg &S = args.router;
    const uint tid = threadIdx.x;
    const float r = rms_gain(A + args.ss_off, E / 32, 1e-6f);
    const float *w = (const float *) (PB + args.norm_w);
    alignas(16) __shared__ float x[E];
    for (uint i = tid; i < E; i += 128) {
        const float y = rms_weighted(A[S.in_off + i], r, w[i]);
        x[i] = y;
        if (blockIdx.x == 0) A[args.expert_x_off + i] = y;
    }
    __syncthreads();
    const uint lane = tid & 31;
    const uint row0 = blockIdx.x * MV_ROWS + (tid >> 5) * MV_NR;
    const uchar *wp[MV_NR];
    for (int rr = 0; rr < MV_NR; rr++) wp[rr] = PB + S.w_lo + (row0 + rr) * S.row_bytes;
    float sumf[MV_NR] = {};
    dot_q8_0<MV_NR>(wp, E / QK8_0, x, lane, sumf);
    for (int rr = 0; rr < MV_NR; rr++) {
        const float y = simd_sum(sumf[rr]);
        if (lane == 0) A[S.out_off + row0 + rr] = y;
    }
}

// Grouped FFN controller-down only. Use the same workgroup and arithmetic per arena.
INK_KERNEL(k_mv_ffn_ctrl) {
    extern __shared__ float quant_tiles[];
    const MvArgs &args = arg_view<MvArgs>(packed_args);
    mv(args, W, PB, A + blockIdx.y * args.tstride, CS, quant_tiles);
}

namespace {

template <int RHS>
__device__ __forceinline__ void mv_post_epilogue(const Seg &s, uint row, uint stride,
                                                 const float (&ys)[RHS], float *A, float *CS,
                                                 const uchar *PB, const VerifierPrefix &prefix) {
    float *h = CS + s.cs_off + row * 3u;
    const float *w = reinterpret_cast<const float *>(PB + s.convw_off) + row * 4u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    #pragma unroll
    for (int k = 0; k < RHS; ++k) {
        const int t = RHS - 1 - k;
        float *arena = A + t * stride;
        const float y = ys[t];
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        if (prefix && uint(k) + 3u < uint(RHS)) prefix.record(s.cs_off / 3u + row, uint(k), y);
        if (uint(k) + 1u == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        float o = (y + conv) * 0.4472135954999579f;
        if (s.res_off >= 0) o += arena[s.res_off + row];
        arena[s.out_off + row] = o;
    }
    if (!prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}

// Each lane decodes its 8-element Q8_0 slice once into registers for all RHS arenas.
template <int RHS, int NR = MV_NR, bool FusePost = true>
__device__ __forceinline__ void mv_q8_tile(const Seg &s, uint row0, uint stride, const uchar *base,
                                          const uchar *PB, float *A, float *CS, uint lane,
                                          const ArgPack &packed_args) {
    const uchar *w[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        w[r] = base + ulong(min(row0 + r, s.nrows - 1)) * s.row_bytes;
    }
    const uint grp = lane & 3u;
    const int nb = int(s.K / QK8_0);
    float sum[RHS][NR] = {};
    for (int ib = int(lane >> 2); ib < nb; ib += 8) {
        const float *x = A + s.in_off + ib * QK8_0 + grp * 8u;
        float4 v0[RHS], v1[RHS];
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            v0[t] = *reinterpret_cast<const float4 *>(x + t * stride);
            v1[t] = *reinterpret_cast<const float4 *>(x + t * stride + 4);
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const auto &b = reinterpret_cast<const block_q8_0 *>(w[r])[ib];
            const float d = __half2float(b.d);
            int8_t qs[8];
            ink_memcpy(qs, b.qs + grp * 8u, 8);
            const float q0 = float(qs[0]), q1 = float(qs[1]), q2 = float(qs[2]), q3 = float(qs[3]);
            const float q4 = float(qs[4]), q5 = float(qs[5]), q6 = float(qs[6]), q7 = float(qs[7]);
            #pragma unroll
            for (int t = 0; t < RHS; ++t) {
                const float p = fmaf(v0[t].x, q0, fmaf(v0[t].y, q1, fmaf(v0[t].z, q2, v0[t].w * q3)))
                              + fmaf(v1[t].x, q4, fmaf(v1[t].y, q5, fmaf(v1[t].z, q6, v1[t].w * q7)));
                sum[t][r] = fmaf(d, p, sum[t][r]);
            }
        }
    }
    if constexpr (FusePost) {
        if (s.epi != 0) {
            const VerifierPrefix prefix = VerifierPrefix::read(packed_args);
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                float ys[RHS];
                #pragma unroll
                for (int t = 0; t < RHS; ++t) ys[t] = simd_sum(sum[t][r]);
                if (lane == 0 && row0 + r < s.nrows) {
                    mv_post_epilogue<RHS>(s, row0 + r, stride, ys, A, CS, PB, prefix);
                }
            }
            return;
        }
    }
    #pragma unroll
    for (int t = 0; t < RHS; ++t) {
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float y = simd_sum(sum[t][r]);
            if (lane == 0 && row0 + r < s.nrows) A[t * stride + s.out_off + row0 + r] = y;
        }
    }
}

} // namespace

INK_KERNEL(k_mv_q8_proj) {
    const auto &batch = arg_view<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * MV_ROWS + (threadIdx.x >> 5) * MV_NR;
    if (row0 >= s.nrows) return;
    constexpr uint tile_width = 4;
    const uint token = blockIdx.y * tile_width;
    const uint lane = threadIdx.x & 31;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    float *arena = A + token * args.tstride;
    const uint n = min(tile_width, batch.tokens - token);
    switch (n) {
        case 1: mv_q8_tile<1, MV_NR, true>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 2: mv_q8_tile<2, MV_NR, true>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 3: mv_q8_tile<3, MV_NR, true>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        default: mv_q8_tile<4, MV_NR, true>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
    }
}

INK_KERNEL(k_mv_q8_proj_1r) {
    const auto &batch = arg_view<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = blockIdx.x - s.tg_start;
    if (row0 >= s.nrows) return;
    constexpr uint tile_width = 4;
    const uint token = blockIdx.y * tile_width;
    const uint lane = threadIdx.x & 31;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    float *arena = A + token * args.tstride;
    const uint n = min(tile_width, batch.tokens - token);
    switch (n) {
        case 1: mv_q8_tile<1, 1, false>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 2: mv_q8_tile<2, 1, false>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 3: mv_q8_tile<3, 1, false>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        default: mv_q8_tile<4, 1, false>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
    }
}

namespace {

// Same lane ownership, per-block arithmetic and wave sum as the generic
// projection. Only independent RHS are interleaved; scale Q6_K after its four sums.
template <int RHS>
__device__ __forceinline__ void q6k_rhs(const uchar *w, int nb, const float *x, uint stride,
                                       uint lane, float (&acc)[RHS]) {
    const int tid = lane >> 1, ip = tid >> 3, l0 = 4 * (tid & 7), is = 8 * ip + (l0 >> 4);
    for (int ib = int(lane & 1u); ib < nb; ib += 2) {
        const auto &b = reinterpret_cast<const block_q6_K *>(w)[ib];
        const uchar *q1 = b.ql + 64 * ip + l0;
        const uchar *q2 = q1 + 32;
        const uchar *qh = b.qh + 32 * ip + l0;
        const int8_t *sc = b.scales + is;
        float sums[RHS][4] = {};
        #pragma unroll 1
        for (int l = 0; l < 4; ++l) {
            const float q0 = ((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32;
            const float q1h = ((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32;
            const float q2h = ((q1[l] >> 4) | (qh[l] & 0x30)) - 32;
            const float q3 = ((q2[l] >> 4) | ((qh[l] & 0xC0) >> 2)) - 32;
            #pragma unroll
            for (int t = 0; t < RHS; ++t) {
                const float *v = x + ib * QK_K + 128 * ip + l0 + l + t * stride;
                sums[t][0] += v[0] * q0;
                sums[t][1] += v[32] * q1h;
                sums[t][2] += v[64] * q2h;
                sums[t][3] += v[96] * q3;
            }
        }
        const float d = __half2float(b.d);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            acc[t] += d * (sums[t][0] * sc[0] + sums[t][1] * sc[2] + sums[t][2] * sc[4] + sums[t][3] * sc[6]);
        }
    }
}

#ifdef INK_ROCM_IQ3
template <int RHS>
__device__ __forceinline__ void q5k_rhs2(const uchar *w0, const uchar *w1, int nb, const float *x,
                                         uint stride, uint lane, float (&acc)[MV_NR][RHS]) {
    const auto *b0 = reinterpret_cast<const block_q5_K *>(w0);
    const auto *b1 = reinterpret_cast<const block_q5_K *>(w1);
    const uint i = 64u * (lane >> 3) + 4u * (lane & 7u);
    for (int ib = 0; ib < nb; ++ib) {
        const float *xbase = x + ib * QK_K + i;
        float4 v0[RHS], v1[RHS];
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = xbase + t * stride;
            v0[t] = *reinterpret_cast<const float4 *>(v);
            v1[t] = *reinterpret_cast<const float4 *>(v + 32);
        }
        float4 lo, hi;
        ink_quant::load_q5k_lane_reg(b0[ib], lane, lo, hi);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[0][t] += dot(v0[t], lo) + dot(v1[t], hi);
        ink_quant::load_q5k_lane_reg(b1[ib], lane, lo, hi);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[1][t] += dot(v0[t], lo) + dot(v1[t], hi);
    }
}

__device__ __forceinline__ void q5k_rhs_dyn(const uchar *w, int nb, const float *x, uint stride,
                                            uint lane, uint n, float (&acc)[8]) {
    const uint i = 64u * (lane >> 3) + 4u * (lane & 7u);
    for (int ib = 0; ib < nb; ++ib) {
        float4 lo, hi;
        ink_quant::load_q5k_lane_reg(reinterpret_cast<const block_q5_K *>(w)[ib], lane, lo, hi);
        const float *base_v = x + ib * QK_K + i;
        #pragma unroll 1
        for (uint t = 0; t < n; ++t) {
            const float *v = base_v + t * stride;
            acc[t] += dot(*reinterpret_cast<const float4 *>(v), lo)
                    + dot(*reinterpret_cast<const float4 *>(v + 32), hi);
        }
    }
}
#endif

template <int RHS>
__device__ __forceinline__ void q4k_rhs2(const uchar *w0, const uchar *w1, int nb, const float *x,
                                         uint stride, uint lane, float (&acc)[MV_NR][RHS]) {
    const auto *b0 = reinterpret_cast<const block_q4_K *>(w0);
    const auto *b1 = reinterpret_cast<const block_q4_K *>(w1);
    const uint i = 64u * (lane >> 3) + 4u * (lane & 7u);
    for (int ib = 0; ib < nb; ++ib) {
        const float *xbase = x + ib * QK_K + i;
        float4 v0[RHS], v1[RHS];
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = xbase + t * stride;
            v0[t] = *reinterpret_cast<const float4 *>(v);
            v1[t] = *reinterpret_cast<const float4 *>(v + 32);
        }
        float4 lo, hi;
        ink_quant::load_q4k_lane_reg(b0[ib], lane, lo, hi);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[0][t] += dot(v0[t], lo) + dot(v1[t], hi);
        ink_quant::load_q4k_lane_reg(b1[ib], lane, lo, hi);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[1][t] += dot(v0[t], lo) + dot(v1[t], hi);
    }
}

template <int RHS>
__device__ __forceinline__ void bf16_rhs2(const uchar *w0, const uchar *w1, int K, const float *x,
                                          uint stride, uint lane, float (&acc)[MV_NR][RHS]) {
    for (int i = int(lane) * 8; i < K; i += 256) {
        float4 v0[RHS], v1[RHS];
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = x + i + t * stride;
            v0[t] = *reinterpret_cast<const float4 *>(v);
            v1[t] = *reinterpret_cast<const float4 *>(v + 4);
        }
        const ushort4 a0 = *reinterpret_cast<const ushort4 *>(w0 + 2 * i);
        const ushort4 b0 = *reinterpret_cast<const ushort4 *>(w0 + 2 * i + 8);
        const float4 wa0 = make_float4(bf16f(a0.x), bf16f(a0.y), bf16f(a0.z), bf16f(a0.w));
        const float4 wb0 = make_float4(bf16f(b0.x), bf16f(b0.y), bf16f(b0.z), bf16f(b0.w));
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[0][t] += dot(v0[t], wa0) + dot(v1[t], wb0);
        const ushort4 a1 = *reinterpret_cast<const ushort4 *>(w1 + 2 * i);
        const ushort4 b1 = *reinterpret_cast<const ushort4 *>(w1 + 2 * i + 8);
        const float4 wa1 = make_float4(bf16f(a1.x), bf16f(a1.y), bf16f(a1.z), bf16f(a1.w));
        const float4 wb1 = make_float4(bf16f(b1.x), bf16f(b1.y), bf16f(b1.z), bf16f(b1.w));
        #pragma unroll
        for (int t = 0; t < RHS; ++t) acc[1][t] += dot(v0[t], wa1) + dot(v1[t], wb1);
    }
}

template <int RHS>
__device__ __forceinline__ void mv_qk_tile(const Seg &s, uint row0, uint stride, const uchar *base,
                                          const uchar *PB, float *arena, float *CS, uint lane,
                                          const ArgPack &packed_args) {
    const float *x = arena + s.in_off;
    float acc[MV_NR][RHS] = {};
    const uint r1 = min(row0 + 1u, s.nrows - 1u);
    const uchar *w0 = base + ulong(row0) * s.row_bytes;
    const uchar *w1 = base + ulong(r1) * s.row_bytes;
    if (s.wtype == 12) {
        q4k_rhs2(w0, w1, s.K / QK_K, x, stride, lane, acc);
    }
    #ifdef INK_ROCM_IQ3
    else if (s.wtype == 13) {
        q5k_rhs2(w0, w1, s.K / QK_K, x, stride, lane, acc);
    }
    #endif
    else if (s.wtype == 30) {
        bf16_rhs2(w0, w1, s.K, x, stride, lane, acc);
    } else {
        for (uint rr = 0; rr < MV_NR; ++rr) {
            const uint row = row0 + rr;
            if (row >= s.nrows) break;
            const uchar *w = base + ulong(row) * s.row_bytes;
            if (s.wtype == 18) lowbit_rhs<block_iq3_xxs>(w, s.K / QK_K, x, stride, lane, acc[rr]);
            else if (s.wtype == 23) lowbit_rhs<block_iq4_xs>(w, s.K / QK_K, x, stride, lane, acc[rr]);
            else q6k_rhs(w, s.K / QK_K, x, stride, lane, acc[rr]);
        }
    }
    if (s.epi != 0) {
        const VerifierPrefix prefix = VerifierPrefix::read(packed_args);
        #pragma unroll
        for (uint rr = 0; rr < MV_NR; ++rr) {
            const uint row = row0 + rr;
            if (row >= s.nrows) break;
            float ys[RHS];
            #pragma unroll
            for (int t = 0; t < RHS; ++t) ys[t] = simd_sum(acc[rr][t]);
            if (lane == 0) mv_post_epilogue<RHS>(s, row, stride, ys, arena, CS, PB, prefix);
        }
        return;
    }
    #pragma unroll
    for (uint rr = 0; rr < MV_NR; ++rr) {
        const uint row = row0 + rr;
        if (row >= s.nrows) break;
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float y = simd_sum(acc[rr][t]);
            if (lane == 0) arena[t * stride + s.out_off + row] = y;
        }
    }
}


#ifdef INK_ROCM_IQ3
struct VerifyQ5Head {
    uint weight_lo, weight_hi, row_bytes, nrows, k;
    uint input, stride, logits, extra_logits, width;
};
static_assert(sizeof(VerifyQ5Head) == 40);

// Share the activation vector loads across MV_NR=2 rows per wave (bit-identical FP32).
template <int RHS>
__device__ __forceinline__ void verify_q5_head(VerifyQ5Head a, const uchar *W, float *A,
                                               [[maybe_unused]] float *tiles) {
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint first = blockIdx.x * MV_ROWS + sg * MV_NR;
    if (first >= a.nrows) return;
    const auto *base = W + ((ulong(a.weight_hi) << 32) | a.weight_lo);
    const uint r1 = min(first + 1u, a.nrows - 1u);
    const auto *b0 = reinterpret_cast<const block_q5_K *>(base + ulong(first) * a.row_bytes);
    const auto *b1 = reinterpret_cast<const block_q5_K *>(base + ulong(r1) * a.row_bytes);
    const uint nb = a.k / QK_K;
    const uint i = 64u * (lane >> 3) + 4u * (lane & 7u);
    float sums[MV_NR][RHS] = {};
    #pragma unroll 1
    for (uint ib = 0; ib < nb; ++ib) {
        float4 lo0, hi0, lo1, hi1;
        ink_quant::load_q5k_lane_reg(b0[ib], lane, lo0, hi0);
        ink_quant::load_q5k_lane_reg(b1[ib], lane, lo1, hi1);
        #if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
        #endif
        const float *xbase = A + a.input + ib * QK_K + i;
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = xbase + t * a.stride;
            const float4 v0 = *reinterpret_cast<const float4 *>(v);
            const float4 v1 = *reinterpret_cast<const float4 *>(v + 32);
            sums[0][t] += dot(v0, lo0) + dot(v1, hi0);
            sums[1][t] += dot(v0, lo1) + dot(v1, hi1);
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
        }
    }
    #pragma unroll
    for (uint rr = 0; rr < MV_NR; ++rr) {
        const uint row = first + rr;
        if (row < a.nrows) {
            #pragma unroll
            for (int t = 0; t < RHS; ++t) {
                const float sum = simd_sum(sums[rr][t]);
                if (lane == 0) {
                    const uint dst = t == 0 ? a.logits : a.extra_logits + (t - 1) * a.nrows;
                    A[dst + row] = sum;
                }
            }
        }
    }
}

__device__ __forceinline__ void verify_q5_head_dyn(VerifyQ5Head a, const uchar *W, float *A) {
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint first = blockIdx.x * MV_ROWS + sg * MV_NR;
    const auto *base = W + ((ulong(a.weight_hi) << 32) | a.weight_lo);
    for (uint row = first; row < min(first + MV_NR, a.nrows); ++row) {
        float sums[8] = {};
        q5k_rhs_dyn(base + ulong(row) * a.row_bytes, a.k / QK_K, A + a.input,
                    a.stride, lane, a.width, sums);
        #pragma unroll 1
        for (uint t = 0; t < a.width; ++t) {
            const float sum = simd_sum(sums[t]);
            if (lane == 0) {
                const uint dst = t == 0 ? a.logits : a.extra_logits + (t - 1u) * a.nrows;
                A[dst + row] = sum;
            }
        }
    }
}
#endif

} // namespace

#ifdef INK_ROCM_IQ3
INK_KERNEL(k_verify_q5_head) {
    extern __shared__ float tiles[];
    const auto a = arg<VerifyQ5Head>(packed_args);
    switch (a.width) {
        case 1: verify_q5_head<1>(a, W, A, tiles); break;
        case 2: verify_q5_head<2>(a, W, A, tiles); break;
        case 3: verify_q5_head<3>(a, W, A, tiles); break;
        default: verify_q5_head<4>(a, W, A, tiles); break;
    }
}

INK_KERNEL(k_verify_q5_head_wide) {
    const auto a = arg<VerifyQ5Head>(packed_args);
    verify_q5_head_dyn(a, W, A);
}
#endif

INK_KERNEL(k_mv_qk_proj) {
    const auto &batch = arg_view<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint row0 = (blockIdx.x - s.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= s.nrows) return;
    constexpr uint tile_width = 4u;
    const uint token = blockIdx.y * tile_width;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    float *arena = A + token * args.tstride;
    const uint n = min(tile_width, batch.tokens - token);
    switch (n) {
        case 1: mv_qk_tile<1>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 2: mv_qk_tile<2>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        case 3: mv_qk_tile<3>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
        default: mv_qk_tile<4>(s, row0, args.tstride, base, PB, arena, CS, lane, packed_args); break;
    }
}

namespace {

#define GU_NSG 4

// One wave computes gate row i and up row i of one expert -> SiTU.
template <bool Direct = false>
__device__ __forceinline__ void moe_gu(const MoeArgs &a, const uchar *W, float *A,
                                       uint k, const HotWeights *hot = nullptr) {
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = (int) A[a.sel_off + k];
    if (e < 0) {
        if (lane == 0) A[a.act_off + k * FF + (blockIdx.x * GU_NSG + sg)] = 0.0f;
        return;
    }
    const uint i = blockIdx.x * GU_NSG + sg;
    const uint ff = a.gu_expert_bytes / (2u * a.gu_row_bytes);
    const ulong base = (ulong(a.gu_hi) << 32 | a.gu_lo) + (ulong) e * a.gu_expert_bytes;
    const uchar *expert = W + base;
    if constexpr (Direct) expert = hot->expert(expert, e, a.gu_expert_bytes, hot->gu_lo, hot->gu_hi);
    const uchar *wp[2] = { expert + (ulong) i * a.gu_row_bytes,
                           expert + (ulong) (ff + i) * a.gu_row_bytes };
    float sumf[2] = {0.0f, 0.0f};
    if (a.gu_row_bytes == (E / 256) * 144u)      dot_q4k<2>(wp, E / 256, A + a.x_off, lane, sumf);
    else if (a.gu_row_bytes == (E / 256) * 110u) dot_q3k<2>(wp, E / 256, A + a.x_off, lane, sumf);
    else if (a.gu_row_bytes == (E / 256) * 84u)  dot_q2k<2>(wp, E / 256, A + a.x_off, lane, sumf);
    const float gt = simd_sum(sumf[0]), up = simd_sum(sumf[1]);
    if (lane == 0) {
        const float act = a.beta * tanhf(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanhf(up / a.lbeta) : up);
        A[a.act_off + k * FF + i] = act;
    }
}

__device__ __forceinline__ void moe_post(const MoeArgs &a, const uchar *PB, float *A,
                                         float *CS, uint row, float y) {
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    moe_post_channel(h, w, A[a.res_off + row], A + a.out_off + row, y);
}

// Down projection for all TOPK experts at once + weighted sum. Q8_0 or Q5_0 rows (K = FF);
// lane handles (expert, block) items f = lane + 32*s (TOPK*36 = 288 = 9*32).
#define DN_NSG 2
#define DN_NR  2

template <bool StoreSum, bool Direct = false>
__device__ __forceinline__ void moe_down(const MoeArgs &a, const uchar *W, const uchar *PB,
                                         float *A, float *CS, uint sum_off,
                                         const HotWeights *hot = nullptr) {
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint row0 = (tg * DN_NSG + sg) * DN_NR;
    const ulong base = ulong(a.dn_hi) << 32 | a.dn_lo;
    float acc[DN_NR] = {0.0f, 0.0f};
    if (a.dn_type == 11u || a.dn_type == 10u) {
        const int nb = int(a.dn_row_bytes / (a.dn_type == 11u ? 110u : 84u));
        for (int k = 0; k < TOPK; ++k) {
            const int e = (int) A[a.sel_off + k];
            if (e < 0) continue;
            const float weight = A[a.sel_off + TOPK + k];
            const uchar *expert = W + base + (ulong) e * a.dn_expert_bytes;
            if constexpr (Direct) expert = hot->expert(expert, e, a.dn_expert_bytes, hot->dn_lo, hot->dn_hi);
            const uchar *wp[DN_NR] = {
                expert + (ulong) (row0 + 0u) * a.dn_row_bytes,
                expert + (ulong) (row0 + 1u) * a.dn_row_bytes
            };
            float sumf[DN_NR] = {0.0f, 0.0f};
            if (a.dn_type == 11u) dot_q3k<DN_NR>(wp, nb, A + a.act_off + k * FF, lane, sumf);
            else                  dot_q2k<DN_NR>(wp, nb, A + a.act_off + k * FF, lane, sumf);
            acc[0] = fmaf(weight, sumf[0], acc[0]);
            acc[1] = fmaf(weight, sumf[1], acc[1]);
        }
    } else {
        for (int s = 0; s < 9; s++) {
            const int f = lane + 32 * s, k = f / 36, b = f % 36;
            const float4 *x4 = (const float4 *) (A + a.act_off + k * FF + b * 32);
            float4 xv[8];
            for (int i = 0; i < 8; i++) xv[i] = x4[i];
            const int e = (int) A[a.sel_off + k];
            if (e < 0) continue;
            const uchar *expert = W + base + (ulong) e * a.dn_expert_bytes;
            if constexpr (Direct) expert = hot->expert(expert, e, a.dn_expert_bytes, hot->dn_lo, hot->dn_hi);
            down_rows<DN_NR>(expert, row0, a.dn_row_bytes, a.dn_type, b, xv, A[a.sel_off + TOPK + k], acc);
        }
    }
    for (int rr = 0; rr < DN_NR; rr++) {
        const float y = simd_sum(acc[rr]);
        if (lane == 0) {
            const uint row = row0 + rr;
            if constexpr (StoreSum) A[sum_off + row] = y;
            else moe_post(a, PB, A, CS, row, y);
        }
    }
}

} // namespace

INK_KERNEL(k_moe_gu) {
    moe_gu(arg<MoeArgs>(packed_args), W, A, blockIdx.y);
}

#if defined(__CUDACC__)
namespace {
using ink_routed_q4::ActivationGroup;

struct alignas(16) MoeQ8Lds {
    ActivationGroup x[E / 32];
    int32_t half_sum[E / 16];
};

// Lane j of a row owns qs bytes [16j, 16j + 16) of each Q4_K block: values 16(j % 2).. of
// group 2(j / 2) in the low nibbles and of group 2(j / 2) + 1 in the high nibbles.
__device__ __forceinline__ float q4k_q8_dot(uint4 head, uint4 qs, uint j, uint block,
                                            const MoeQ8Lds &x) {
    const uint32_t scales[3] = {head.y, head.z, head.w};
    half dm[2];
    ink_memcpy(dm, &head, sizeof(dm));
    const uint g = 2 * (j / 2), h = j % 2, xg = block * 8 + g;
    const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
    int lo = 0, hi = 0;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        lo = ink_dot4_s8(words[i] & 0x0f0f0f0fu, x.x[xg].values.q[4 * h + i], lo);
        hi = ink_dot4_s8((words[i] >> 4) & 0x0f0f0f0fu, x.x[xg + 1].values.q[4 * h + i], hi);
    }
    const float d = __half2float(dm[0]), dmin = __half2float(dm[1]);
    const auto s0 = ink_routed_q4::scale_min(scales, g), s1 = ink_routed_q4::scale_min(scales, g + 1);
    return x.x[xg].values.d * (d * s0.scale * lo - dmin * s0.min * x.half_sum[2 * xg + h])
         + x.x[xg + 1].values.d * (d * s1.scale * hi - dmin * s1.min * x.half_sum[2 * xg + 2 + h]);
}
} // namespace

// Grid (groups / 16), 128 threads: eight lanes per group.
INK_KERNEL(k_quantize_q8_groups) {
    const auto a = arg<Q8GroupArgs>(packed_args);
    const uint g = blockIdx.x * 16 + threadIdx.x / 8;
    if (g >= a.groups) return;
    auto *out = reinterpret_cast<ActivationGroup *>(A + a.out_off);
    ink_routed_q4::quantize_group(A + a.in_off + 32 * g, out[g], threadIdx.x % 8);
}

// Q4_K gate/up against the expert input's activation groups. Grid (FF / 8, TOPK), 128 threads: gate rows
// i..i+7 and up rows FF+i..FF+i+7 of the expert routed in slot blockIdx.y, 8 lanes per row.
INK_KERNEL(k_moe_gu_q8) {
    const auto a = arg<MoeQ8Args>(packed_args);
    const MoeArgs &m = a.moe;
    __shared__ MoeQ8Lds x;
    __shared__ float rows[16];
    const uint tid = threadIdx.x, row = tid / 8, j = tid % 8, k = blockIdx.y;
    const uint i = blockIdx.x * 8 + row % 8;
    const int e = int(A[m.sel_off + k]);
    const uchar *w = W + (ulong(m.gu_hi) << 32 | m.gu_lo) + ulong(e) * m.gu_expert_bytes
                   + ulong(row < 8 ? i : FF + i) * m.gu_row_bytes;
    constexpr uint nb = E / QK_K;
    uint4 head[nb], qs[nb];
    #pragma unroll
    for (uint b = 0; b < nb; ++b) {
        head[b] = *reinterpret_cast<const uint4 *>(w + b * sizeof(block_q4_K));
        qs[b] = *reinterpret_cast<const uint4 *>(w + b * sizeof(block_q4_K) + 16 + 16 * j);
    }
    const auto *src = reinterpret_cast<const uint4 *>(A + a.q8_off);
    for (uint n = tid; n < sizeof(x.x) / 16; n += blockDim.x) reinterpret_cast<uint4 *>(x.x)[n] = src[n];
    __syncthreads();
    for (uint n = tid; n < E / 16; n += blockDim.x) {
        int s = 0;
        #pragma unroll
        for (uint q = 0; q < 4; ++q) s = ink_dot4_s8(0x01010101u, x.x[n / 2].values.q[4 * (n % 2) + q], s);
        x.half_sum[n] = s;
    }
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (uint b = 0; b < nb; ++b) acc += q4k_q8_dot(head[b], qs[b], j, b, x);
    for (uint offset = 4; offset != 0; offset /= 2) acc += ink_subwarp_xor<8>(acc, int(offset));
    if (j == 0) rows[row] = acc;
    __syncthreads();
    if (tid < 8) {
        const float gt = rows[tid], up = rows[8 + tid];
        const float act = m.beta * tanhf(gt / m.beta) * sigm(gt) * (m.lbeta > 0 ? m.lbeta * tanhf(up / m.lbeta) : up);
        A[m.act_off + k * FF + blockIdx.x * 8 + tid] = act;
    }
}

// Q8_0 / Q5_0 down rows of all TOPK experts against the SiTU activation groups, then the
// post-conv epilogue. Grid (E / 4), 128 threads: four rows per CTA, each lane taking
// (slot, block, quarter) items of eight values.
INK_KERNEL(k_moe_down_q8) {
    using ink_routed_gu::le16;
    using ink_routed_gu::le32;
    constexpr uint rows = 4, blocks = FF / 32;
    const auto a = arg<MoeQ8Args>(packed_args);
    const MoeArgs &m = a.moe;
    const uint tid = threadIdx.x, row0 = blockIdx.x * rows;
    const auto *x = reinterpret_cast<const ActivationGroup *>(A + a.q8_off);
    const ulong base = ulong(m.dn_hi) << 32 | m.dn_lo;
    float acc[rows] = {};
    for (uint item = tid; item < TOPK * blocks * 4; item += blockDim.x) {
        const uint k = item / (blocks * 4), b = item / 4 % blocks, q = item % 4;
        const auto &g = x[k * blocks + b].values;
        const float scale = g.d * A[m.sel_off + TOPK + k];
        const uchar *rows0 = W + base + ulong(int(A[m.sel_off + k])) * m.dn_expert_bytes
                           + ulong(row0) * m.dn_row_bytes;
        if (m.dn_type == 8) {
            #pragma unroll
            for (uint r = 0; r < rows; ++r) {
                const uchar *blk = rows0 + r * m.dn_row_bytes + b * sizeof(block_q8_0);
                const int dot = ink_dot4_s8(le32(blk + 6 + 8 * q), g.q[2 * q + 1],
                                            ink_dot4_s8(le32(blk + 2 + 8 * q), g.q[2 * q]));
                acc[r] += __half2float(__ushort_as_half(ushort(le16(blk)))) * scale * float(dot);
            }
        } else {
            const uint32_t x0 = g.q[q], x1 = g.q[q + 4];
            const int sum = ink_dot4_s8(0x01010101u, x1, ink_dot4_s8(0x01010101u, x0));
            // Bit i of h becomes the fifth bit of byte i.
            const auto high = [](uint32_t h) {
                return ((h << 4) & 0x10u) | ((h << 11) & 0x1000u) | ((h << 18) & 0x100000u) | ((h << 25) & 0x10000000u);
            };
            #pragma unroll
            for (uint r = 0; r < rows; ++r) {
                const uchar *blk = rows0 + r * m.dn_row_bytes + b * sizeof(block_q5_0);
                const uint32_t qh = le32(blk + 2), qs = le32(blk + 6 + 4 * q);
                const uint32_t v0 = (qs & 0x0f0f0f0fu) | high(qh >> (4 * q));
                const uint32_t v1 = ((qs >> 4) & 0x0f0f0f0fu) | high(qh >> (4 * q + 16));
                const int dot = ink_dot4_s8(v1, x1, ink_dot4_s8(v0, x0)) - 16 * sum;
                acc[r] += __half2float(__ushort_as_half(ushort(le16(blk)))) * scale * float(dot);
            }
        }
    }
    __shared__ float partial[4][rows];
    #pragma unroll
    for (uint r = 0; r < rows; ++r) {
        const float s = simd_sum(acc[r]);
        if (tid % 32 == 0) partial[tid / 32][r] = s;
    }
    __syncthreads();
    if (tid < rows) {
        const float y = partial[0][tid] + partial[1][tid] + partial[2][tid] + partial[3][tid];
        moe_post(m, PB, A, CS, row0 + tid, y);
    }
}
#endif

INK_KERNEL(k_moe_down) {
    moe_down<false>(arg<MoeArgs>(packed_args), W, PB, A, CS, 0);
}

// Same per-token workgroups as scalar GU/down, with grid.z equal to the chunk's token_count.
INK_KERNEL(k_moe_gu_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    moe_gu(batch.moe, W, batch.arena(A, blockIdx.z), blockIdx.y);
}

extern "C" __global__ __launch_bounds__(128) void k_q4_route_sparse(const uchar *W, float *A,
    HotArgs<MoeBatchArgs> args, uint *scratch) {
    const auto &batch = args.moe;
    const ink_routed_q4::Scratch work{scratch, batch.token_count};
    for (uint j = blockIdx.y; j < work.total()[0]; j += gridDim.y) {
        const uint a = work.sparse()[j];
        moe_gu<true>(batch.moe, W, batch.arena(A, a / TOPK), a % TOPK, &args.hot);
    }
}

INK_KERNEL(k_moe_down_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    moe_down<true>(batch.moe, W, PB, batch.arena(A, blockIdx.z), CS, batch.sum_off);
}

INK_KERNEL(k_moe_gu_hot) {
    const auto args = arg<HotArgs<MoeArgs>>(packed_args);
    moe_gu<true>(args.moe, W, A, blockIdx.y, &args.hot);
}

INK_KERNEL(k_moe_down_hot) {
    const auto args = arg<HotArgs<MoeArgs>>(packed_args);
    moe_down<false, true>(args.moe, W, PB, A, CS, 0, &args.hot);
}

INK_KERNEL(k_moe_gu_batch_hot) {
    const auto args = arg<HotArgs<MoeBatchArgs>>(packed_args);
    moe_gu<true>(args.moe.moe, W, args.moe.arena(A, blockIdx.z), blockIdx.y, &args.hot);
}

INK_KERNEL(k_moe_down_batch_hot) {
    const auto args = arg<HotArgs<MoeBatchArgs>>(packed_args);
    moe_down<true, true>(args.moe.moe, W, PB, args.moe.arena(A, blockIdx.z), CS, args.moe.sum_off, &args.hot);
}

// One token, E / 128 workgroups of 128 threads. The host launches in chronological order.
INK_KERNEL(k_moe_post_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *arena = batch.arena(A, 0);
    moe_post(batch.moe, PB, arena, CS, row, arena[batch.sum_off + row]);
}

// A thread owns one channel, keeping its oldest-to-newest taps through the whole chunk.
template<bool Prefix>
__device__ __forceinline__ void moe_post_chunk(const MoeBatchArgs &batch, const uchar *PB,
                                              float *A, float *CS, VerifierPrefix prefix = {}) {
    const MoeArgs &a = batch.moe;
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint token = 0; token < batch.token_count; ++token) {
        float *arena = batch.arena(A, token);
        const float y = arena[batch.sum_off + row];
        const float conv = moe_post_conv(w, h0, h1, h2, y);
        h0 = h1; h1 = h2; h2 = y;
        if constexpr (Prefix) {
            if (prefix && token + 3u < batch.token_count) prefix.record(a.cs_off / 3 + row, token, y);
            if (token + 1 == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        }
        arena[a.out_off + row] = moe_post_output(arena[a.res_off + row], y, conv);
    }
    if (!Prefix || !prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}
INK_KERNEL(k_moe_post_chunk) {
    moe_post_chunk<false>(arg<MoeBatchArgs>(packed_args), PB, A, CS);
}
INK_KERNEL(k_moe_post_chunk_prefix) {
    moe_post_chunk<true>(arg<MoeBatchArgs>(packed_args), PB, A, CS, VerifierPrefix::read(packed_args));
}

struct MsMoePostChunkArgs {
    uint out_off;
    int res_off;
    uint cs_off, convw_off, arena_stride, cs_ch_stride;
    uint sum_off;
    uint counts[8];
    uchar rows[8][36];
};
static_assert(sizeof(MsMoePostChunkArgs) == 348);

// Channel-parallel multistream MoE post-conv scan.
// Grid: (E / 128, 7, 1), block: 128. Replaces up to 240 MoePostBatch launches with 1.
INK_KERNEL(k_ms_moe_post_chunk) {
    const auto a = arg<MsMoePostChunkArgs>(packed_args);
    const uint ch = blockIdx.y;
    const uint n = a.counts[ch];
    if (n == 0) return;
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *h = CS + a.cs_off + ch * a.cs_ch_stride + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint k = 0; k < n; ++k) {
        float *arena = A + size_t(a.rows[ch][k]) * a.arena_stride;
        const float y = arena[a.sum_off + row];
        const float conv = moe_post_conv(w, h0, h1, h2, y);
        h0 = h1; h1 = h2; h2 = y;
        arena[a.out_off + row] = moe_post_output(arena[a.res_off + row], y, conv);
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}

// Parallel 4-tap FIR MoE post-conv for prefill (reads sum_off, writes disjoint out_off).
// Grid: (E / 64, token_count.div_ceil(8), 1), block: 64.
INK_KERNEL(k_moe_post_par) {
    const auto batch = arg<MoeBatchArgs>(packed_args);
    const MoeArgs &a = batch.moe;
    const uint ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= E) return;
    const uint t0 = blockIdx.y * 8u;
    const uint t1 = min(batch.token_count, t0 + 8u);
    if (t0 >= t1) return;
    const float *h = CS + a.cs_off + ch * 3;
    const float *w = reinterpret_cast<const float *>(PB + a.convw_off) + ch * 4;
    auto raw_at = [&](uint t) -> float {
        return batch.arena(A, t)[batch.sum_off + ch];
    };
    float h0 = t0 >= 3u ? raw_at(t0 - 3u) : h[t0];
    float h1 = t0 >= 2u ? raw_at(t0 - 2u) : h[t0 + 1u];
    float h2 = t0 >= 1u ? raw_at(t0 - 1u) : h[t0 + 2u];
    for (uint t = t0; t < t1; ++t) {
        float *arena = batch.arena(A, t);
        const float y = arena[batch.sum_off + ch];
        const float conv = moe_post_conv(w, h0, h1, h2, y);
        h0 = h1; h1 = h2; h2 = y;
        arena[a.out_off + ch] = moe_post_output(arena[a.res_off + ch], y, conv);
    }
}

// Publishes the final 3 raw taps from sum_off into CS after k_moe_post_par.
// Grid: (E / 64, 1, 1), block: 64.
INK_KERNEL(k_moe_post_cs) {
    const auto batch = arg<MoeBatchArgs>(packed_args);
    const MoeArgs &a = batch.moe;
    const uint ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= E) return;
    float *h = CS + a.cs_off + ch * 3;
    const float ho[3] = {h[0], h[1], h[2]};
    auto raw_at = [&](uint t) -> float {
        return batch.arena(A, t)[batch.sum_off + ch];
    };
#pragma unroll
    for (uint k = 0; k < 3u; ++k) {
        const uint src = batch.token_count + k;
        h[k] = src < 3u ? ho[src] : raw_at(src - 3u);
    }
}

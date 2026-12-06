// Pass-specific IMSA adapter kernels on the native HIP path: scalar (one-token) ports of
// k_ms_embed / k_ms_lora_a / k_ms_lora_b / k_ms_ctrl_gf / k_ms_out_prep from
// multistream.metal (pinned 4be5bed6; the Metal source is authoritative for the math - edit
// both together).
//
// Buffers: W = mmapped GGUF (quantized weights), PB = f32/bf16 params, A = f32 activation
// arena, ad = .imsa adapter payload in device memory (f16 LoRA pairs, f32 channel/head
// tensors). Every A offset below is an f32-element offset from the passed A, which the caller
// has already advanced to the selected arena row, so the pinned kernels' `m` terms are all 0.
// The arena is f32-only: where the pinned kernels read a f16 arena tensor, this ABI keeps the
// value in f32 at that word offset and re-rounds it through f16 inline (__half2float(
// __float2half_rn(x))), so no separate widening/conversion pass is needed. Only the .imsa
// adapter payload (`ad`) holds true f16 tensors. Adapter argument structs mirror the repr(C)
// layouts the host builds.
// "simdgroup" = 32 lanes (wave32, -mno-wavefrontsize64): sg = threadIdx.x / 32, lane = % 32.

#include "decode_common.h"
#include "dense_dequant.h"

constexpr int MS_TG = 256;                // threads per block for every kernel below
constexpr int MS_WAVES = MS_TG / 32;      // simdgroups per block (tg_sum width)
constexpr int MS_MAX_RANK = 64;           // adapter LoRA tmp slot width (arena lora_tmp)
constexpr int MS_HEAD_RANK_MAX = 128;     // z_sh width in k_ms_out_prep
constexpr uint MS_ABSENT = 0xFFFFFFFFu;   // "tensor absent" adapter byte offset

// MsLora.flags: which arena-side boundaries of a LoRA add were f16 in the pinned layout.
constexpr uint MS_LORA_IN_HALF = 1u;      // round x to f16 precision before the dot
constexpr uint MS_LORA_OUT_HALF = 2u;     // round the base before adding, round the result

// f16 rounding of an f32 arena value: what a f16 store would have carried.
__device__ __forceinline__ float ms_f16_round(float v) { return __half2float(__float2half_rn(v)); }

struct alignas(4) MsEmbed {
    uint emb_lo, emb_hi, row_bytes, norm_off, out_off;
    uint token, channel, ch_emb_off, delta_off;
    float eps;
};
static_assert(sizeof(MsEmbed) == 40);

struct alignas(4) MsLora {
    uint a_off, b_off, x_off, y_off, rank, in_dim, out_dim, tmp_off;
    uint flags;
    float scale;
};
static_assert(sizeof(MsLora) == 40);

struct alignas(4) MsCtrlGf {
    uint gain_w, forget_w, gh_off;
    uint tmp_gain_off, tmp_forget_off, gain_b_off, forget_b_off, rank;
    uint u_off, m_off, raw_off;
};
static_assert(sizeof(MsCtrlGf) == 44);

struct alignas(4) MsOut {
    uint fin_off, out_half_off;
    uint channel, output_slot, out_ch_emb_off, head_rank, head_w1_off, head_b1_off, head_w2_off;
};
static_assert(sizeof(MsOut) == 36);

// q4_K sub-block scale/minimum pair for sub-block j (same decode as state.hip's
// scale_min_k4 and kernels.metal's scale_min_k4).
__device__ __forceinline__ void ms_scale_min_k4(int j, const uchar *q, float &sc, float &mn) {
    if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---------------------------------------------------------------------------------------------
// Embedding: Q4_K row -> raw adapter delta -> RMSNorm -> channel embedding. E = 9 * 256
// elements per row, 256 threads, one block. The delta lands before the norm (raw residual);
// the channel embedding lands after it.

extern "C" __global__ void k_ms_embed(const uchar *W, const uchar *PB, float *A, const uchar *ad,
                                      MsEmbed a) {
    __shared__ float sh[32];
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    const ulong off = ((ulong) a.emb_hi << 32 | a.emb_lo) + (ulong) a.token * a.row_bytes;
    const ink_quant::block_q4_K *row = (const ink_quant::block_q4_K *) (W + off);
    const float *delta = a.delta_off != MS_ABSENT ? (const float *) (ad + a.delta_off) : nullptr;

    float v[9];
    float ss = 0.0f;
    for (int k = 0; k < 9; k++) {
        const int pair = tid / 64, l = tid % 64;
        const ink_quant::block_q4_K &b = row[k];
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        const uchar q = b.qs[pair * 32 + (l & 31)];
        const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
        float sc, mn;
        ms_scale_min_k4(sub, b.scales, sc, mn);
        float x = __half2float(b.d) * sc * qv - __half2float(b.dmin) * mn;
        if (delta != nullptr) x += delta[tid + k * 256];
        v[k] = x;
        ss += x * x;
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, MS_WAVES) / E + a.eps);
    const float *w = (const float *) (PB + a.norm_off);
    const float *ce = a.ch_emb_off != MS_ABSENT
        ? (const float *) (ad + a.ch_emb_off) + (ulong) a.channel * E
        : nullptr;
    for (int k = 0; k < 9; k++) {
        const int i = tid + k * 256;
        float o = v[k] * r * w[i];
        if (ce != nullptr) o += ce[i];
        A[a.out_off + i] = o;
    }
}

extern "C" __global__ void k_ms_embed_iq4_xs(const uchar *W, const uchar *PB, float *A,
                                             const uchar *ad, MsEmbed a) {
    __shared__ float sh[32];
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    const ulong off = ((ulong) a.emb_hi << 32 | a.emb_lo) + (ulong) a.token * a.row_bytes;
    const auto *row = reinterpret_cast<const ink_quant::block_iq4_xs *>(W + off);
    const float *delta = a.delta_off != MS_ABSENT ? (const float *) (ad + a.delta_off) : nullptr;

    float v[9];
    float ss = 0.0f;
    for (int k = 0; k < 9; k++) {
        const auto *block = reinterpret_cast<const uint8_t *>(row + k);
        const float scale = ink_quant::iq4_xs_scale(block, tid / 32, __half2float(row[k].d));
        float x = scale * ink_quant::iq4_xs_level(block, tid);
        if (delta != nullptr) x += delta[tid + k * 256];
        v[k] = x;
        ss += x * x;
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, MS_WAVES) / E + a.eps);
    const float *w = (const float *) (PB + a.norm_off);
    const float *ce = a.ch_emb_off != MS_ABSENT
        ? (const float *) (ad + a.ch_emb_off) + (ulong) a.channel * E
        : nullptr;
    for (int k = 0; k < 9; k++) {
        const int i = tid + k * 256;
        float o = v[k] * r * w[i];
        if (ce != nullptr) o += ce[i];
        A[a.out_off + i] = o;
    }
}

// ---------------------------------------------------------------------------------------------
// Pass-specific LoRA add, y += B @ (scale * (A @ x)). One block per rank row for the A half,
// 256 threads. The scale is applied to the rank-wide scratch here, exactly as the pinned
// kernel does, so neither the B half nor k_ms_ctrl_gf may apply it again.

extern "C" __global__ void k_ms_lora_a(float *A, const uchar *ad, MsLora a) {
    __shared__ float sh[32];
    const uint ri = blockIdx.x, tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    if (ri >= a.rank) return;
    const half *aw = (const half *) (ad + a.a_off) + (ulong) ri * a.in_dim;
    float acc = 0.0f;
    const float *x = A + a.x_off;
    if ((a.flags & MS_LORA_IN_HALF) != 0) {
        for (uint k = tid; k < a.in_dim; k += MS_TG) acc += __half2float(aw[k]) * ms_f16_round(x[k]);
    } else {
        for (uint k = tid; k < a.in_dim; k += MS_TG) acc += __half2float(aw[k]) * x[k];
    }
    const float sum = tg_sum(acc, sh, sg, lane, MS_WAVES);
    if (tid == 0) A[a.tmp_off + ri] = sum * a.scale;
}

extern "C" __global__ void k_ms_lora_b(float *A, const uchar *ad, MsLora a) {
    __shared__ float tmp[MS_MAX_RANK];
    const uint tid = threadIdx.x, o = blockIdx.x * MS_TG + tid;
    if (a.rank > MS_MAX_RANK) return;   // scratch slots and this staging array are that wide
    for (uint r = tid; r < a.rank; r += MS_TG) tmp[r] = A[a.tmp_off + r];
    __syncthreads();
    if (o >= a.out_dim) return;
    const half *bw = (const half *) (ad + a.b_off) + (ulong) o * a.rank;
    float acc = 0.0f;
    for (uint r = 0; r < a.rank; r++) acc += __half2float(bw[r]) * tmp[r];
    if ((a.flags & MS_LORA_OUT_HALF) != 0) {
        A[a.y_off + o] = ms_f16_round(ms_f16_round(A[a.y_off + o]) + acc);
    } else {
        A[a.y_off + o] += acc;
    }
}

// ---------------------------------------------------------------------------------------------
// Loop-controller gain/forget: bf16 base rows + already scaled f32 LoRA-B terms, then
// raw = u * (1 - tanh(forget)) + tanh(gain) * m. Grid E / 256, 256 threads, one block per
// row range; the base weights are [E][64] bf16 and gh is [64] f16-precision f32.

extern "C" __global__ void k_ms_ctrl_gf(const uchar *PB, float *A, const uchar *ad, MsCtrlGf a) {
    __shared__ float g[64];
    __shared__ float tg_gain[MS_MAX_RANK], tg_forget[MS_MAX_RANK];
    const uint tid = threadIdx.x, o = blockIdx.x * MS_TG + tid;
    if (a.rank > MS_MAX_RANK) return;
    if (tid < 64) g[tid] = ms_f16_round(A[a.gh_off + tid]);
    if (tid < a.rank) {
        tg_gain[tid] = A[a.tmp_gain_off + tid];
        tg_forget[tid] = A[a.tmp_forget_off + tid];
    }
    __syncthreads();
    if (o >= E) return;

    auto q8_dot64 = [&](uint off) -> float {
        const uchar *base = PB + off + (ulong) o * 68u;
        float acc = 0.0f;
        for (int b = 0; b < 2; b++) {
            const auto *blk = reinterpret_cast<const ink_quant::block_q8_0 *>(base + b * 34);
            const float d = __half2float(blk->d);
            float sub = 0.0f;
            for (int k = 0; k < 32; k++) {
                sub += float(blk->qs[k]) * g[b * 32 + k];
            }
            acc += sub * d;
        }
        return acc;
    };
    float gn = q8_dot64(a.gain_w);
    float fg = q8_dot64(a.forget_w);
    if (a.rank > 0) {
        const half *gb = (const half *) (ad + a.gain_b_off) + (ulong) o * a.rank;
        const half *fb = (const half *) (ad + a.forget_b_off) + (ulong) o * a.rank;
        for (uint r = 0; r < a.rank; r++) {
            gn += __half2float(gb[r]) * tg_gain[r];
            fg += __half2float(fb[r]) * tg_forget[r];
        }
    }
    const float u = A[a.u_off + o];
    const float mv = A[a.m_off + o];
    A[a.raw_off + o] = u * (1.0f - tanhf(fg)) + tanhf(gn) * mv;
}

// ---------------------------------------------------------------------------------------------
// Output prep: output channel embedding + optional per-channel gated bottleneck head, in place
// on the f32 final-norm row so the unrounded values stay readable downstream. E = 9 * 256
// elements, 256 threads, one block. The head owns channels 3..6 only, with a SiLU bottleneck.
// out_half_off (when present) receives the same value rounded through f16 and widened back to
// f32: that is exactly what a f16 store of this lane would carry, and it is a separate buffer
// so fin_off keeps the exact f32.

extern "C" __global__ void k_ms_out_prep(float *A, const uchar *ad, MsOut a) {
    __shared__ float sh[32];
    __shared__ float z_sh[MS_HEAD_RANK_MAX];
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    float *row = A + a.fin_off;
    float *round = a.out_half_off != MS_ABSENT ? A + a.out_half_off : nullptr;
    const float *oce = a.out_ch_emb_off != MS_ABSENT
        ? (const float *) (ad + a.out_ch_emb_off) + (ulong) a.channel * E
        : nullptr;
    float x[9];
    for (int k = 0; k < 9; k++) x[k] = row[tid + k * 256];

    const bool has_head = a.head_rank > 0 && a.head_rank <= MS_HEAD_RANK_MAX
        && a.head_w1_off != MS_ABSENT && a.head_b1_off != MS_ABSENT && a.head_w2_off != MS_ABSENT;
    if (has_head) {
        const uint slot = a.output_slot, R = a.head_rank;
        const float *w1 = (const float *) (ad + a.head_w1_off);
        const float *b1 = (const float *) (ad + a.head_b1_off);
        for (uint r = 0; r < R; r++) {
            const float *w1_row = w1 + ((ulong) slot * R + r) * E;
            float acc = 0.0f;
            for (int k = 0; k < 9; k++) acc += x[k] * w1_row[tid + k * 256];
            const float u = tg_sum(acc, sh, sg, lane, MS_WAVES) + b1[(ulong) slot * R + r];
            if (tid == 0) z_sh[r] = u * sigm(u);
        }
        __syncthreads();
    }
    const float *w2 = nullptr;
    if (has_head) w2 = (const float *) (ad + a.head_w2_off)
        + (ulong) (a.output_slot) * E * a.head_rank;

    for (int k = 0; k < 9; k++) {
        const int i = tid + k * 256;
        float val = x[k];
        if (oce != nullptr) val += oce[i];
        if (has_head) {
            const float *w2_row = w2 + (ulong) i * a.head_rank;
            float delta = 0.0f;
            for (uint r = 0; r < a.head_rank; r++) delta += w2_row[r] * z_sh[r];
            val += delta;
        }
        row[i] = val;
        if (round != nullptr) round[i] = ms_f16_round(val);
    }
}

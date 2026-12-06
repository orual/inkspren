// Inkling 2 Mini (inkling2_loop) decode attention for ROCm/HIP: k_attn and k_attn_combine from
// kernels.metal, with separate FP16 and KV8 modules.
//
// A layer's key range is reduced to split-K partials by one k_attn dispatch; the partial softmax
// combine and the output gate are always a second dispatch, so no workgroup waits on another one. The
// Metal kernel's fused "last split combines and gates" branch (pad == 0, the atomic last_tg counter) is
// not ported: the baseline sets pad = 1 and dispatches k_attn_combine.
//
// ABI (decode_common.h): buffers W, PB, A, KV, CS, toks and an ArgPack. W and toks are unused. ArgPack
// index 0 carries the dispatch's argument struct, as engine.rs passes one struct per dispatch.
//
// The grouped dynamic verify kernels (k_verify_*) replace the chunk kernels of an FP16 verification
// chunk: they take one WholeDecodeMeta row per token from the ArgPack trailer and select the live
// rows and splits inside the kernel, so one launch config serves a chunk of any width. Their
// argument structs are thin, row-independent halves; see "grouped dynamic verify dispatch" below.
//
// k_attn: grid (nsplit, NKV), 128 threads (4 waves of 32). Workgroup (sp, g) owns key split sp of kv
// head g and serves q heads 3g..3g+2: K/V short conv with its state update, K clip, V RMSNorm, Q clip,
// R clip, log-scale tau, relative-position bias, per-head sink and a partial online softmax, written
// to A[part_off ..]. The split whose range ends at pos also computes and stores this token's K/V.
// k_attn_combine: grid (NH), 128 threads. Merges a head's split partials plus the zero-logit sink and
// applies the sigmoid output gate.
//
// HIP notes:
//  * Shared arrays read as float4 are 16-byte aligned and every such index is a multiple of 4 floats.
//    K/V rows are half at HD strides, so the 8-byte vector loads stay aligned; PB tables are 256-byte
//    aligned, which keeps the relative-bias float4 loads 16-byte aligned.
//  * In scalar k_attn, this token's K/V is read back only through shared memory (kc / vc), and only by the workgroup
//    whose key range ends at pos, the one that computed and stored it: a non-owner's range stops short
//    of pos, so it never touches that row. A plain global store is not ordered against another
//    workgroup's load on HIP, and nothing here asks it to be.
//  * The owner's store lands in slot KVIDX(pos) while the other splits read slots for the keys in
//    [pos + 1 - nkeys, pos). Those are all distinct from KVIDX(pos) exactly when cap >= nkeys, which
//    the host guarantees by growing the cache to at least the key count (swa cap >= min(pos + 1, EXT),
//    full cap >= pos + 1). A smaller ring would let the current token's store overwrite values another
//    split is still reading, with no in-kernel way to observe the ordering.
#include "decode_common.h"
#include "whole_decode.h"
#include "verifier_prefix.h"
#ifdef INK_KV8
#include "kv8_device.h"
#endif

static constexpr uint PREFILL_WIDTH = 128;

// ---- grouped dynamic verify dispatch
// One verify dispatch serves a whole FP16 verification chunk: up to W4 tokens today (widen the
// grid to serve W8), each with its own position, log-scale and key split. The host writes those
// per-row values into a table of WholeDecodeMeta (whole_decode.h) and points the ArgPack trailer at
// it, so the kernel decides which rows and splits are live instead of the host packing them into
// the argument struct. The row-independent half of the arguments still comes from the struct at
// [0, sizeof(Args)) of the same pack, which stays at or below VERIFY_META_WORD; ordinary kernels
// never read the trailer.
//
// Trailer words:
//   [VERIFY_META_WORD, VERIFY_RING_WORD)   lo then hi word of the row table's device pointer
//   [VERIFY_RING_WORD, VERIFY_RING_WORD+4) static ring flag of the dispatch: 0 full, 1 sliding
//   [1008, 1020)                           VerifierPrefix, read as verifier_prefix.h does
//
// A row's split for this dispatch's plane is rows[i].split[ring]: keys (nkeys), key_span (kps) and
// count (nsplit). Live rows are the chronological prefix [0, live), the rows whose split count is
// nonzero; row 0 is the oldest token of the chunk and row i sits at rows[i].pos. Prepare and commit
// walk the chunk from row 0's position, and rows past the last live one are never touched.
constexpr uint VERIFY_META_WORD = 984;
constexpr uint VERIFY_RING_WORD = 992;
static_assert(VERIFY_RING_WORD == VERIFY_META_WORD + 8);

// The row table and attention plane of one verify dispatch.
struct VerifyRows {
    const WholeDecodeMeta *rows;
    uint ring;

    __device__ __forceinline__ static VerifyRows read(const ArgPack &pack) {
        uint words[3];
        ink_memcpy(words, pack.bytes + VERIFY_META_WORD, sizeof(words));
        return {&whole_meta(words[0], words[1]), words[2]};
    }
    __device__ __forceinline__ const WholeDecodeMeta::Split &split(uint row) const {
        return rows[row].split[ring];
    }
};

// Live rows of the table, bounded by the dispatch's width (its grid's x extent).
__device__ __forceinline__ uint verify_live(const VerifyRows &meta) {
    uint live = 0;
    while (live < gridDim.x && meta.split(live).count != 0) ++live;
    return live;
}

// mirrors abi.rs CombineArgs
struct alignas(4) CombineArgs { uint part_off, nsplit, gate_off, out_off; };
static_assert(sizeof(CombineArgs) == 16);

#ifndef INK_BATCH_COMBINE_ONLY
// mirrors engine.rs AttnArgs: 34 32-bit fields
struct alignas(4) AttnArgs {
    uint pos, nkeys, first_pos, ring, cap, k_base, v_base, cs_off;
    uint q_off, k_off, v_off, r_off, sink_off; int kdyn_off, vdyn_off; uint part_off;
    uint kconv_w, vconv_w, qclip_w, relclip_w, relbias_w; float tau; uint kps, nsplit;
    uint ctr, gate_off, out_off, pad;      // ctr and pad belong to the dropped fused combine
    uint sp0, noown, gstr, istr, idx0; float lastbias;
};
static_assert(sizeof(AttnArgs) == 136);

// row (g, idx) of the bound K/V cache, and the slot a position lives in
#define KVROW(g, idx) ((g) * a.gstr + (idx) * a.istr)
#define KVIDX(p) (a.ring ? ((p) % a.cap) : ((p) - a.idx0))

// HIP has no half4; two half2s give the same 8-byte load
struct alignas(8) hv4 { half2 lo, hi; };
static_assert(sizeof(hv4) == 8);
__device__ __forceinline__ float4 to_f4(hv4 h) {
    const float2 lo = __half22float2(h.lo), hi = __half22float2(h.hi);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ float4 scale4(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}
__device__ __forceinline__ float4 fma4(float4 a, float s, float4 b) {
    return make_float4(a.x + s * b.x, a.y + s * b.y, a.z + s * b.z, a.w + s * b.w);
}

// Load and advance the original raw-projection convolution taps. A grouped
// workgroup keeps these taps in registers for its head until the final row.
struct ConvTaps {
    float h0, h1, h2;

    __device__ __forceinline__ static ConvTaps load(const float *p) {
        return {p[0], p[1], p[2]};
    }
    __device__ __forceinline__ void store(float *p) const {
        p[0] = h0; p[1] = h1; p[2] = h2;
    }
    __device__ __forceinline__ float advance(float x, const float *w, const float *dyn) {
        float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        if (dyn) acc += dyn[0] * x + dyn[1] * h2 + dyn[2] * h1 + dyn[3] * h0;
        h0 = h1; h1 = h2; h2 = x;
        return acc;
    }
};

__device__ __forceinline__ float conv_kv(
    const float *A, const uchar *PB, uint off, uint weight, int dyn,
    uint g, uint c, float scale, ConvTaps &taps
) {
    const float x = A[off + c];
    const float acc = taps.advance(x, reinterpret_cast<const float *>(PB + weight) + c * 4,
                                  dyn >= 0 ? A + dyn + g * 4 : nullptr);
    return (x + acc) * scale;
}

__device__ __forceinline__ float sum_waves(const float red[4][8], uint i) {
    return red[0][i] + red[1][i] + red[2][i] + red[3][i];
}

__device__ __forceinline__ void reduce_kv(float kx, float vx, float red[4][8], uint sg, uint lane) {
    const float k2 = simd_sum(kx * kx), v2 = simd_sum(vx * vx);
    if (lane == 0) { red[sg][3] = k2; red[sg][4] = v2; }
}

__device__ __forceinline__ float2 normalize_kv(float kx, float vx, const float red[4][8]) {
    const float kf = clamp(QK_CLIP / (sqrtf(sum_waves(red, 3)) + 1e-6f), 0.0f, 1.0f);
    const float vf = rsqrtf(sum_waves(red, 4) / (float) HD + 1e-6f);
    return make_float2(kx * kf, vx * vf);
}

__device__ __forceinline__ void store_kv(
    const AttnArgs &a, half *KV, uint g, uint tid, float kx, float vx,
    const float red[4][8], float *kc, float *vc
) {
    const auto [k, v] = normalize_kv(kx, vx, red);
    const uint idx = KVIDX(a.pos);
#ifdef INK_KV8
    const auto stored = ink_kv8::store(KV + a.k_base + KVROW(g, idx), KV + a.v_base + KVROW(g, idx), tid, k, v);
    kc[tid] = stored.x; vc[tid] = stored.y;
#else
    kc[tid] = k; vc[tid] = v;
    KV[a.k_base + KVROW(g, idx) + tid] = __float2half_rn(k);
    KV[a.v_base + KVROW(g, idx) + tid] = __float2half_rn(v);
#endif
}

#if defined(INK_FULL_ATTN_ONLY) || defined(INK_SWA_ATTN_ONLY)
static constexpr uint PARTITION_SPLIT_MASK = 0xf;
#endif
// Mirrors abi.rs FullAttentionArgs. Full slots use first_pos=0 and nkeys=pos+1.
struct FullAttentionArgs {
    AttnArgs attn;
    uint arena_base, arena_stride, tokens;
    float tau[PREFILL_WIDTH];
    uint16_t partition[PREFILL_WIDTH];

    __device__ __forceinline__ float *arena(float *A, uint row) const {
        return A + (arena_base - row * arena_stride);
    }
};
static_assert(sizeof(FullAttentionArgs) == 916);
static_assert(__builtin_offsetof(FullAttentionArgs, tau) == 148);
static_assert(__builtin_offsetof(FullAttentionArgs, partition) == 660);

#if defined(INK_SWA_ATTN_ONLY) || defined(INK_SWA_TENSOR)
// Mirrors abi.rs SlidingAttentionArgs. Staging borrows dead expert activation.
struct SlidingAttentionArgs {
    FullAttentionArgs chunk;
    uint kv_stage_off;
};
static_assert(sizeof(SlidingAttentionArgs) == 920);
static_assert(__builtin_offsetof(SlidingAttentionArgs, kv_stage_off) == 916);
#endif

// Mirrors abi.rs VerifyAttnArgs: the row-independent half of a grouped verify dispatch. Position,
// log-scale, key range and split of a row come from the row table, not from these arguments.
struct VerifyAttnArgs {
    AttnArgs attn;
    uint arena_base, arena_stride;
};
static_assert(sizeof(VerifyAttnArgs) == 144);
static_assert(sizeof(VerifyAttnArgs) <= VERIFY_META_WORD);

#if defined(INK_SWA_ATTN_ONLY)
// Mirrors abi.rs VerifySlidingArgs. Staging borrows dead expert activation, as in the chunk path.
struct VerifySlidingArgs {
    VerifyAttnArgs chunk;
    uint kv_stage_off;
};
static_assert(sizeof(VerifySlidingArgs) == 148);
static_assert(__builtin_offsetof(VerifySlidingArgs, kv_stage_off) == 144);
#endif

struct SlidingHistory {
    const float *stage;
    uint start, stride;

    __device__ __forceinline__ const half *row(uint pos) const {
        return reinterpret_cast<const half *>(stage - (pos - start) * stride);
    }
};

#if defined(INK_FULL_ATTN_ONLY) || defined(INK_SWA_ATTN_ONLY)
// One block per KV head walks a chunk's rows oldest-first with the raw taps in registers, so a
// chunk's rows cannot be spread over blocks that run concurrently. The consumed projection pair
// becomes that query's FP32 current row. SWA stages FP16 separately until every query has finished
// reading the old ring.
template<bool Sliding, bool Prefix = false>
__device__ __forceinline__ void kv_prepare(
    AttnArgs a, uint g, uint arena_base, uint arena_stride, uint tokens, uint stage_off,
    const uchar *PB, float *A, half *KV, float *CS, VerifierPrefix prefix = {}
) {
    const uint tid = threadIdx.x, c = g * HD + tid;
    const uint sg = tid >> 5, lane = tid & 31;
    float *kh = CS + a.cs_off + c * 3, *vh = kh + NKV * HD * 3;
    ConvTaps kt = ConvTaps::load(kh), vt = ConvTaps::load(vh);
    __shared__ float red[4][8];
    for (uint row = 0; row < tokens; ++row, ++a.pos) {
        float *arena = A + (arena_base - row * arena_stride);
        constexpr float scale = Sliding ? 0.4472135954999579f : 1.0f / 3.0f;
        const float kx = conv_kv(arena, PB, a.k_off, a.kconv_w, a.kdyn_off, g, c, scale, kt);
        const float vx = conv_kv(arena, PB, a.v_off, a.vconv_w, a.vdyn_off, g, c, scale, vt);
        if constexpr (Prefix) {
            if (prefix && row + 3u < tokens) {
                prefix.record(a.cs_off / 3 + c, row, kt.h2);
                prefix.record(a.cs_off / 3 + NKV * HD + c, row, vt.h2);
            }
            if (row + 1 == prefix.keep) { kt.store(kh); vt.store(vh); }
        }
        reduce_kv(kx, vx, red, sg, lane);
        __syncthreads();
        if constexpr (Sliding) {
            const auto [k, v] = normalize_kv(kx, vx, red);
            half *stage = reinterpret_cast<half *>(arena + stage_off);
#ifdef INK_KV8
            const auto stored = ink_kv8::store(stage + g * a.istr,
                stage + (NKV + g) * a.istr, tid, k, v);
            arena[a.k_off + c] = stored.x;
            arena[a.v_off + c] = stored.y;
#else
            arena[a.k_off + c] = k;
            arena[a.v_off + c] = v;
            stage[c] = __float2half_rn(k);
            stage[NKV * HD + c] = __float2half_rn(v);
#endif
        } else {
            if constexpr (Prefix) {
                if (prefix.keep && row >= prefix.keep) {
                    const auto [k, v] = normalize_kv(kx, vx, red);
                    arena[a.k_off + c] = k;
                    arena[a.v_off + c] = v;
                } else {
                    store_kv(a, KV, g, tid, kx, vx, red, arena + a.k_off + g * HD, arena + a.v_off + g * HD);
                }
            } else {
                store_kv(a, KV, g, tid, kx, vx, red, arena + a.k_off + g * HD, arena + a.v_off + g * HD);
            }
        }
        // No wave may overwrite this row's reduction while another wave reads it.
        __syncthreads();
    }
    if (!Prefix || !prefix.keep) { kt.store(kh); vt.store(vh); }
}

// Parallel 4-tap FIR short-conv + K-clip / V-RMSNorm + KV/stage write for prefill.
// Grid: (tokens, NKV, 1), block: 128. Reads raw A[k_off/v_off] read-only (no data race);
// followed by kv_cs_update (grid (NKV, 1, 1)) to publish the final 3 taps into CS.
template<bool Sliding>
__device__ __forceinline__ void kv_prepare_par(
    AttnArgs a, uint row, uint g, uint arena_base, uint arena_stride, uint stage_off,
    const uchar *PB, float *A, half *KV, const float *CS
) {
    const uint tid = threadIdx.x, c = g * HD + tid;
    const uint sg = tid >> 5, lane = tid & 31;
    const float *kh = CS + a.cs_off + c * 3;
    const float *vh = kh + NKV * HD * 3;
    auto raw_at = [&](uint r, uint off) -> float {
        return A[(arena_base - r * arena_stride) + off + c];
    };
    ConvTaps kt{
        row >= 3u ? raw_at(row - 3u, a.k_off) : kh[row],
        row >= 2u ? raw_at(row - 2u, a.k_off) : kh[row + 1u],
        row >= 1u ? raw_at(row - 1u, a.k_off) : kh[row + 2u],
    };
    ConvTaps vt{
        row >= 3u ? raw_at(row - 3u, a.v_off) : vh[row],
        row >= 2u ? raw_at(row - 2u, a.v_off) : vh[row + 1u],
        row >= 1u ? raw_at(row - 1u, a.v_off) : vh[row + 2u],
    };
    float *arena = A + (arena_base - row * arena_stride);
    constexpr float scale = Sliding ? 0.4472135954999579f : 1.0f / 3.0f;
    const float kx = conv_kv(arena, PB, a.k_off, a.kconv_w, a.kdyn_off, g, c, scale, kt);
    const float vx = conv_kv(arena, PB, a.v_off, a.vconv_w, a.vdyn_off, g, c, scale, vt);
    __shared__ float red[4][8];
    reduce_kv(kx, vx, red, sg, lane);
    __syncthreads();
    const auto [k, v] = normalize_kv(kx, vx, red);
    if constexpr (Sliding) {
        half *stage = reinterpret_cast<half *>(arena + stage_off);
#ifdef INK_KV8
        (void)ink_kv8::store(stage + g * a.istr, stage + (NKV + g) * a.istr, tid, k, v);
#else
        stage[c] = __float2half_rn(k);
        stage[NKV * HD + c] = __float2half_rn(v);
#endif
    } else {
        a.pos += row;
        const uint idx = KVIDX(a.pos);
#ifdef INK_KV8
        (void)ink_kv8::store(KV + a.k_base + KVROW(g, idx), KV + a.v_base + KVROW(g, idx), tid, k, v);
#else
        KV[a.k_base + KVROW(g, idx) + tid] = __float2half_rn(k);
        KV[a.v_base + KVROW(g, idx) + tid] = __float2half_rn(v);
#endif
    }
}

__device__ __forceinline__ void kv_cs_update(
    const AttnArgs &a, uint g, uint arena_base, uint arena_stride, uint tokens,
    const float *A, float *CS
) {
    const uint tid = threadIdx.x, c = g * HD + tid;
    float *kh = CS + a.cs_off + c * 3;
    float *vh = kh + NKV * HD * 3;
    const float ko[3] = {kh[0], kh[1], kh[2]};
    const float vo[3] = {vh[0], vh[1], vh[2]};
    auto raw_at = [&](uint r, uint off) -> float {
        return A[(arena_base - r * arena_stride) + off + c];
    };
#pragma unroll
    for (uint t = 0; t < 3u; ++t) {
        const uint src = tokens + t;
        kh[t] = src < 3u ? ko[src] : raw_at(src - 3u, a.k_off);
        vh[t] = src < 3u ? vo[src] : raw_at(src - 3u, a.v_off);
    }
}

#if defined(INK_FULL_ATTN_ONLY) && !defined(INK_TENSOR_ATTN_ONLY)
INK_KERNEL(k_full_kv_prepare) {
    const auto chunk = arg<FullAttentionArgs>(packed_args);
    kv_prepare<false>(chunk.attn, blockIdx.x, chunk.arena_base, chunk.arena_stride, chunk.tokens, 0,
                      PB, A, KV, CS);
}
INK_KERNEL(k_full_kv_prepare_par) {
    const auto chunk = arg<FullAttentionArgs>(packed_args);
    kv_prepare_par<false>(chunk.attn, blockIdx.x, blockIdx.y, chunk.arena_base, chunk.arena_stride, 0,
                          PB, A, KV, CS);
}
INK_KERNEL(k_full_kv_cs_update) {
    const auto chunk = arg<FullAttentionArgs>(packed_args);
    kv_cs_update(chunk.attn, blockIdx.x, chunk.arena_base, chunk.arena_stride, chunk.tokens, A, CS);
}
INK_KERNEL(k_full_kv_prepare_prefix) {
    const auto chunk = arg<FullAttentionArgs>(packed_args);
    kv_prepare<false, true>(chunk.attn, blockIdx.x, chunk.arena_base, chunk.arena_stride,
                            chunk.tokens, 0, PB, A, KV, CS, VerifierPrefix::read(packed_args));
}
// Grouped dynamic prepare: grid (width, splits, NKV), and only row 0 with split 0 walks the chunk.
// The taps advance one row at a time, so this block takes row 0's position from the row table and
// walks the live rows itself, leaving the taps in CS where the next dispatch picks them up. The
// eager prefix capture matches the chunk path: row 0's raw projections are recorded, rows at and
// past prefix.keep stay unnormalized in the arena instead of entering the cache, and the taps are
// journalled at prefix.keep.
INK_KERNEL(k_verify_full_kv_prepare) {
    const auto args = arg<VerifyAttnArgs>(packed_args);
    if (blockIdx.x != 0 || blockIdx.y != 0) return;
    const VerifyRows meta = VerifyRows::read(packed_args);
    AttnArgs a = args.attn;
    a.pos = meta.rows[0].pos;
    a.ring = meta.ring;
    kv_prepare<false, true>(a, blockIdx.z, args.arena_base, args.arena_stride, verify_live(meta), 0,
                            PB, A, KV, CS, VerifierPrefix::read(packed_args));
}
#elif defined(INK_SWA_ATTN_ONLY)
INK_KERNEL(k_swa_kv_prepare) {
    const auto a = arg<SlidingAttentionArgs>(packed_args);
    kv_prepare<true>(a.chunk.attn, blockIdx.x, a.chunk.arena_base, a.chunk.arena_stride,
                     a.chunk.tokens, a.kv_stage_off, PB, A, KV, CS);
}
INK_KERNEL(k_swa_kv_prepare_par) {
    const auto a = arg<SlidingAttentionArgs>(packed_args);
    kv_prepare_par<true>(a.chunk.attn, blockIdx.x, blockIdx.y, a.chunk.arena_base, a.chunk.arena_stride,
                         a.kv_stage_off, PB, A, KV, CS);
}
INK_KERNEL(k_swa_kv_cs_update) {
    const auto a = arg<SlidingAttentionArgs>(packed_args);
    kv_cs_update(a.chunk.attn, blockIdx.x, a.chunk.arena_base, a.chunk.arena_stride,
                 a.chunk.tokens, A, CS);
}
INK_KERNEL(k_swa_kv_prepare_prefix) {
    const auto a = arg<SlidingAttentionArgs>(packed_args);
    kv_prepare<true, true>(a.chunk.attn, blockIdx.x, a.chunk.arena_base, a.chunk.arena_stride,
                           a.chunk.tokens, a.kv_stage_off, PB, A, KV, CS,
                           VerifierPrefix::read(packed_args));
}
// Grouped dynamic sliding prepare: on KV8, all `live` rows run in parallel (no race on raw A[k/v])
// and k_verify_swa_kv_commit updates CS after queries finish; on FP16, keep the sequential walk
// because attn_partial reads FP32 A[k/v] for self-attention.
INK_KERNEL(k_verify_swa_kv_prepare) {
    const auto args = arg<VerifySlidingArgs>(packed_args);
    if (blockIdx.y != 0) return;
    const VerifyRows meta = VerifyRows::read(packed_args);
    const uint live = verify_live(meta);
    AttnArgs a = args.chunk.attn;
    a.pos = meta.rows[0].pos;
    a.ring = meta.ring;
    const VerifierPrefix prefix = VerifierPrefix::read(packed_args);
#ifdef INK_KV8
    const uint row = blockIdx.x;
    if (row >= live) return;
    kv_prepare_par<true>(a, row, blockIdx.z, args.chunk.arena_base, args.chunk.arena_stride,
                         args.kv_stage_off, PB, A, KV, CS);
    if (prefix && row + 3u < live) {
        const uint c = blockIdx.z * HD + threadIdx.x;
        const float *arena = A + (args.chunk.arena_base - row * args.chunk.arena_stride);
        prefix.record(a.cs_off / 3u + c, row, arena[a.k_off + c]);
        prefix.record(a.cs_off / 3u + NKV * HD + c, row, arena[a.v_off + c]);
    }
#else
    if (blockIdx.x != 0) return;
    kv_prepare<true, true>(a, blockIdx.z, args.chunk.arena_base, args.chunk.arena_stride,
                           live, args.kv_stage_off, PB, A, KV, CS, prefix);
#endif
}
#endif
#endif

struct AttentionLds {
    float4 qs4[3][HD / 4];
    alignas(16) float rs[3][NREL];
    alignas(16) float kc[HD], vc[HD];
    float red[4][8];
    float ms[4][3], ls[4][3];
    float4 os[4][3][32];
};

struct MasterHistory {
    const half *words;
    uint seam, k_base, v_base, cap, ring;
};

template<bool Sliding, bool Shared>
__device__ __forceinline__ const half *history_row(
    const AttnArgs &a, const half *KV, uint g, uint pos, bool value,
    SlidingHistory history, MasterHistory master
) {
    if constexpr (Shared) {
        if (pos < master.seam) {
            const uint row = master.ring ? pos % master.cap : pos;
            return master.words + (value ? master.v_base : master.k_base) + (g * master.cap + row) * a.istr;
        }
    }
    if constexpr (Sliding) {
        if (pos >= history.start) {
            return history.row(pos) + ((value ? NKV : 0) + g) * a.istr;
        }
    }
    return KV + (value ? a.v_base : a.k_base) + KVROW(g, KVIDX(pos));
}

__device__ __forceinline__ float4 load_history4(const half *base, uint d) {
#ifdef INK_KV8
    return ink_kv8::load4(base, d);
#else
    return to_f4(*reinterpret_cast<const hv4 *>(base + d));
#endif
}

struct MsAttnArgs {
    AttnArgs attn;
    uint key_write, tick, ticks_off;
};
static_assert(sizeof(MsAttnArgs) == 148);

template<bool Prepared, bool Sliding = false, bool Shared = false, bool Multistream = false>
__device__ __forceinline__ void attn_partial(
    const AttnArgs &a, uint sp, uint g, const uchar *PB, float *A, half *KV, float *CS,
    AttentionLds &lds, SlidingHistory history = {}, MasterHistory master = {},
    const MsAttnArgs *ms = nullptr, const int *ticks = nullptr
) {
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    auto &[qs4, rs, kc, vc, red, ms_, ls_, os_] = lds;

    const uint j0 = sp * a.kps, j1 = min(a.nkeys, j0 + a.kps);
    const bool owns = (j1 == a.nkeys) && a.noown == 0;
    const float *qclip = (const float *) (PB + a.qclip_w);

    // ---- phase 1: raw values + partial norms
    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3 + h;
        float x = A[a.q_off + H * HD + tid];
        if constexpr (Multistream) x = __half2float(__float2half_rn(x));
        q[h] = x * qclip[H * HD + tid];
    }
    float kx = 0.0f, vx = 0.0f;
    if constexpr (!Prepared) {
        if (owns) {
            const uint c = g * HD + tid;
            float *kh = CS + a.cs_off + c * 3, *vh = kh + NKV * HD * 3;
            ConvTaps kt = ConvTaps::load(kh), vt = ConvTaps::load(vh);
            const float scale = a.kdyn_off >= 0 ? 1.0f / 3.0f : 0.4472135954999579f;
            kx = conv_kv(A, PB, a.k_off, a.kconv_w, a.kdyn_off, g, c, scale, kt);
            vx = conv_kv(A, PB, a.v_off, a.vconv_w, a.vdyn_off, g, c, scale, vt);
            kt.store(kh); vt.store(vh);
        }
    }
    float r = 0.0f;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    // a head's 16 relative-bias lanes fill one half-wave, so a 16-lane xor tree norms each head on its own
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; }
        if constexpr (!Prepared) reduce_kv(kx, vx, red, sg, lane);
    }
    __syncthreads();
    // logit = (q.k)/sqrt(HD) + r.B[d] - sink  (bias + sink are unscaled, as llama.cpp folds them into the mask)
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrtf(sum_waves(red, h)) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        reinterpret_cast<float *>(qs4[h])[tid] = q[h] * f;
    }
    if (tid < 48) rs[tid / 16][tid % 16] = r * clamp(REL_CLIP / (sqrtf(rn) + 1e-6f), 0.0f, 1.0f) * a.tau;
    if (owns) {
        if constexpr (Prepared) {
#ifdef INK_KV8
            if constexpr (Sliding) {
                const half *stage = history.row(a.pos);
                const auto *kp = ink_kv8::row(stage + g * a.istr);
                const auto *vp = ink_kv8::row(stage + (NKV + g) * a.istr);
                kc[tid] = kp[tid] * ink_kv8::scale(ink_kv8::stored_code(kp));
                vc[tid] = vp[tid] * ink_kv8::scale(ink_kv8::stored_code(vp));
            } else {
                kc[tid] = A[a.k_off + g * HD + tid];
                vc[tid] = A[a.v_off + g * HD + tid];
            }
#else
            kc[tid] = A[a.k_off + g * HD + tid];
            vc[tid] = A[a.v_off + g * HD + tid];
#endif
        } else if constexpr (Multistream) {
            for (int h = 0; h < 3; h++) {
                float &gate = A[a.gate_off + (g * 3 + h) * HD + tid];
                gate = __half2float(__float2half_rn(gate));
            }
            const auto [k, v] = normalize_kv(kx, vx, red);
            kc[tid] = k;
            vc[tid] = v;
            if (ms->key_write != UINT32_MAX) {
                const uint at = KVROW(g, KVIDX(ms->key_write)) + tid;
                KV[a.k_base + at] = __float2half_rn(k);
                KV[a.v_base + at] = __float2half_rn(v);
            }
        } else {
            store_kv(a, KV, g, tid, kx, vx, red, kc, vc);
        }
    }
    float sink[3];
    for (int h = 0; h < 3; h++) sink[h] = A[a.sink_off + g * 3 + h];
    __syncthreads();
    const float *relb = (const float *) (PB + a.relbias_w);

    // ---- barrier-free per-wave online softmax over 8-key blocks (4 lanes per key for the scores)
    const uint kk = lane / 4, pp = lane % 4;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3];
    for (int h = 0; h < 3; h++) o[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 rl[3];
    for (int h = 0; h < 3; h++) rl[h] = *reinterpret_cast<const float4 *>(&rs[h][pp * 4]);
    for (uint jb = j0 + sg * 8; jb < j1; jb += 32) {
        const uint j = jb + kk;
        const bool valid = j < j1;
        const uint p = a.first_pos + min(j, j1 - 1);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        if (p == a.pos) {
            for (int c = 0; c < 8; c++) {
                const float4 kf = *reinterpret_cast<const float4 *>(&kc[pp * 32 + c * 4]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        } else {
            const half *kr = history_row<Sliding, Shared>(a, KV, g, p, false, history, master);
            for (int c = 0; c < 8; c++) {
                const float4 kf = load_history4(kr, pp * 32 + c * 4);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        }
        const uint d = Multistream
            ? (p == a.pos ? 0u : ms->tick - uint(ticks[ms->ticks_off + p]))
            : a.pos - p;
        if (d < EXT) {
            const float4 bb = *reinterpret_cast<const float4 *>(relb + d * NREL + pp * 4);
            for (int h = 0; h < 3; h++) acc[h] += dot(rl[h], bb);
        }
        if (a.lastbias != 0.0f && j == a.nkeys - 1) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
        float pr[3], sc_[3];
        for (int h = 0; h < 3; h++) {
            float t = acc[h];
            t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
            t = valid ? t - sink[h] : -INFINITY;
            const float mx = max(m[h], simd_max(t));
            sc_[h] = expf(m[h] - mx);
            pr[h] = expf(t - mx);
            l[h] = l[h] * sc_[h] + simd_sum(pr[h]) * 0.25f;
            m[h] = mx;
            o[h] = scale4(o[h], sc_[h]);
        }
        // V: lane owns dims [4*lane, 4*lane+4); 8 keys of this block
        for (uint ks = 0; ks < 8; ks++) {
            const uint jq = jb + ks;
            if (jq >= j1) break;                    // true in every lane
            const uint pq = a.first_pos + jq;
            const float4 v = (pq == a.pos)
                ? *reinterpret_cast<const float4 *>(&vc[lane * 4])
                : load_history4(history_row<Sliding, Shared>(a, KV, g, pq, true, history, master), lane * 4);
            for (int h = 0; h < 3; h++) o[h] = fma4(o[h], simd_shuffle(pr[h], (int) (ks * 4)), v);
        }
    }
    // ---- merge the 4 waves' partial softmax states
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    __syncthreads();
    for (int h = 0; h < 3; h++) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        for (int s2 = 0; s2 < 4; s2++) {
            const float w = ms_[s2][h] == -INFINITY ? 0.0f : expf(ms_[s2][h] - M);
            L += w * ls_[s2][h];
            O += w * reinterpret_cast<const float *>(os_[s2][h])[tid];
        }
        float *P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

#if defined(INK_TENSOR_ATTN_ONLY)
#elif defined(INK_FULL_ATTN_ONLY)
// Put independent queries of the same KV head/split next to one another in the
// grid. This does not share loads in LDS; overlapping historical rows may hit L2.
INK_KERNEL(k_full_attn_chunk) {
    const auto &chunk = arg_view<FullAttentionArgs>(packed_args);
    const uint row = blockIdx.x, sp = blockIdx.y;
    const uint partition = chunk.partition[row];
    const uint nsplit = partition & PARTITION_SPLIT_MASK;
    if (sp >= nsplit) return;
    AttnArgs a = chunk.attn;
    a.pos += row;
    a.nkeys = a.pos + 1;
    a.tau = chunk.tau[row];
    a.kps = partition & ~PARTITION_SPLIT_MASK;
    a.nsplit = nsplit;
    __shared__ AttentionLds lds;
    attn_partial<true>(a, sp, blockIdx.z, PB, chunk.arena(A, row), KV, CS, lds);
}
// Grouped dynamic chunk attention: grid (width, splits, NKV), the shape the whole verify group is
// dispatched with. Each block takes its position, log-scale, key range and split from its own row
// of the table; a row past the live width has no split count and returns before touching A, as does
// a split the row does not use.
INK_KERNEL(k_verify_full_attn) {
    const auto args = arg<VerifyAttnArgs>(packed_args);
    const VerifyRows meta = VerifyRows::read(packed_args);
    const uint row = blockIdx.x, sp = blockIdx.y;
    const WholeDecodeMeta::Split &split = meta.split(row);
    if (sp >= split.count) return;
    AttnArgs a = args.attn;
    a.pos = meta.rows[row].pos;
    a.tau = meta.rows[row].full_tau;
    a.nkeys = split.keys;
    a.first_pos = a.pos + 1 - split.keys;
    a.kps = split.key_span;
    a.nsplit = split.count;
    a.ring = meta.ring;
    __shared__ AttentionLds lds;
    attn_partial<true>(a, sp, blockIdx.z, PB, A + (args.arena_base - row * args.arena_stride),
                       KV, CS, lds);
}
#elif defined(INK_SWA_ATTN_ONLY)
INK_KERNEL(k_swa_attn_chunk) {
    const auto &args = arg_view<SlidingAttentionArgs>(packed_args);
    const auto &chunk = args.chunk;
    const uint row = blockIdx.x, sp = blockIdx.y;
    const uint partition = chunk.partition[row];
    const uint nsplit = partition & PARTITION_SPLIT_MASK;
    if (sp >= nsplit) return;
    AttnArgs a = chunk.attn;
    a.pos += row;
    a.nkeys = min(a.pos + 1, (uint) EXT);
    a.first_pos = a.pos + 1 - a.nkeys;
    a.tau = chunk.tau[row];
    a.kps = partition & ~PARTITION_SPLIT_MASK;
    a.nsplit = nsplit;
    const SlidingHistory history{chunk.arena(A, 0) + args.kv_stage_off, chunk.attn.pos, chunk.arena_stride};
    __shared__ AttentionLds lds;
    attn_partial<true, true>(a, sp, blockIdx.z, PB, chunk.arena(A, row), KV, CS, lds, history);
}
// Grouped dynamic sliding attention: same grid and row table as the full plane, with the window's
// staged rows in this chunk's arenas, oldest at live row 0, so every row reads the chunk's own
// history.
INK_KERNEL(k_verify_swa_attn) {
    const auto args = arg<VerifySlidingArgs>(packed_args);
    const VerifyRows meta = VerifyRows::read(packed_args);
    const uint row = blockIdx.x, sp = blockIdx.y;
    const WholeDecodeMeta::Split &split = meta.split(row);
    if (sp >= split.count) return;
    const auto &chunk = args.chunk;
    AttnArgs a = chunk.attn;
    a.pos = meta.rows[row].pos;
    a.tau = 1.0f;
    a.nkeys = split.keys;
    a.first_pos = a.pos + 1 - split.keys;
    a.kps = split.key_span;
    a.nsplit = split.count;
    a.ring = meta.ring;
    const SlidingHistory history{A + chunk.arena_base + args.kv_stage_off, meta.rows[0].pos,
                                 chunk.arena_stride};
    __shared__ AttentionLds lds;
    attn_partial<true, true>(a, sp, blockIdx.z,
                             PB, A + (chunk.arena_base - row * chunk.arena_stride), KV, CS, lds,
                             history);
}

// Same-stream after the query grid. Each row in this chunk maps to a distinct
// physical slot; no old reader remains and the next chunk sees all new rows.
INK_KERNEL(k_swa_kv_commit) {
    const auto args = arg<SlidingAttentionArgs>(packed_args);
    const auto &chunk = args.chunk;
    const auto &a = chunk.attn;
    const uint row = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const uint idx = (a.pos + row) % a.cap;
    const half *stage = reinterpret_cast<const half *>(chunk.arena(A, row) + args.kv_stage_off);
    if (tid < a.istr) {
        KV[a.k_base + KVROW(g, idx) + tid] = stage[g * a.istr + tid];
        KV[a.v_base + KVROW(g, idx) + tid] = stage[(NKV + g) * a.istr + tid];
    }
}
// Grouped dynamic commit: grid rows are chunk rows and only split 0 works. A row past the live
// width has no staged values and returns, and the eager prefix capture commits only the accepted
// prefix, which the chunk path did by shrinking this dispatch's token count.
INK_KERNEL(k_verify_swa_kv_commit) {
    const auto args = arg<VerifySlidingArgs>(packed_args);
    if (blockIdx.y != 0) return;
    const VerifyRows meta = VerifyRows::read(packed_args);
    const uint row = blockIdx.x, g = blockIdx.z, tid = threadIdx.x;
    if (meta.split(row).count == 0) return;
    const VerifierPrefix prefix = VerifierPrefix::read(packed_args);
    if (prefix.keep && row >= prefix.keep) return;
    const AttnArgs &a = args.chunk.attn;
    const uint idx = (meta.rows[0].pos + row) % a.cap;
    const half *stage = reinterpret_cast<const half *>(
        A + (args.chunk.arena_base - row * args.chunk.arena_stride) + args.kv_stage_off);
    if (tid < a.istr) {
        KV[a.k_base + KVROW(g, idx) + tid] = stage[g * a.istr + tid];
        KV[a.v_base + KVROW(g, idx) + tid] = stage[(NKV + g) * a.istr + tid];
    }
#ifdef INK_KV8
    if (row == 0u) {
        const uint keep_rows = prefix.keep ? prefix.keep : verify_live(meta);
        kv_cs_update(a, g, args.chunk.arena_base, args.chunk.arena_stride, keep_rows, A, CS);
    }
#endif
}
#else
INK_KERNEL(k_attn) {
    __shared__ AttentionLds lds;
    attn_partial<false>(arg<AttnArgs>(packed_args), blockIdx.x, blockIdx.y, PB, A, KV, CS, lds);
}

#if defined(__HIP_PLATFORM_AMD__)
struct WholeAttentionArgs { AttnArgs attn; uint meta_lo, meta_hi; };
static_assert(sizeof(WholeAttentionArgs) == 144);

INK_KERNEL(k_whole_attn) {
    const auto args = arg<WholeAttentionArgs>(packed_args);
    auto a = args.attn;
    const auto &meta = whole_meta(args.meta_lo, args.meta_hi);
    const auto split = meta.split[a.ring];
    const uint sp = blockIdx.x;
    if (sp >= split.count) return;
    a.pos = meta.pos;
    a.nkeys = split.keys;
    a.first_pos = meta.pos + 1 - split.keys;
    a.tau = a.ring ? 1.0f : meta.full_tau;
    a.kps = split.key_span;
    a.nsplit = split.count;
    __shared__ AttentionLds lds;
    attn_partial<false>(a, sp, blockIdx.y, PB, A, KV, CS, lds);
}
#endif

#if !defined(INK_KV8) && !defined(INK_TENSOR_ATTN_ONLY)
INK_KERNEL(k_ms_attn) {
    const auto args = arg<MsAttnArgs>(packed_args);
    __shared__ AttentionLds lds;
    attn_partial<false, false, false, true>(args.attn, blockIdx.x, blockIdx.y,
        PB, A, KV, CS, lds, {}, {}, &args, toks);
}

struct MsAttnBatchArgs {
    AttnArgs attn;
    uint arena_stride, tick, ticks_off, count;
    uint key_write[8];
    uint cs_delta[8];
    uint arena_idx[8];
};
static_assert(sizeof(MsAttnBatchArgs) == 248);

// Grid (nsplit, NKV, count), block 128: runs all `count` disjoint channels of one multistream
// tick in parallel (5x fewer launches and 5x higher GPU occupancy).
INK_KERNEL(k_ms_attn_batch) {
    const auto args = arg<MsAttnBatchArgs>(packed_args);
    const uint r = blockIdx.z;
    if (r >= args.count) return;
    MsAttnArgs single;
    single.attn = args.attn;
    single.attn.cs_off += args.cs_delta[r];
    single.key_write = args.key_write[r];
    single.tick = args.tick;
    single.ticks_off = args.ticks_off;
    float *arena = A + size_t(args.arena_idx[r]) * args.arena_stride;
    __shared__ AttentionLds lds;
    attn_partial<false, false, false, true>(single.attn, blockIdx.x, blockIdx.y,
        PB, arena, KV, CS, lds, {}, {}, &single, toks);
}

struct MsKvPrepareChunkArgs {
    uint k_base, v_base, cs_off, k_off, v_off;
    int kdyn_off, vdyn_off;
    uint kconv_w, vconv_w, gate_off, gstr, istr, arena_stride, cs_ch_stride, key_base;
    uint counts[8];
    uint8_t rows[8][36];
    uint16_t key_delta[8][36];
};
static_assert(sizeof(MsKvPrepareChunkArgs) == 956);

// Grid (NKV, 8, 1), block 128: walks each channel's chronological rows in registers for K/V
// 4-tap conv1d + K-clip / V-RMSNorm + FP16 gate rounding, writes normalized K/V back to the
// row's arena (for self-attention in k_ms_attn_chunk) and to KV[key_write] for non-idle rows.
INK_KERNEL(k_ms_kv_prepare_chunk) {
    const auto args = arg<MsKvPrepareChunkArgs>(packed_args);
    const uint g = blockIdx.x, ch = blockIdx.y;
    if (ch >= 8u) return;
    const uint n = args.counts[ch];
    if (n == 0u) return;
    const uint tid = threadIdx.x, c = g * HD + tid;
    const uint sg = tid >> 5, lane = tid & 31;
    float *kh = CS + args.cs_off + ch * args.cs_ch_stride + c * 3;
    float *vh = kh + NKV * HD * 3;
    ConvTaps kt = ConvTaps::load(kh), vt = ConvTaps::load(vh);
    const float scale = args.kdyn_off >= 0 ? 1.0f / 3.0f : 0.4472135954999579f;
    __shared__ float red[4][8];
    for (uint s = 0; s < n; ++s) {
        float *arena = A + size_t(args.rows[ch][s]) * args.arena_stride;
        for (int h = 0; h < 3; ++h) {
            float &gate = arena[args.gate_off + (g * 3 + h) * HD + tid];
            gate = __half2float(__float2half_rn(gate));
        }
        const float kx = conv_kv(arena, PB, args.k_off, args.kconv_w, args.kdyn_off, g, c, scale, kt);
        const float vx = conv_kv(arena, PB, args.v_off, args.vconv_w, args.vdyn_off, g, c, scale, vt);
        reduce_kv(kx, vx, red, sg, lane);
        __syncthreads();
        const auto [k, v] = normalize_kv(kx, vx, red);
        arena[args.k_off + c] = k;
        arena[args.v_off + c] = v;
        const uint16_t kd = args.key_delta[ch][s];
        if (kd != 0xFFFFu) {
            const uint idx = args.key_base + uint(kd);
            const uint at = g * args.gstr + idx * args.istr + tid;
            KV[args.k_base + at] = __float2half_rn(k);
            KV[args.v_base + at] = __float2half_rn(v);
        }
        __syncthreads();
    }
    kt.store(kh);
    vt.store(vh);
}

struct MsAttnChunkArgs {
    AttnArgs attn;
    uint arena_stride, ticks_off, total_rows, base_past_keys, base_first_pos, base_tick;
    float tau[36];
    uint16_t d_past_keys[36];
    uint16_t d_first_pos[36];
    uint16_t d_tick[36];
    uint16_t partition[36];
    uint8_t row_tick[240];
};
static_assert(sizeof(MsAttnChunkArgs) == 832);

// Grid (total_rows, max_nsplit, NKV), block 128: runs all rows across all T<=36 ticks in a
// single launch after k_ms_kv_prepare_chunk, preserving exact per-tick causality.
INK_KERNEL(k_ms_attn_chunk) {
    const auto &args = arg_view<MsAttnChunkArgs>(packed_args);
    const uint row = blockIdx.x, sp = blockIdx.y, g = blockIdx.z;
    if (row >= args.total_rows) return;
    const uint t = args.row_tick[row];
    const uint part = args.partition[t];
    const uint nsplit = part & 0xfu;
    if (sp >= nsplit) return;
    MsAttnArgs single;
    single.attn = args.attn;
    const uint past = args.base_past_keys + uint(args.d_past_keys[t]);
    const uint first = args.base_first_pos + uint(args.d_first_pos[t]);
    single.attn.pos = past;
    single.attn.first_pos = first;
    single.attn.nkeys = past - first + 1u;
    single.attn.tau = args.tau[t];
    single.attn.kps = part & ~0xfu;
    single.attn.nsplit = nsplit;
    single.attn.ring = 0u;
    single.key_write = UINT32_MAX;
    single.tick = args.base_tick + uint(args.d_tick[t]);
    single.ticks_off = args.ticks_off;
    float *arena = A + size_t(args.total_rows - 1u - row) * args.arena_stride;
    __shared__ AttentionLds lds;
    attn_partial<true, false, false, true>(single.attn, sp, g,
        PB, arena, KV, CS, lds, {}, {}, &single, toks);
}
#endif

struct SharedAttentionArgs {
    AttnArgs private_tail;
    uint seam, master_k_base, master_v_base, master_cap;
};
static_assert(sizeof(SharedAttentionArgs) == 152);

// W binds a read-only master KV bank (FP16 or KV8); KV and CS remain private to this branch.
INK_KERNEL(k_attn_shared) {
    const auto args = arg<SharedAttentionArgs>(packed_args);
    const MasterHistory master{reinterpret_cast<const half *>(W), args.seam,
        args.master_k_base, args.master_v_base, args.master_cap, args.private_tail.ring};
    __shared__ AttentionLds lds;
    attn_partial<false, false, true>(args.private_tail, blockIdx.x, blockIdx.y, PB, A, KV, CS, lds, {}, master);
}
#endif

#undef KVROW
#undef KVIDX
#endif

#if !defined(INK_FULL_ATTN_ONLY) && !defined(INK_SWA_ATTN_ONLY)
// Merge split partials (+ zero-logit sink) and apply the sigmoid output gate.
__device__ __forceinline__ void attn_combine(float *A, const CombineArgs a, uint h, uint tid) {
    const float *P = A + a.part_off + h * a.nsplit * (HD + 2);
    float M = 0.0f;  // sink logit
    for (uint s = 0; s < a.nsplit; s++) M = max(M, P[s * (HD + 2)]);
    float L = expf(-M), o = 0.0f;
    for (uint s = 0; s < a.nsplit; s++) {
        const float w = expf(P[s * (HD + 2)] - M);
        L += w * P[s * (HD + 2) + 1];
        o += w * P[s * (HD + 2) + 2 + tid];
    }
    const uint i = h * HD + tid;
    A[a.out_off + i] = o / L * sigm(A[a.gate_off + i]);
}

#ifdef INK_BATCH_COMBINE_ONLY
// Mirrors abi.rs CombineChunkArgs. Grid (NH, actual tokens), 128 threads.
struct CombineChunkArgs {
    uint part_off, gate_off, out_off, arena_base, arena_stride;
    uint nsplit[PREFILL_WIDTH];
};
static_assert(sizeof(CombineChunkArgs) == 532);
static_assert(__builtin_offsetof(CombineChunkArgs, nsplit) == 20);

INK_KERNEL(k_attn_combine_chunk) {
    const auto a = arg<CombineChunkArgs>(packed_args);
    const uint token = blockIdx.y;
    float *arena = A + (a.arena_base - token * a.arena_stride);
    attn_combine(arena, {a.part_off, a.nsplit[token], a.gate_off, a.out_off},
                 blockIdx.x, threadIdx.x);
}

// Mirrors abi.rs VerifyCombineArgs: a grouped verify combine takes its split count from the row
// table instead of a packed array, so one dispatch serves every row's partials.
struct VerifyCombineArgs { uint part_off, gate_off, out_off, arena_base, arena_stride; };
static_assert(sizeof(VerifyCombineArgs) == 20);

// Grid (width, NH, 1): x is the row, y the query head. A row past the live width has no partials
// and returns.
INK_KERNEL(k_verify_attn_combine) {
    const auto a = arg<VerifyCombineArgs>(packed_args);
    const VerifyRows meta = VerifyRows::read(packed_args);
    const uint row = blockIdx.x, nsplit = meta.split(row).count;
    if (nsplit == 0) return;
    float *arena = A + (a.arena_base - row * a.arena_stride);
    attn_combine(arena, {a.part_off, nsplit, a.gate_off, a.out_off}, blockIdx.y, threadIdx.x);
}
#else
INK_KERNEL(k_attn_combine) {
    attn_combine(A, arg<CombineArgs>(packed_args), blockIdx.x, threadIdx.x);
}

#if defined(__HIP_PLATFORM_AMD__)
struct WholeCombineArgs { CombineArgs combine; uint ring, meta_lo, meta_hi; };
static_assert(sizeof(WholeCombineArgs) == 28);

INK_KERNEL(k_whole_attn_combine) {
    const auto args = arg<WholeCombineArgs>(packed_args);
    auto a = args.combine;
    a.nsplit = whole_meta(args.meta_lo, args.meta_hi).split[args.ring].count;
    attn_combine(A, a, blockIdx.x, threadIdx.x);
}
#endif
#endif
#endif

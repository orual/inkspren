#include "decode_common.h"
#include "verifier_prefix.h"

struct AttnPostArgs {
    uint out_off;
    int res_off;
    uint cs_off, convw_off, arena_stride, tokens;
};
static_assert(sizeof(AttnPostArgs) == 24);

// One channel owns its taps. The oldest arena is at the high end of the span.
template<bool Prefix>
__device__ __forceinline__ void attn_post_chunk(const AttnPostArgs &a, const uchar *PB,
                                               float *A, float *CS, VerifierPrefix prefix = {}) {
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint remaining = a.tokens; remaining > 0; --remaining) {
        float *arena = A + (remaining - 1) * a.arena_stride;
        const float y = arena[a.out_off + row];
        const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
        h0 = h1; h1 = h2; h2 = y;
        if constexpr (Prefix) {
            const uint r = a.tokens - remaining;
            if (prefix && r + 3u < a.tokens) prefix.record(a.cs_off / 3 + row, r, y);
            if (r + 1u == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        }
        float o = (y + conv) * 0.4472135954999579f;
        if (a.res_off >= 0) o += arena[a.res_off + row];
        arena[a.out_off + row] = o;
    }
    if (!Prefix || !prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}

INK_KERNEL(k_attn_post_chunk) {
    attn_post_chunk<false>(arg<AttnPostArgs>(packed_args), PB, A, CS);
}
INK_KERNEL(k_attn_post_chunk_prefix) {
    attn_post_chunk<true>(arg<AttnPostArgs>(packed_args), PB, A, CS, VerifierPrefix::read(packed_args));
}

struct MsPostChunkArgs {
    uint out_off;
    int res_off;
    uint cs_off, convw_off, arena_stride, cs_ch_stride;
    uint sum_off;
    uint counts[8];
    uchar rows[8][36];
};
static_assert(sizeof(MsPostChunkArgs) == 348);

// Channel-parallel multistream attention post-conv scan.
// Grid: (E / 256, 7, 1), block: 256. Each channel keeps its 3 conv taps in registers across
// all ticks in the chunk and writes CS once at the end (replaces up to 240 launches with 1).
INK_KERNEL(k_ms_attn_post_chunk) {
    const auto a = arg<MsPostChunkArgs>(packed_args);
    const uint ch = blockIdx.y;
    const uint n = a.counts[ch];
    if (n == 0) return;
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *h = CS + a.cs_off + ch * a.cs_ch_stride + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint k = 0; k < n; ++k) {
        float *arena = A + size_t(a.rows[ch][k]) * a.arena_stride;
        const float y = arena[a.out_off + row];
        const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
        h0 = h1; h1 = h2; h2 = y;
        float o = (y + conv) * 0.4472135954999579f;
        if (a.res_off >= 0) o += arena[a.res_off + row];
        arena[a.out_off + row] = o;
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}

struct AttnPostParArgs {
    uint in_off, out_off;
    int res_off;
    uint cs_off, convw_off, arena_stride, tokens;
};
static_assert(sizeof(AttnPostParArgs) == 28);

// Parallel 4-tap FIR attention post-conv for prefill (reads in_off, writes disjoint out_off).
// Grid: (E / 64, tokens.div_ceil(8), 1), block: 64.
INK_KERNEL(k_attn_post_par) {
    const auto a = arg<AttnPostParArgs>(packed_args);
    const uint ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= E) return;
    const uint t0 = blockIdx.y * 8u;
    const uint t1 = min(a.tokens, t0 + 8u);
    if (t0 >= t1) return;
    const float *h = CS + a.cs_off + ch * 3;
    const float *w = reinterpret_cast<const float *>(PB + a.convw_off) + ch * 4;
    auto raw_at = [&](uint t) -> float {
        return A[(a.tokens - 1u - t) * a.arena_stride + a.in_off + ch];
    };
    float h0 = t0 >= 3u ? raw_at(t0 - 3u) : h[t0];
    float h1 = t0 >= 2u ? raw_at(t0 - 2u) : h[t0 + 1u];
    float h2 = t0 >= 1u ? raw_at(t0 - 1u) : h[t0 + 2u];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint t = t0; t < t1; ++t) {
        float *arena = A + (a.tokens - 1u - t) * a.arena_stride;
        const float y = arena[a.in_off + ch];
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        float o = (y + conv) * 0.4472135954999579f;
        if (a.res_off >= 0) o += arena[a.res_off + ch];
        arena[a.out_off + ch] = o;
    }
}

// Publishes the final 3 raw taps from in_off into CS after k_attn_post_par.
// Grid: (E / 64, 1, 1), block: 64.
INK_KERNEL(k_attn_post_cs) {
    const auto a = arg<AttnPostParArgs>(packed_args);
    const uint ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= E) return;
    float *h = CS + a.cs_off + ch * 3;
    const float ho[3] = {h[0], h[1], h[2]};
    auto raw_at = [&](uint t) -> float {
        return A[(a.tokens - 1u - t) * a.arena_stride + a.in_off + ch];
    };
#pragma unroll
    for (uint k = 0; k < 3u; ++k) {
        const uint src = a.tokens + k;
        h[k] = src < 3u ? ho[src] : raw_at(src - 3u);
    }
}

INK_KERNEL(k_commit_conv_prefix) {
    const auto a = arg<uint4>(packed_args);
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.x) return;
    const auto *original = reinterpret_cast<const float *>(uint64_t(a.y) | (uint64_t(a.z) << 32));
    const auto prefix = VerifierPrefix::read(packed_args);
    const auto *row0 = reinterpret_cast<const float *>(uint64_t(prefix.lo) | (uint64_t(prefix.hi) << 32));
    float *live = CS + c * 3;
    const float tail[3] = {live[0], live[1], live[2]};
    for (uint tap = 0; tap < 3; ++tap) {
        const uint src = prefix.keep + tap;
        live[tap] = src < 3 ? original[c * 3 + src]
                  : src < a.w ? row0[c * VERIFY_JOURNAL_SLOTS + (src - 3u)] : tail[src - a.w];
    }
}

struct Copy2dU16Args {
    uint src_lo, src_hi;
    uint dst_lo, dst_hi;
    uint src_pitch, dst_pitch, width, planes;
};
static_assert(sizeof(Copy2dU16Args) == 32);

// Single-launch 2D pitched u16 copy across all `planes` (replaces per-row ROCclr copyBuffer loops).
// Grid: (planes, 1, 1), block: 128.
INK_KERNEL(k_copy_2d_u16) {
    const auto a = arg<Copy2dU16Args>(packed_args);
    const uint p = blockIdx.x;
    if (p >= a.planes) return;
    const auto *src = reinterpret_cast<const uint16_t *>(uint64_t(a.src_lo) | (uint64_t(a.src_hi) << 32))
                    + size_t(p) * a.src_pitch;
    auto *dst = reinterpret_cast<uint16_t *>(uint64_t(a.dst_lo) | (uint64_t(a.dst_hi) << 32))
              + size_t(p) * a.dst_pitch;
    if ((a.width & 3u) == 0u && ((uintptr_t(src) | uintptr_t(dst)) & 7u) == 0u) {
        const uint n = a.width >> 2;
        const auto *s4 = reinterpret_cast<const uint2 *>(src);
        auto *d4 = reinterpret_cast<uint2 *>(dst);
        for (uint i = threadIdx.x; i < n; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (uint i = threadIdx.x; i < a.width; i += blockDim.x) dst[i] = src[i];
    }
}

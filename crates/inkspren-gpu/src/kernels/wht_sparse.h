// SPDX-License-Identifier: GPL-3.0-or-later
// Eris, Inkling Engine 4be5bed685e937e4cb6f0143bb17afa5cb51a763,
// src/batch_opt.metal page summary math and score sources; native adaptation.
#pragma once

#include "paged_attention.h"
#include "wht_pool_device.h"

namespace ink_wht_sparse {
namespace pool = ink_wht_pool;
constexpr uint subblocks = 8, subgroup = 16, page_rows = 128, max_top = 128;
constexpr float pin_score = 1e20f;

struct alignas(16) Quest {
    int8_t k_min[HD], k_max[HD], k_mean[HD], v_mean[HD];
    ink_f16 sc_kmin, sc_kmax, sc_kmean, sc_vmean;
    uint count, page_id;
};
struct alignas(16) Wht2 {
    uint k_sk[subblocks][8], k_mean4[16], v_mean4[16];
    ink_f16 sc_sk[subblocks], sc_kmean, sc_vmean;
    uint count, page_id, pad0;
};
struct alignas(16) Wht4Sub16 {
    uint k_sk[16][16], k_mean4[16], v_mean4[16];
    ink_f16 sc_sk[16], sc_kmean, sc_vmean;
    uint count, page_id, pad0;
};
struct alignas(16) KExactPage {
    uint k_codes[page_rows][16];
    ink_f16 sc_k[page_rows];
    uint k_mean4[16], v_mean4[16];
    ink_f16 sc_kmean, sc_vmean;
    uint count, page_id, pad0;
};
static_assert(sizeof(Quest) == 528 && offsetof(Quest, count) == 520);
static_assert(sizeof(Wht2) == 416 && offsetof(Wht2, count) == 404);
static_assert(sizeof(Wht4Sub16) == 1200 && offsetof(Wht4Sub16, count) == 1188);
static_assert(sizeof(KExactPage) == 8592 && offsetof(KExactPage, count) == 8580);

__device__ inline float coord(const uint32_t *codes, const ink_f16 *scales,
                             pool::Layout l, uint g, uint t, uint d, bool v) {
    const uint bits = v ? pool::value_bits(l.mode) : pool::key_bits(l.mode);
    return pool::unpack(codes + l.word(0, 0, g, v, t), ink_from_f16(scales[l.scale(0, 0, g, v, t)]), bits, d);
}

__device__ inline void quest_vector(float x, int8_t *q, ink_f16 *out_scale, uint d, float *scratch) {
    const float m = tg_max(fabsf(x), scratch, d >> 5, d & 31, 4);
    const float scale = max(m / 127.0f, 1e-7f);
    q[d] = int8_t(clamp(int(rintf(x / scale)), -127, 127));
    if (d == 0) *out_scale = ink_to_f16(scale);
}

__device__ inline void summarize(Quest &out, const uint32_t *codes, const ink_f16 *scales,
                                 pool::Layout l, uint count, uint page, uint g, uint d, float *scratch) {
    float mn = 1e30f, mx = -1e30f, sum = 0.f, vs = 0.f;
    for (uint t = 0; t < count; ++t) {
        const float k = coord(codes, scales, l, g, t, d, false);
        mn = min(mn, k); mx = max(mx, k); sum += k;
        vs += coord(codes, scales, l, g, t, d, true);
    }
    const float inv = 1.f / float(count);
    quest_vector(mn, out.k_min, &out.sc_kmin, d, scratch);
    quest_vector(mx, out.k_max, &out.sc_kmax, d, scratch);
    quest_vector(sum * inv, out.k_mean, &out.sc_kmean, d, scratch);
    quest_vector(vs * inv, out.v_mean, &out.sc_vmean, d, scratch);
    if (d == 0) { out.count = count; out.page_id = page; }
}

__device__ inline void summarize(Wht2 &out, const uint32_t *codes, const ink_f16 *scales,
                                 pool::Layout l, uint count, uint page, uint g, uint d, float *scratch) {
    pool::Wave32 wave;
    const uint sub_rows = l.page_rows / subblocks;
    float ks = 0.f, vs = 0.f;
    for (uint s = 0; s < subblocks; ++s) {
        const uint begin = s * sub_rows, end = min(count, begin + sub_rows);
        if (end > begin) {
            float sub_sum = 0.f;
            for (uint t = begin; t < end; ++t) sub_sum += coord(codes, scales, l, g, t, d, false);
            ks += sub_sum;
            pool::pack(wave, sub_sum / float(end - begin), 2, d, scratch, out.k_sk[s], out.sc_sk+s);
        } else {
            if ((d & 15u) == 0) out.k_sk[s][d >> 4] = 0;
            if (d == 0) out.sc_sk[s] = ink_to_f16(0);
        }
    }
    for (uint t = 0; t < count; ++t) vs += coord(codes, scales, l, g, t, d, true);
    const float inv = 1.f / float(count);
    pool::pack(wave, ks * inv, 4, d, scratch, out.k_mean4, &out.sc_kmean);
    pool::pack(wave, vs * inv, 4, d, scratch, out.v_mean4, &out.sc_vmean);
    if (d == 0) { out.count = count; out.page_id = page; out.pad0 = 0; }
}

__device__ inline void summarize(Wht4Sub16 &out, const uint32_t *codes, const ink_f16 *scales,
                                 pool::Layout l, uint count, uint page, uint g, uint d, float *scratch) {
    pool::Wave32 wave;
    constexpr uint subs = 16;
    const uint sub_rows = l.page_rows / subs;
    float ks = 0.f, vs = 0.f;
    for (uint s = 0; s < subs; ++s) {
        const uint begin = s * sub_rows, end = min(count, begin + sub_rows);
        if (end > begin) {
            float sub_sum = 0.f;
            for (uint t = begin; t < end; ++t) sub_sum += coord(codes, scales, l, g, t, d, false);
            ks += sub_sum;
            pool::pack(wave, sub_sum / float(end - begin), 4, d, scratch, out.k_sk[s], out.sc_sk + s);
        } else {
            if ((d & 7u) == 0) out.k_sk[s][d >> 3] = 0;
            if (d == 0) out.sc_sk[s] = ink_to_f16(0);
        }
    }
    for (uint t = 0; t < count; ++t) vs += coord(codes, scales, l, g, t, d, true);
    const float inv = 1.f / float(count);
    pool::pack(wave, ks * inv, 4, d, scratch, out.k_mean4, &out.sc_kmean);
    pool::pack(wave, vs * inv, 4, d, scratch, out.v_mean4, &out.sc_vmean);
    if (d == 0) { out.count = count; out.page_id = page; out.pad0 = 0; }
}

__device__ inline void summarize(KExactPage &out, const uint32_t *codes, const ink_f16 *scales,
                                 pool::Layout l, uint count, uint page, uint g, uint d, float *scratch) {
    pool::Wave32 wave;
    // Thread d (0..127) copies row d's exact 4-bit KV4 key codes + scale directly.
    if (d < count) {
        const uint32_t *src = codes + l.word(0, 0, g, false, d);
        #pragma unroll
        for (uint w = 0; w < 16; ++w) out.k_codes[d][w] = src[w];
        out.sc_k[d] = scales[l.scale(0, 0, g, false, d)];
    } else {
        #pragma unroll
        for (uint w = 0; w < 16; ++w) out.k_codes[d][w] = 0u;
        out.sc_k[d] = ink_to_f16(0.f);
    }
    float ks = 0.f, vs = 0.f;
    for (uint t = 0; t < count; ++t) {
        ks += coord(codes, scales, l, g, t, d, false);
        vs += coord(codes, scales, l, g, t, d, true);
    }
    const float inv = 1.f / float(count);
    pool::pack(wave, ks * inv, 4, d, scratch, out.k_mean4, &out.sc_kmean);
    pool::pack(wave, vs * inv, 4, d, scratch, out.v_mean4, &out.sc_vmean);
    if (d == 0) { out.count = count; out.page_id = page; out.pad0 = 0; }
}

__device__ inline float quest_score(const Quest &s, const float *q, const float *sink, uint lane) {
    const float mn = ink_from_f16(s.sc_kmin), mx = ink_from_f16(s.sc_kmax);
    float best = -INFINITY;
    for (uint h = 0; h < 3; ++h) {
        float x = 0;
        for (uint i = 0; i < 4; ++i) {
            const uint d = 4*lane+i;
            const float v = q[h*HD+d];
            x += max(v * (mn*s.k_min[d]), v * (mx*s.k_max[d]));
        }
        best = max(best, simd_sum(x) - sink[h]);
    }
    return best;
}

__device__ inline float sketch_score(const Wht2 &s, const float *q, const float *sink, uint lane) {
    const uint sb = lane >> 2, d0 = (lane & 3u) * 32;
    const float scale = ink_from_f16(s.sc_sk[sb]);
    float best = -INFINITY;
    if (scale > 0.f) {
        for (uint h = 0; h < 3; ++h) {
            float x = 0;
            for (uint i = 0; i < 32; ++i) {
                const uint d = d0+i;
                x += q[h*HD+d] * pool::unpack(s.k_sk[sb], 1.f, 2, d);
            }
            // Four lanes per sketch; all four have the same scale and validity.
            x += ink_subwarp_xor<4>(x, 1);
            x += ink_subwarp_xor<4>(x, 2);
            best = max(best, x*scale - sink[h]);
        }
    }
    return simd_max(best);
}

__device__ inline float centroid(const Quest &s, uint d, bool v) {
    return v ? float(s.v_mean[d]) * ink_from_f16(s.sc_vmean)
             : float(s.k_mean[d]) * ink_from_f16(s.sc_kmean);
}
__device__ inline float centroid(const Wht2 &s, uint d, bool v) {
    return pool::unpack(v ? s.v_mean4 : s.k_mean4, ink_from_f16(v ? s.sc_vmean : s.sc_kmean), 4, d);
}
__device__ inline float centroid(const Wht4Sub16 &s, uint d, bool v) {
    return pool::unpack(v ? s.v_mean4 : s.k_mean4, ink_from_f16(v ? s.sc_vmean : s.sc_kmean), 4, d);
}
__device__ inline float centroid(const KExactPage &s, uint d, bool v) {
    return pool::unpack(v ? s.v_mean4 : s.k_mean4, ink_from_f16(v ? s.sc_vmean : s.sc_kmean), 4, d);
}

__device__ inline uint order(float x) {
    const auto bits = as_type<uint>(x);
    return bits ^ ((bits >> 31) ? UINT32_MAX : 0x80000000u);
}
} // namespace ink_wht_sparse

// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-page WHT attention adapted from Eris, Inkling Engine
// batch_opt.metal k_attn_wht_chunk and k_attn_sparse_wht_b
// 4be5bed685e937e4cb6f0143bb17afa5cb51a763, 2026-11-28.
#include "paged_attention.h"
#include "kv8_device.h"
#include "wht_sparse.h"

namespace {
namespace pool = ink_wht_pool;
static_assert(NKV == pool::kv_heads && HD == pool::width);
namespace sp = ink_wht_sparse;
constexpr uint page_rows = sp::page_rows;

struct WhtArgs {
    PagedArgs chunk;
    uint visit, mode, page_start, valid_rows, first_row, row_count;
    WideWords dc_mean;
};
static_assert(sizeof(WhtArgs) == 732 && alignof(WhtArgs) == 4);

struct SparseArgs {
    WhtArgs base;
    WideWords summary, work, pins, counters;
    uint style, far, top, words;
    uint use_centroids;
};
static_assert(sizeof(SparseArgs) == 784 && alignof(SparseArgs) == 4);

struct FoldArgs {
    SparseArgs sparse;
    WideWords table, partial;
    uint page_width, tiles, begin, end, emit;
};
static_assert(sizeof(FoldArgs) == 820 && alignof(FoldArgs) == 4);

// Exact-recent hybrid: the native paged splits are reduced into an external
// [row][head][HD+2] buffer while A.part_off is reused for the far fold's packed state.
struct RecentArgs {
    PagedArgs chunk;
    WideWords recent;
    uint visit;      // pool slot; the save pass ignores it
};
static_assert(sizeof(RecentArgs) == 712 && alignof(RecentArgs) == 4);

__device__ inline uint *mask_for(SparseArgs a, uint group, uint g) {
    return reinterpret_cast<uint *>(a.work.value()) +
        (size_t(group) * NKV + g) * (a.far + a.words) + a.far;
}

template<class Summary>
__device__ void make_summary(const SparseArgs a, const half *kv, float *scratch) {
    const auto l = pool::Layout{page_rows, 1, pool::Mode(a.base.mode)};
    const auto *code = reinterpret_cast<const uint *>(kv);
    const auto *scale = reinterpret_cast<const ink_f16 *>(code + l.words_per_page());
    const uint pg = a.base.page_start / page_rows, g = blockIdx.x;
    const auto sums = reinterpret_cast<Summary *>(a.summary.value());
    sp::summarize(sums[pg*NKV+g], code, scale, l, a.base.valid_rows, pg, g, threadIdx.x, scratch);
}

__device__ inline pool::Layout layout(uint mode) { return {page_rows, 1, pool::Mode(mode)}; }

__device__ inline ink_f16 *scales(half *page, pool::Layout l) {
    return reinterpret_cast<ink_f16 *>(reinterpret_cast<uint32_t *>(page) + l.words_per_page());
}

__device__ inline float4 read4(half *page, pool::Layout l, uint row, uint head, uint dim, bool value) {
    const auto bits = value ? pool::value_bits(l.mode) : pool::key_bits(l.mode);
    const auto *words = reinterpret_cast<const uint32_t *>(page) + l.word(0, 0, head, value, row);
    const float sc = ink_from_f16(scales(page, l)[l.scale(0, 0, head, value, row)]);
    return make_float4(pool::unpack(words, sc, bits, dim), pool::unpack(words, sc, bits, dim + 1),
                       pool::unpack(words, sc, bits, dim + 2), pool::unpack(words, sc, bits, dim + 3));
}

struct Fold {
    float4 q[3][HD / 4];
    float4 rel[3][NREL / 4];
    float m[4][3], l[4][3];
    float4 o[4][3][HD / 4];
};
} // namespace

// Normalize Q and relative projections exactly once per query. K/V inputs have
// already been normalized by the native convolution and cache prepare pass.
INK_KERNEL(k_wht_query) {
    const auto a = arg<WhtArgs>(packed_args);
    const auto &c = a.chunk;
    const auto &d = c.attn;
    const uint tid = threadIdx.x, g = blockIdx.y, row = blockIdx.x;
    const uint lane = tid & 31u, sg = tid >> 5;
    const float *qc = reinterpret_cast<const float *>(PB + d.qclip_w);
    const float *rc = reinterpret_cast<const float *>(PB + d.relclip_w);
    float *act = c.arena(A, row);
    __shared__ float reduce[4], scratch[HD];
    pool::Wave32 wave;
    const float *dc_ptr = reinterpret_cast<const float *>(a.dc_mean.value());
    const float mu = dc_ptr ? dc_ptr[g * HD + tid] : 0.0f;
    for (uint h = 0; h < 3; ++h) {
        const uint qi = (g * 3 + h) * HD + tid;
        const float q = act[d.q_off + qi] * qc[qi];
        const float ss = tg_sum(q * q, reduce, sg, lane, 4);
        const float f = clamp(QK_CLIP / (sqrtf(ss) + 1e-6f), 0.0f, 1.0f) * c.tau[row] * 0.08838834764831845f;
        const float qf = q * f;
        if (dc_ptr) {
            const float dc_bias = tg_sum(qf * mu, reduce, sg, lane, 4);
            if (tid == 0) act[d.sink_off + g * 3 + h] -= dc_bias;
        }
        const float qr = pool::transform(wave, pool::sign(a.visit, g, tid) * qf, tid, scratch);
        act[d.q_off + qi] = ink_from_f16(ink_to_f16(qr));
    }
    const uint h = tid / NREL, i = tid % NREL;
    const uint ci = (g * 3 + h) * NREL + i;
    const float r = h < 3 ? act[d.r_off + ci] * rc[ci] : 0.0f;
    float ss = r * r;
    for (uint s = 1; s < NREL; s <<= 1) ss += simd_shuffle_xor(ss, s);
    if (h < 3) act[d.r_off + ci] = r * clamp(REL_CLIP / (sqrtf(ss) + 1e-6f), 0.0f, 1.0f) * c.tau[row];
}

// Compute per-KV-head constant DC key mean [NKV][HD] over the first n_toks rows of source.
extern "C" __global__ void k_wht_compute_dc_mean(const half *source, float *dc_mean,
                                                 size_t k_base, size_t head_stride,
                                                 uint n_toks, uint kv8) {
    const uint g = blockIdx.x, tid = threadIdx.x;
    const size_t row_words = kv8 ? (HD / 2) : HD;
    const size_t head_base = k_base + size_t(g) * head_stride;
    float acc = 0.0f;
    for (uint i = 0; i < n_toks; ++i) {
        const half *src_row = source + head_base + size_t(i) * row_words;
        if (kv8) {
            const auto *p = ink_kv8::row(src_row);
            acc += float(p[tid]) * ink_kv8::scale(ink_kv8::stored_code(p));
        } else {
            acc += __half2float(src_row[tid]);
        }
    }
    dc_mean[g * HD + tid] = n_toks ? (acc / float(n_toks)) : 0.0f;
}

// Compute per-KV-head constant DC key mean [NKV][HD] from the prepared arena A on chunk 0
// (when WHT starts directly at pos == 0 without dense->paged migration).
INK_KERNEL(k_wht_compute_dc_mean_arena) {
    const auto a = arg<WhtArgs>(packed_args);
    const auto &c = a.chunk;
    const uint g = blockIdx.x, tid = threadIdx.x;
    float *out = reinterpret_cast<float *>(a.dc_mean.value());
    if (!out) return;
    const uint n = min(c.tokens, 2048u);
    float acc = 0.0f;
    for (uint r = 0; r < n; ++r) {
        acc += c.arena(A, r)[c.attn.k_off + g * HD + tid];
    }
    out[g * HD + tid] = n ? (acc / float(n)) : 0.0f;
}

// Move one complete 128-row page of already normalized native head-strided FP16 or KV8 K/V
// into the pool: the slot's sign seasoning and WHT rotation are applied exactly as the
// append path would, so folds and summaries read imported pages like any other page.
extern "C" __global__ void k_wht_import_page(const half *source, half *target, uint visit,
                                             size_t k_base, size_t v_base, size_t head_stride,
                                             uint kv8, uint64_t dc_mean_addr) {
    const uint row = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const auto l = pool::Layout{page_rows, 1, pool::Mode::KV4};
    auto *codes = reinterpret_cast<uint32_t *>(target);
    auto *sc = scales(target, l);
    const float *dc_ptr = reinterpret_cast<const float *>(dc_mean_addr);
    const float mu = dc_ptr ? dc_ptr[g * HD + tid] : 0.0f;
    __shared__ float scratch[HD], reduce[4];
    pool::Wave32 wave;
    const size_t row_words = kv8 ? (HD / 2) : HD;
    const size_t row_at = size_t(g) * head_stride + size_t(row) * row_words;
    for (bool value : {false, true}) {
        const half *src_row = source + (value ? v_base : k_base) + row_at;
        float x;
        if (kv8) {
            const auto *p = ink_kv8::row(src_row);
            x = float(p[tid]) * ink_kv8::scale(ink_kv8::stored_code(p));
        } else {
            x = __half2float(src_row[tid]);
        }
        if (!value) x -= mu;
        const float rot = pool::transform(wave, x * pool::sign(visit, g, tid), tid, scratch);
        const uint bits = value ? pool::value_bits(l.mode) : pool::key_bits(l.mode);
        pool::pack(wave, rot, bits, tid, reduce, codes + l.word(0, 0, g, value, row),
                   sc + l.scale(0, 0, g, value, row));
    }
}

// Per-head summary of the freshly imported page, keyed by its logical page id.
extern "C" __global__ void k_wht_import_summary(const half *page, void *summary, uint logical_page, uint style) {
    const auto l = pool::Layout{page_rows, 1, pool::Mode::KV4};
    const auto *code = reinterpret_cast<const uint *>(page);
    const auto *scale = reinterpret_cast<const ink_f16 *>(code + l.words_per_page());
    __shared__ float scratch[4];
    if (style == 6) {
        auto *sums = reinterpret_cast<sp::KExactPage *>(summary);
        sp::summarize(sums[logical_page * NKV + blockIdx.x], code, scale, l, page_rows,
                      logical_page, blockIdx.x, threadIdx.x, scratch);
    } else {
        auto *sums = reinterpret_cast<sp::Wht2 *>(summary);
        sp::summarize(sums[logical_page * NKV + blockIdx.x], code, scale, l, page_rows,
                      logical_page, blockIdx.x, threadIdx.x, scratch);
    }
}

namespace {
__device__ __forceinline__ void append_row(const WhtArgs &a, float *A, half *page,
                                            uint i, uint row, float *scratch, float *reduce) {
    const uint tid = threadIdx.x, g = blockIdx.y;
    const auto l = layout(a.mode);
    const float *act = a.chunk.arena(A, i);
    auto *codes = reinterpret_cast<uint32_t *>(page);
    auto *sc = scales(page, l);
    const float *dc_ptr = reinterpret_cast<const float *>(a.dc_mean.value());
    const float mu = dc_ptr ? dc_ptr[g * HD + tid] : 0.0f;
    pool::Wave32 wave;
    for (bool value : {false, true}) {
        const uint offset = value ? a.chunk.attn.v_off : a.chunk.attn.k_off;
        const uint bits = value ? pool::value_bits(l.mode) : pool::key_bits(l.mode);
        const float raw = act[offset + g * HD + tid] - (value ? 0.0f : mu);
        const float x = raw * pool::sign(a.visit, g, tid);
        const float rot = pool::transform(wave, x, tid, scratch);
        pool::pack(wave, rot, bits, tid, reduce, codes + l.word(0, 0, g, value, row),
                   sc + l.scale(0, 0, g, value, row));
    }
}
} // namespace

#ifdef INK_WHT_TEST_REFERENCE
INK_KERNEL(k_wht_append) {
    const auto a = arg<WhtArgs>(packed_args);
    const uint i = blockIdx.x;
    if (i >= a.row_count) return;
    const uint row = a.chunk.attn.pos + a.first_row + i - a.page_start;
    __shared__ float scratch[HD], reduce[4];
    append_row(a, A, KV, a.first_row + i, row, scratch, reduce);
}

INK_KERNEL(k_wht_summary) {
    const auto a = arg<SparseArgs>(packed_args);
    __shared__ float scratch[4];
    if (a.style == 1) make_summary<sp::Wht2>(a, KV, scratch);
    else if (a.style == 4) make_summary<sp::Wht4Sub16>(a, KV, scratch);
    else if (a.style == 6) make_summary<sp::KExactPage>(a, KV, scratch);
    else make_summary<sp::Quest>(a, KV, scratch);
}
#endif

INK_KERNEL(k_wht_append_chunk) {
    const auto a = arg<FoldArgs>(packed_args);
    const auto *table = reinterpret_cast<const uint64_t *>(a.table.value());
    const uint pos = a.sparse.base.chunk.attn.pos + blockIdx.x;
    auto *page = reinterpret_cast<half *>(table[pos / page_rows - a.begin]);
    __shared__ float scratch[HD], reduce[4];
    append_row(a.sparse.base, A, page, blockIdx.x, pos % page_rows, scratch, reduce);
}

INK_KERNEL(k_wht_seal_chunk) {
    const auto f = arg<FoldArgs>(packed_args);
    auto a = f.sparse;
    const auto *table = reinterpret_cast<const uint64_t *>(f.table.value());
    const uint p = a.base.chunk.attn.pos / page_rows + blockIdx.y;
    a.base.page_start = p * page_rows;
    a.base.valid_rows = page_rows;
    const auto *page = reinterpret_cast<const half *>(table[p - f.begin]);
    __shared__ float scratch[4];
    if (a.style == 1) make_summary<sp::Wht2>(a, page, scratch);
    else if (a.style == 4) make_summary<sp::Wht4Sub16>(a, page, scratch);
    else if (a.style == 6) make_summary<sp::KExactPage>(a, page, scratch);
    else make_summary<sp::Quest>(a, page, scratch);
}

// This stage scores up to sixteen chronological queries together, sharing a retrieval mask.
// Four radix passes keep the complete threshold bucket; ties choose lower logical page IDs.
// Group = 1 scores one row per block instead, so every row of a trial keeps its own exact
// mask; a trial shares one far cutoff because the caller confines it to a single page.
namespace {
template<uint Group>
__device__ __forceinline__ void select_pages(SparseArgs a, float *A) {
    const auto &c = a.base.chunk;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint group = blockIdx.x, g = blockIdx.y;
    const uint first = group*Group, end = min(first+Group,c.tokens);
    auto *mask = mask_for(a,group,g);
    auto *score = mask - a.far;
    const auto *pins = reinterpret_cast<const uint *>(a.pins.value());
    const auto *wht = reinterpret_cast<const sp::Wht2 *>(a.summary.value());
    const auto *wht4 = reinterpret_cast<const sp::Wht4Sub16 *>(a.summary.value());
    const auto *kexact = reinterpret_cast<const sp::KExactPage *>(a.summary.value());
    const auto *quest = reinterpret_cast<const sp::Quest *>(a.summary.value());
    __shared__ float q[Group][3 * HD], sink[Group][3];
    __shared__ uint32_t q8[Group][3][32];
    __shared__ float q8_sc[Group][3];
    __shared__ int q8_sum8[Group][3];
    __shared__ uint hist[256], prefix, remaining, equal_base;
    __shared__ uint counts[8];

    for (uint i = tid; i < a.words; i += 256) mask[i] = 0;
    for (uint i = tid; i < (end-first)*3*HD; i += 256) {
        const uint row = i / (3*HD), d = i % (3*HD);
        q[row][d] = c.arena(A, first+row)[c.attn.q_off + g*3*HD + d];
    }
    for (uint i = tid; i < (end-first)*3; i += 256)
        sink[i/3][i%3] = c.arena(A, first+i/3)[c.attn.sink_off + g*3+i%3];
    __syncthreads();
    if (a.style == 4 || a.style == 6) {
        const uint nrows = end - first;
        for (uint rh = wave; rh < nrows * 3; rh += 8) {
            const uint r = rh / 3, h = rh % 3;
            const float *qh = q[r] + h * HD;
            float m = 0.f;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) m = max(m, fabsf(qh[lane * 4 + i]));
            m = simd_max(m);
            const float sc = max(m / 127.0f, 1e-7f);
            const float inv = 1.0f / sc;
            uint32_t packed = 0;
            int lsum = 0;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const int v = clamp(int(rintf(qh[lane * 4 + i] * inv)), -127, 127);
                lsum += v;
                packed |= (uint32_t(v) & 0xFFu) << (8u * i);
            }
            q8[r][h][lane] = packed;
            const int total_sum = int(simd_sum(float(lsum)));
            if (lane == 0) {
                q8_sc[r][h] = sc;
                q8_sum8[r][h] = 8 * total_sum;
            }
        }
        __syncthreads();
    }
    for (uint p = wave; p < a.far; p += 8) {
        const bool pinned = pins && ((pins[p/32] >> (p%32)) & 1u);
        float best = pinned ? sp::pin_score : -INFINITY;
        if (!pinned) {
            const uint at = p * NKV + g;
            if (a.style == 1) {
                const auto &s = wht[at];
                const uint sb = lane >> 2, d0 = (lane & 3u) * 32;
                const float scale = ink_from_f16(s.sc_sk[sb]);
                float local_best = -INFINITY;
                if (scale > 0.f) {
                    constexpr float lm2[4] = {-1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f};
                    const uint w0 = s.k_sk[sb][(lane & 3u) * 2];
                    const uint w1 = s.k_sk[sb][(lane & 3u) * 2 + 1];
                    float sk[32];
                    #pragma unroll
                    for (uint i = 0; i < 16; ++i) {
                        sk[i]      = lm2[(w0 >> (2u * i)) & 3u];
                        sk[16 + i] = lm2[(w1 >> (2u * i)) & 3u];
                    }
                    const uint nrows = end - first;
                    for (uint r = 0; r < nrows; ++r) {
                        const float *qr = q[r];
                        const float *sr = sink[r];
                        #pragma unroll
                        for (uint h = 0; h < 3; ++h) {
                            const float *qh = qr + h * HD + d0;
                            float x = 0.f;
                            #pragma unroll
                            for (uint i = 0; i < 32; ++i) x += qh[i] * sk[i];
                            x += ink_subwarp_xor<4>(x, 1);
                            x += ink_subwarp_xor<4>(x, 2);
                            local_best = max(local_best, x * scale - sr[h]);
                        }
                    }
                }
                best = simd_max(local_best);
            } else if (a.style == 4) {
                const auto &s = wht4[at];
                const uint tg = lane >> 2, sub = lane & 3u, q_base = sub * 8;
                const uint nrows = end - first;
                float local_best = -INFINITY;
                for (uint sb0 = 0; sb0 < 16; sb0 += 8) {
                    const uint sb = sb0 + tg;
                    const float sc = ink_from_f16(s.sc_sk[sb]);
                    if (sc > 0.f) {
                        uint32_t k8[8];
                        #pragma unroll
                        for (uint w_i = 0; w_i < 4; ++w_i) {
                            const uint word = s.k_sk[sb][sub * 4 + w_i];
                            const uint lo = word & 0xFFFFu;
                            const uint hi = word >> 16;
                            k8[w_i * 2] = (lo & 0x000Fu)
                                | ((lo & 0x00F0u) << 4)
                                | ((lo & 0x0F00u) << 8)
                                | ((lo & 0xF000u) << 12);
                            k8[w_i * 2 + 1] = (hi & 0x000Fu)
                                | ((hi & 0x00F0u) << 4)
                                | ((hi & 0x0F00u) << 8)
                                | ((hi & 0xF000u) << 12);
                        }
                        for (uint r = 0; r < nrows; ++r) {
                            const float *sr = sink[r];
                            #pragma unroll
                            for (uint h = 0; h < 3; ++h) {
                                const uint32_t *qh8 = q8[r][h] + q_base;
                                int acc = 0;
                                #pragma unroll
                                for (uint i = 0; i < 8; ++i)
                                    acc = ink_dot4_s8(qh8[i], k8[i], acc);
                                acc += ink_subwarp_xor<4>(acc, 1);
                                acc += ink_subwarp_xor<4>(acc, 2);
                                const float x = float(acc - q8_sum8[r][h]) * q8_sc[r][h];
                                local_best = max(local_best, x * sc - sr[h]);
                            }
                        }
                    }
                }
                best = simd_max(local_best);
            } else if (a.style == 6) {
                // Exact GPU K-only KV4 page scoring over all 128 tokens in page p using v_dot4_i32_i8.
                const auto &s = kexact[at];
                const uint tg = lane >> 2, sub = lane & 3u, q_base = sub * 8;
                const uint nrows = end - first;
                float local_best = -INFINITY;
                for (uint r0 = 0; r0 < page_rows; r0 += 8) {
                    const uint tok = r0 + tg;
                    const float sc = ink_from_f16(s.sc_k[tok]);
                    if (sc > 0.f) {
                        uint32_t k8[8];
                        #pragma unroll
                        for (uint w_i = 0; w_i < 4; ++w_i) {
                            const uint word = s.k_codes[tok][sub * 4 + w_i];
                            const uint lo = word & 0xFFFFu;
                            const uint hi = word >> 16;
                            k8[w_i * 2] = (lo & 0x000Fu)
                                | ((lo & 0x00F0u) << 4)
                                | ((lo & 0x0F00u) << 8)
                                | ((lo & 0xF000u) << 12);
                            k8[w_i * 2 + 1] = (hi & 0x000Fu)
                                | ((hi & 0x00F0u) << 4)
                                | ((hi & 0x0F00u) << 8)
                                | ((hi & 0xF000u) << 12);
                        }
                        for (uint r = 0; r < nrows; ++r) {
                            const float *sr = sink[r];
                            #pragma unroll
                            for (uint h = 0; h < 3; ++h) {
                                const uint32_t *qh8 = q8[r][h] + q_base;
                                int acc = 0;
                                #pragma unroll
                                for (uint i = 0; i < 8; ++i)
                                    acc = ink_dot4_s8(qh8[i], k8[i], acc);
                                acc += ink_subwarp_xor<4>(acc, 1);
                                acc += ink_subwarp_xor<4>(acc, 2);
                                const float x = float(acc - q8_sum8[r][h]) * q8_sc[r][h];
                                local_best = max(local_best, x * sc - sr[h]);
                            }
                        }
                    }
                }
                best = simd_max(local_best);
            } else {
                for (uint r = 0; r < end - first; ++r) {
                    best = max(best, sp::quest_score(quest[at], q[r], sink[r], lane));
                }
            }
        }
        if (lane == 0) score[p] = sp::order(best);
    }
    __syncthreads();
    if (tid == 0) { prefix = 0; remaining = a.top; }
    __syncthreads();
    uint known = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (uint p = tid; p < a.far; p += 256) {
            const uint v = score[p];
            if ((v & known) == prefix) atomicAdd(hist + ((v>>shift)&255u),1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint cut = 255;
            while (hist[cut] < remaining) { remaining -= hist[cut]; --cut; }
            prefix |= cut << shift;
        }
        known |= 255u << shift;
        __syncthreads();
    }
    if (tid == 0) equal_base = 0;
    __syncthreads();
    for (uint start = 0; start < a.far; start += 256) {
        const uint p = start+tid;
        const uint v = p < a.far ? score[p] : 0;
        const bool equal = p < a.far && v == prefix;
        const uint bits = uint(ink_ballot32(equal));
        if (lane == 0) counts[wave] = __popc(bits);
        __syncthreads();
        uint rank = equal_base + __popc(bits & ((1u<<lane)-1u));
        for (uint i = 0; i < wave; ++i) rank += counts[i];
        if (p < a.far && (v > prefix || (equal && rank < remaining))) atomicOr(mask+p/32,1u<<(p%32));
        __syncthreads();
        if (tid == 0) for (uint i = 0; i < 8; ++i) equal_base += counts[i];
        __syncthreads();
    }
}
} // namespace

INK_KERNEL(k_wht_select) {
    select_pages<sp::subgroup>(arg<SparseArgs>(packed_args), A);
}

INK_KERNEL(k_wht_select_independent) {
    select_pages<1>(arg<SparseArgs>(packed_args), A);
}

namespace {
template<uint Group, uint GTile>
__device__ __forceinline__ void kexact_score_impl(SparseArgs a, float *A) {
    const auto &c = a.base.chunk;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint group_base = blockIdx.x * GTile, g = blockIdx.y;
    const uint z = blockIdx.z, z_splits = gridDim.z;
    const uint total_groups = (c.tokens + Group - 1u) / Group;
    const uint active_gt = group_base < total_groups ? min(GTile, total_groups - group_base) : 0u;
    if (active_gt == 0u) return;
    const uint first = group_base * Group;
    const uint end = min(first + active_gt * Group, c.tokens);
    const uint nrows = end - first;
    const auto *pins = reinterpret_cast<const uint *>(a.pins.value());
    const auto *kexact = reinterpret_cast<const sp::KExactPage *>(a.summary.value());

    constexpr uint MaxRows = Group * GTile;
    __shared__ uint32_t q8[MaxRows][3][32];
    __shared__ float q8_sc[MaxRows][3], sink[MaxRows][3];
    __shared__ int q8_sum8[MaxRows][3];

    // Quantize all nrows * 3 Q-heads straight from A into LDS (zero FP32 Q LDS!).
    for (uint rh = wave; rh < nrows * 3; rh += 8) {
        const uint r = rh / 3, h = rh % 3;
        const float *act_r = c.arena(A, first + r);
        const float *qh = act_r + c.attn.q_off + (g * 3 + h) * HD;
        float qv[4];
        float m = 0.f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            qv[i] = qh[lane * 4 + i];
            m = max(m, fabsf(qv[i]));
        }
        m = simd_max(m);
        const float sc = max(m / 127.0f, 1e-7f);
        const float inv = 1.0f / sc;
        uint32_t packed = 0;
        int lsum = 0;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const int v = clamp(int(rintf(qv[i] * inv)), -127, 127);
            lsum += v;
            packed |= (uint32_t(v) & 0xFFu) << (8u * i);
        }
        q8[r][h][lane] = packed;
        const int total_sum = int(simd_sum(float(lsum)));
        if (lane == 0) {
            q8_sc[r][h] = sc;
            q8_sum8[r][h] = 8 * total_sum;
            sink[r][h] = act_r[c.attn.sink_off + g * 3 + h];
        }
    }
    __syncthreads();

    const uint tg = lane >> 2, sub = lane & 3u, q_base = sub * 8;
    const uint page_step = z_splits * 8u;

    if (nrows == 1) {
        // Decode fast path: hoist all 3 Q-heads into registers (zero LDS reads in inner loop).
        auto *score = mask_for(a, group_base, g) - a.far;
        uint32_t qr0[8], qr1[8], qr2[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            qr0[i] = q8[0][0][q_base + i];
            qr1[i] = q8[0][1][q_base + i];
            qr2[i] = q8[0][2][q_base + i];
        }
        const float sc0 = q8_sc[0][0], sc1 = q8_sc[0][1], sc2 = q8_sc[0][2];
        const int sum0 = q8_sum8[0][0], sum1 = q8_sum8[0][1], sum2 = q8_sum8[0][2];
        const float sk0 = sink[0][0], sk1 = sink[0][1], sk2 = sink[0][2];

        for (uint p = z * 8u + wave; p < a.far; p += page_step) {
            const bool pinned = pins && ((pins[p / 32] >> (p % 32)) & 1u);
            float best = pinned ? sp::pin_score : -INFINITY;
            if (!pinned) {
                const auto &s = kexact[p * NKV + g];
                float local_best = -INFINITY;
                for (uint r0 = 0; r0 < page_rows; r0 += 8) {
                    const uint tok = r0 + tg;
                    const float sc = ink_from_f16(s.sc_k[tok]);
                    if (sc > 0.f) {
                        const uint4 k4 = reinterpret_cast<const uint4 *>(s.k_codes[tok])[sub];
                        const uint ws[4] = {k4.x, k4.y, k4.z, k4.w};
                        uint32_t k8[8];
                        #pragma unroll
                        for (uint w_i = 0; w_i < 4; ++w_i) {
                            const uint lo = ws[w_i] & 0xFFFFu, hi = ws[w_i] >> 16;
                            k8[w_i * 2] = (lo & 0x000Fu) | ((lo & 0x00F0u) << 4)
                                | ((lo & 0x0F00u) << 8) | ((lo & 0xF000u) << 12);
                            k8[w_i * 2 + 1] = (hi & 0x000Fu) | ((hi & 0x00F0u) << 4)
                                | ((hi & 0x0F00u) << 8) | ((hi & 0xF000u) << 12);
                        }
                        int a0 = 0, a1 = 0, a2 = 0;
                        #pragma unroll
                        for (uint i = 0; i < 8; ++i) {
                            a0 = ink_dot4_s8(qr0[i], k8[i], a0);
                            a1 = ink_dot4_s8(qr1[i], k8[i], a1);
                            a2 = ink_dot4_s8(qr2[i], k8[i], a2);
                        }
                        a0 += ink_subwarp_xor<4>(a0, 1); a0 += ink_subwarp_xor<4>(a0, 2);
                        a1 += ink_subwarp_xor<4>(a1, 1); a1 += ink_subwarp_xor<4>(a1, 2);
                        a2 += ink_subwarp_xor<4>(a2, 1); a2 += ink_subwarp_xor<4>(a2, 2);
                        float t0 = float(a0 - sum0) * sc0 * sc - sk0;
                        float t1 = float(a1 - sum1) * sc1 * sc - sk1;
                        float t2 = float(a2 - sum2) * sc2 * sc - sk2;
                        local_best = max(local_best, max(t0, max(t1, t2)));
                    }
                }
                best = simd_max(local_best);
            }
            if (lane == 0) score[p] = sp::order(best);
        }
        return;
    }

    // Prefill path: share each uint4 K-load & 4-bit unpack across all active_gt groups (up to 64 queries!).
    for (uint p = z * 8u + wave; p < a.far; p += page_step) {
        const bool pinned = pins && ((pins[p / 32] >> (p % 32)) & 1u);
        float local_best[GTile];
        #pragma unroll
        for (uint gi = 0; gi < GTile; ++gi) local_best[gi] = pinned ? sp::pin_score : -INFINITY;
        if (!pinned) {
            const auto &s = kexact[p * NKV + g];
            for (uint r0 = 0; r0 < page_rows; r0 += 8) {
                const uint tok = r0 + tg;
                const float sc = ink_from_f16(s.sc_k[tok]);
                if (sc > 0.f) {
                    const uint4 k4 = reinterpret_cast<const uint4 *>(s.k_codes[tok])[sub];
                    const uint ws[4] = {k4.x, k4.y, k4.z, k4.w};
                    uint32_t k8[8];
                    #pragma unroll
                    for (uint w_i = 0; w_i < 4; ++w_i) {
                        const uint lo = ws[w_i] & 0xFFFFu, hi = ws[w_i] >> 16;
                        k8[w_i * 2] = (lo & 0x000Fu) | ((lo & 0x00F0u) << 4)
                            | ((lo & 0x0F00u) << 8) | ((lo & 0xF000u) << 12);
                        k8[w_i * 2 + 1] = (hi & 0x000Fu) | ((hi & 0x00F0u) << 4)
                            | ((hi & 0x0F00u) << 8) | ((hi & 0xF000u) << 12);
                    }
                    for (uint gi = 0; gi < active_gt; ++gi) {
                        const uint r_beg = gi * Group;
                        const uint r_end = min(r_beg + Group, nrows);
                        float gb = local_best[gi];
                        for (uint r = r_beg; r < r_end; ++r) {
                            const float *sr = sink[r];
                            #pragma unroll
                            for (uint h = 0; h < 3; ++h) {
                                const uint32_t *qh8 = q8[r][h] + q_base;
                                int acc = 0;
                                #pragma unroll
                                for (uint i = 0; i < 8; ++i)
                                    acc = ink_dot4_s8(qh8[i], k8[i], acc);
                                acc += ink_subwarp_xor<4>(acc, 1);
                                acc += ink_subwarp_xor<4>(acc, 2);
                                const float x = float(acc - q8_sum8[r][h]) * q8_sc[r][h];
                                gb = max(gb, x * sc - sr[h]);
                            }
                        }
                        local_best[gi] = gb;
                    }
                }
            }
        }
        for (uint gi = 0; gi < active_gt; ++gi) {
            const float best = pinned ? sp::pin_score : simd_max(local_best[gi]);
            if (lane == 0) (mask_for(a, group_base + gi, g) - a.far)[p] = sp::order(best);
        }
    }
}
} // namespace

INK_KERNEL(k_wht_kexact_score) {
    kexact_score_impl<sp::subgroup, 4>(arg<SparseArgs>(packed_args), A);
}

INK_KERNEL(k_wht_kexact_score_independent) {
    kexact_score_impl<1, 1>(arg<SparseArgs>(packed_args), A);
}

INK_KERNEL(k_wht_kexact_topk) {
    const auto a = arg<SparseArgs>(packed_args);
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint group = blockIdx.x, g = blockIdx.y;
    auto *mask = mask_for(a, group, g);
    const auto *score = mask - a.far;
    __shared__ uint hist[256], prefix, remaining, equal_base, counts[8];

    for (uint i = tid; i < a.words; i += 256) mask[i] = 0;
    if (tid == 0) { prefix = 0; remaining = a.top; }
    __syncthreads();

    uint known = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (uint p = tid; p < a.far; p += 256) {
            const uint v = score[p];
            if ((v & known) == prefix) atomicAdd(hist + ((v >> shift) & 255u), 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint cut = 255;
            while (hist[cut] < remaining) { remaining -= hist[cut]; --cut; }
            prefix |= cut << shift;
        }
        known |= 255u << shift;
        __syncthreads();
    }
    if (tid == 0) equal_base = 0;
    __syncthreads();
    for (uint start = 0; start < a.far; start += 256) {
        const uint p = start + tid;
        const uint v = p < a.far ? score[p] : 0;
        const bool equal = p < a.far && v == prefix;
        const uint bits = uint(ink_ballot32(equal));
        if (lane == 0) counts[wave] = __popc(bits);
        __syncthreads();
        uint rank = equal_base + __popc(bits & ((1u << lane) - 1u));
        for (uint i = 0; i < wave; ++i) rank += counts[i];
        if (p < a.far && (v > prefix || (equal && rank < remaining))) atomicOr(mask + p / 32, 1u << (p % 32));
        __syncthreads();
        if (tid == 0) { for (uint i = 0; i < 8; ++i) equal_base += counts[i]; }
        __syncthreads();
    }
    const uint n_buckets = a.use_centroids >> 8;
    if (n_buckets > 0 && a.far >= n_buckets * 4u && tid < n_buckets) {
        const uint b0 = (tid * a.far) / n_buckets;
        const uint b1 = ((tid + 1u) * a.far) / n_buckets;
        uint best_p = b0, best_v = 0u;
        for (uint p = b0; p < b1; ++p) {
            const uint v = score[p];
            if (v > best_v) { best_v = v; best_p = p; }
        }
        if (best_v > 0u) atomicOr(mask + best_p / 32, 1u << (best_p % 32));
    }
}

#ifdef INK_WHT_TEST_REFERENCE
template<class Summary>
__device__ void fold_centroid(const SparseArgs a, float *act, uint pg, uint g, uint d, float *sync) {
    const auto &c = a.base.chunk.attn;
    const auto &s = reinterpret_cast<const Summary *>(a.summary.value())[pg*NKV+g];
    const float k = sp::centroid(s,d,false), v = sp::centroid(s,d,true);
    const float log_mass = logf(float(s.count));
    for (uint h = 3*g; h < 3*g+3; ++h) {
        const float dot = tg_sum(act[c.q_off + h*HD+d]*k,sync,d>>5,d&31,4);
        const float logit = dot + log_mass - act[c.sink_off+h];
        float *out = act + c.part_off + h*(HD+2);
        const float before = pg == 0 ? -INFINITY : out[0];
        const float mass = pg == 0 ? 0.f : out[1];
        const float old = pg == 0 ? 0.f : out[2+d];
        __syncthreads();
        const float high = max(before,logit);
        const float old_w = expf(before-high), new_w = expf(logit-high);
        if (d==0) { out[0]=high; out[1]=mass*old_w+new_w; }
        out[2+d] = old*old_w+v*new_w;
    }
}

// Oldest-to-newest page fold. The numerator stays rotated across all pages;
// including the newly appended page uses the same causal score and V decoder.
INK_KERNEL(k_wht_fold) {
    const auto a = arg<WhtArgs>(packed_args);
    const auto &c = a.chunk;
    const auto &d = c.attn;
    const auto l = layout(a.mode);
    const uint g = blockIdx.y, row = blockIdx.x, tid = threadIdx.x;
    const uint lane = tid & 31u, sg = tid >> 5, kk = lane >> 2, pp = lane & 3u;
    const uint pos = d.pos + row;
    const uint count = pos >= a.page_start ? min(a.valid_rows, pos - a.page_start + 1u) : 0u;
    if (!count) return;
    const auto sparse = arg<SparseArgs>(packed_args);
    if (sparse.style != 0) {
        const uint page = a.page_start/page_rows;
        const bool far = page < sparse.far;
        const bool exact = !far || sparse.top >= sparse.far || (sparse.top &&
            ((mask_for(sparse,row/sp::subgroup,g)[page/32] >> (page%32)) & 1u));
        // Per-dispatch read accounting by query/KV head, not memory-bus bandwidth.
        if (tid == 0 && sparse.counters.value() != 0) {
            auto *counter = reinterpret_cast<unsigned long long *>(sparse.counters.value());
            atomicAdd(counter + (exact ? (far ? 0 : 1) : 2), 1ull);
            if (exact) atomicAdd(counter + 3, (unsigned long long)count);
        }
        if (!exact) {
            if (sparse.use_centroids & 1u) {
                __shared__ float sync[4];
                if (sparse.style == 1) fold_centroid<sp::Wht2>(sparse,c.arena(A,row),page,g,tid,sync);
                else if (sparse.style == 4) fold_centroid<sp::Wht4Sub16>(sparse,c.arena(A,row),page,g,tid,sync);
                else if (sparse.style == 6) fold_centroid<sp::KExactPage>(sparse,c.arena(A,row),page,g,tid,sync);
                else fold_centroid<sp::Quest>(sparse,c.arena(A,row),page,g,tid,sync);
            }
            return;
        }
    }

    __shared__ Fold tile;
    float *act = c.arena(A, row);
    float sink[3];
    for (uint h = 0; h < 3; ++h) {
        const uint head = g * 3 + h;
        reinterpret_cast<float *>(tile.q[h])[tid] = act[d.q_off + head * HD + tid];
        sink[h] = act[d.sink_off + head];
    }
    if (tid < 3 * NREL) {
        reinterpret_cast<float *>(tile.rel)[tid] = act[d.r_off + g * 3 * NREL + tid];
    }
    __syncthreads();

    const float4 *relb = reinterpret_cast<const float4 *>(PB + d.relbias_w);
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, z[3] = {};
    float4 val[3] = {};
    for (uint j = 8 * sg; j < count; j += 32u) {
        const uint i = j + kk;
        const bool valid = i < count;
        float acc[3] = {};
        if (valid) {
            for (uint k = 0; k < HD / 16; ++k) {
                const uint at = pp * (HD / 16) + k;
                const float4 key = read4(KV, l, i, g, at * 4, false);
                for (uint h = 0; h < 3; ++h) acc[h] += dot(tile.q[h][at], key);
            }
            const uint dist = pos - a.page_start - i;
            if (dist < EXT) {
                for (uint h = 0; h < 3; ++h) acc[h] += dot(tile.rel[h][pp], relb[dist * 4 + pp]);
            }
            if (dist == 0) for (auto &x : acc) x += d.lastbias * 0.25f;
        }
        float p[3];
        for (uint h = 0; h < 3; ++h) {
            float logit = acc[h];
            logit += simd_shuffle_xor(logit, 1);
            logit += simd_shuffle_xor(logit, 2);
            logit = valid ? logit - sink[h] : -INFINITY;
            const float high = max(m[h], simd_max(logit));
            const float w = expf(m[h] - high);
            p[h] = expf(logit - high);
            z[h] = z[h] * w + simd_sum(p[h]) * 0.25f;
            val[h] = make_float4(val[h].x * w, val[h].y * w, val[h].z * w, val[h].w * w);
            m[h] = high;
        }
        for (uint k = 0; k < 8 && j + k < count; ++k) {
            const float4 v = read4(KV, l, j + k, g, lane * 4, true);
            for (uint h = 0; h < 3; ++h) {
                const float w = simd_shuffle(p[h], int(k * 4));
                val[h] = make_float4(val[h].x + v.x * w, val[h].y + v.y * w,
                                     val[h].z + v.z * w, val[h].w + v.w * w);
            }
        }
    }
    for (uint h = 0; h < 3; ++h) {
        if (lane == 0) { tile.m[sg][h] = m[h]; tile.l[sg][h] = z[h]; }
        tile.o[sg][h][lane] = val[h];
    }
    __syncthreads();
    for (uint h = 0; h < 3; ++h) {
        float *out = act + d.part_off + (g * 3 + h) * (HD + 2);
        const bool first = a.page_start == 0;
        const float old_m = first ? -INFINITY : out[0];
        const float old_n = first ? 0.0f : out[1];
        const float old_o = first ? 0.0f : out[2 + tid];
        __syncthreads();
        float high = old_m;
        for (uint s = 0; s < 4; ++s) high = max(high, tile.m[s][h]);
        const float w0 = expf(old_m - high);
        float o = old_o * w0, n = old_n * w0;
        for (uint s = 0; s < 4; ++s) {
            const float w = expf(tile.m[s][h] - high);
            n += tile.l[s][h] * w;
            o += reinterpret_cast<const float *>(tile.o[s][h])[tid] * w;
        }
        if (tid == 0) { out[0] = high; out[1] = n; }
        out[2 + tid] = o;
    }
}

INK_KERNEL(k_wht_finish) {
    const auto a = arg<WhtArgs>(packed_args);
    const auto &d = a.chunk.attn;
    const uint tid = threadIdx.x, h = blockIdx.y;
    float *act = a.chunk.arena(A, blockIdx.x);
    const float *part = act + d.part_off + h * (HD + 2);
    const float high = max(0.0f, part[0]);
    const float w = expf(part[0] - high);
    const float norm = expf(-high) + part[1] * w;
    const uint i = h * HD + tid;
    __shared__ float scratch[HD];
    pool::Wave32 wave;
    const float o = pool::transform(wave, part[2 + tid] * w / norm, tid, scratch) * pool::sign(a.visit, h / 3, tid);
    act[d.out_off + i] = o * sigm(act[d.gate_off + i]);
}
#endif

namespace {
__device__ __forceinline__ float4 unpack_kv4x4_raw(uint word) {
    return make_float4(float(int(word & 15u) - 8),
                       float(int((word >> 4) & 15u) - 8),
                       float(int((word >> 8) & 15u) - 8),
                       float(int((word >> 12) & 15u) - 8));
}

__device__ __forceinline__ void dot_kv4_raw(
    const Fold &tile, const uint *words, float scale, uint quarter, float (&acc)[3]) {
    float raw[3] = {};
#if defined(__CUDACC__)
    #pragma unroll 1
#else
    #pragma clang loop unroll(disable)
#endif
    for (uint i = 0; i < 4; ++i) {
        const uint at = quarter * 8 + i * 2;
        const uint code = words[quarter * 4 + i];
        const float4 lo = unpack_kv4x4_raw(code);
        const float4 hi = unpack_kv4x4_raw(code >> 16);
        #pragma unroll
        for (uint h = 0; h < 3; ++h) {
            raw[h] += dot(tile.q[h][at], lo);
            raw[h] += dot(tile.q[h][at + 1], hi);
        }
    }
    #pragma unroll
    for (uint h = 0; h < 3; ++h) acc[h] += raw[h] * scale;
}

__device__ __forceinline__ void dot_kv4_group(
    const Fold &tile, half *kv, pool::Layout l, uint row, uint head, uint quarter,
    float (&acc)[3]) {
    const auto *words = reinterpret_cast<const uint *>(kv) + l.word(0, 0, head, false, row);
    const float scale = ink_from_f16(scales(kv, l)[l.scale(0, 0, head, false, row)]);
    dot_kv4_raw(tile, words, scale, quarter, acc);
}

__device__ __forceinline__ float4 load_kv4_value_raw(half *kv, pool::Layout l, uint row, uint head, uint lane) {
    const auto *words = reinterpret_cast<const uint *>(kv) + l.word(0, 0, head, true, row);
    uint16_t packed;
    ink_memcpy(&packed, reinterpret_cast<const uint16_t *>(words) + lane, sizeof(packed));
    return unpack_kv4x4_raw(packed);
}

__device__ __forceinline__ float4 load_kv4_value_vonly_raw(half *kv, uint row, uint head, uint lane) {
    const auto *words = reinterpret_cast<const uint *>(kv) + (uint64_t(head) * page_rows + row) * 16u;
    uint16_t packed;
    ink_memcpy(&packed, reinterpret_cast<const uint16_t *>(words) + lane, sizeof(packed));
    return unpack_kv4x4_raw(packed);
}

// Stage Q and R once per CTA. The four wave32 accumulators persist across
// pages: four lanes per key dot, with one four-coordinate V vector per lane.
template<bool Kv4>
__device__ __forceinline__ void accumulate_page(
    const Fold &tile, const float4 *relb, half *kv, const sp::KExactPage *kexact_page,
    pool::Layout l, uint page_start,
    uint pos, uint count, uint g, uint lane, uint sg, float lastbias,
    const float (&sink)[3], float (&m)[3], float (&z)[3], float4 (&val)[3], float &page_peak) {
    const uint kk = lane >> 2, pp = lane & 3u;
    for (uint j = 8 * sg; j < count; j += 32u) {
        const uint i = j + kk;
        const bool valid = i < count;
        float acc[3] = {};
        if (valid) {
            if constexpr (Kv4) {
                if (kexact_page) {
                    dot_kv4_raw(tile, kexact_page->k_codes[i], ink_from_f16(kexact_page->sc_k[i]), pp, acc);
                } else {
                    dot_kv4_group(tile, kv, l, i, g, pp, acc);
                }
            } else for (uint k = 0; k < HD / 16; ++k) {
                const uint at = pp * (HD / 16) + k;
                const float4 key = read4(kv, l, i, g, at * 4, false);
                for (uint h = 0; h < 3; ++h) acc[h] += dot(tile.q[h][at], key);
            }
            const uint dist = pos - page_start - i;
            if (dist < EXT) {
                for (uint h = 0; h < 3; ++h) acc[h] += dot(tile.rel[h][pp], relb[dist * 4 + pp]);
            }
            if (dist == 0) for (auto &x : acc) x += lastbias * 0.25f;
        }
        float p[3];
        for (uint h = 0; h < 3; ++h) {
            float logit = acc[h];
            logit += simd_shuffle_xor(logit, 1);
            logit += simd_shuffle_xor(logit, 2);
            logit = valid ? logit - sink[h] : -INFINITY;
            const float wmax = simd_max(logit);
            page_peak = max(page_peak, wmax);
            const float high = max(m[h], wmax);
            const float w = expf(m[h] - high);
            p[h] = expf(logit - high);
            z[h] = z[h] * w + simd_sum(p[h]) * 0.25f;
            val[h] = make_float4(val[h].x * w, val[h].y * w, val[h].z * w, val[h].w * w);
            m[h] = high;
        }
        if constexpr (Kv4) {
            const auto *v_scales = kexact_page
                ? reinterpret_cast<const ink_f16 *>(reinterpret_cast<const uint8_t *>(kv) + 65536u) + g * page_rows + j
                : scales(kv, l) + l.scale(0, 0, g, true, j);
            for (uint k = 0; k < 8 && j + k < count; ++k) {
                const float4 v = kexact_page
                    ? load_kv4_value_vonly_raw(kv, j + k, g, lane)
                    : load_kv4_value_raw(kv, l, j + k, g, lane);
                const float vsc = ink_from_f16(v_scales[k]);
                #pragma unroll
                for (uint h = 0; h < 3; ++h) {
                    const float w = simd_shuffle(p[h], int(k * 4)) * vsc;
                    val[h] = make_float4(val[h].x + v.x * w, val[h].y + v.y * w,
                                         val[h].z + v.z * w, val[h].w + v.w * w);
                }
            }
        } else {
            for (uint k = 0; k < 8 && j + k < count; ++k) {
                const float4 v = read4(kv, l, j + k, g, lane * 4, true);
                for (uint h = 0; h < 3; ++h) {
                    const float w = simd_shuffle(p[h], int(k * 4));
                    val[h] = make_float4(val[h].x + v.x * w, val[h].y + v.y * w,
                                         val[h].z + v.z * w, val[h].w + v.w * w);
                }
            }
        }
    }

}

template<class Summary>
__device__ __forceinline__ void accumulate_centroid_wht4(
    const Fold &tile, const Summary &s, uint lane, const float (&sink)[3],
    float (&m)[3], float (&z)[3], float4 (&val)[3]) {
    uint16_t kw, vw;
    ink_memcpy(&kw, reinterpret_cast<const uint16_t *>(s.k_mean4) + lane, sizeof(kw));
    ink_memcpy(&vw, reinterpret_cast<const uint16_t *>(s.v_mean4) + lane, sizeof(vw));
    const float sc_k = ink_from_f16(s.sc_kmean);
    const float sc_v = ink_from_f16(s.sc_vmean);
    const float4 raw_k = unpack_kv4x4_raw(kw);
    const float4 raw_v = unpack_kv4x4_raw(vw);
    const float log_mass = s.count == page_rows ? 4.85203026f : logf(float(s.count));
    #pragma unroll
    for (uint h = 0; h < 3; ++h) {
        const float t = simd_sum(dot(tile.q[h][lane], raw_k)) * sc_k + log_mass - sink[h];
        const float high = max(m[h], t);
        const float old = expf(m[h] - high), fresh = expf(t - high);
        const float fv = fresh * sc_v;
        m[h] = high;
        z[h] = z[h] * old + fresh;
        val[h] = make_float4(val[h].x * old + raw_v.x * fv,
            val[h].y * old + raw_v.y * fv, val[h].z * old + raw_v.z * fv,
            val[h].w * old + raw_v.w * fv);
    }
}

__device__ __forceinline__ void accumulate_centroid(
    const Fold &tile, const sp::Quest &s, uint lane, const float (&sink)[3],
    float (&m)[3], float (&z)[3], float4 (&val)[3]) {
    const uint dim = 4 * lane;
    const float4 key = make_float4(sp::centroid(s, dim, false),
        sp::centroid(s, dim + 1, false), sp::centroid(s, dim + 2, false),
        sp::centroid(s, dim + 3, false));
    const float4 value = make_float4(sp::centroid(s, dim, true),
        sp::centroid(s, dim + 1, true), sp::centroid(s, dim + 2, true),
        sp::centroid(s, dim + 3, true));
    const float log_mass = s.count == page_rows ? 4.85203026f : logf(float(s.count));
    for (uint h = 0; h < 3; ++h) {
        const float t = simd_sum(dot(tile.q[h][lane], key)) + log_mass - sink[h];
        const float high = max(m[h], t);
        const float old = expf(m[h] - high), fresh = expf(t - high);
        m[h] = high;
        z[h] = z[h] * old + fresh;
        val[h] = make_float4(val[h].x * old + value.x * fresh,
            val[h].y * old + value.y * fresh, val[h].z * old + value.z * fresh,
            val[h].w * old + value.w * fresh);
    }
}

__device__ __forceinline__ void wht_output(
    float *act, const WhtArgs &a, uint h, uint tid, float m, float mass,
    float value, float *scratch) {
    const auto &d = a.chunk.attn;
    const float high = max(0.f, m), w = expf(m - high);
    const float norm = expf(-high) + mass * w;
    const uint i = h * HD + tid;
    pool::Wave32 wave;
    const float o = pool::transform(wave, value * w / norm, tid, scratch) * pool::sign(a.visit, h / 3, tid);
    act[d.out_off + i] = o * sigm(act[d.gate_off + i]);
}
__device__ __forceinline__ void resolve_range(
    float *act, const FoldArgs &f, uint h, uint tid, float m, float mass,
    float value, float *scratch) {
    const auto &a = f.sparse.base;
    float *accum = act + a.chunk.attn.part_off + h * (HD + 2);
    if (f.begin != 0) {
        const float pm = accum[0], pl = accum[1], pv = accum[2 + tid];
        // Keep the whole block's loads ahead of lane-zero's next scalar store.
        __syncthreads();
        const float high = max(pm, m);
        const float prev = pl > 0.f ? expf(pm - high) : 0.f;
        const float next = mass > 0.f ? expf(m - high) : 0.f;
        m = high;
        mass = pl * prev + mass * next;
        value = pv * prev + value * next;
    }
    if (f.emit != 0) {
        wht_output(act, a, h, tid, m, mass, value, scratch);
    } else {
        if (tid == 0) { accum[0] = m; accum[1] = mass; }
        accum[2 + tid] = value;
    }
}


template<bool Kv4, uint Group = sp::subgroup>
__device__ __forceinline__ void fold_pages(
    const FoldArgs &f, const uchar *PB, float *A, Fold &tile, float *scratch) {
    const auto &s = f.sparse;
    const auto &a = s.base;
    const auto &c = a.chunk;
    const auto &d = c.attn;
    const auto l = Kv4 ? pool::Layout{page_rows, 1, pool::Mode::KV4} : layout(a.mode);
    const uint row = blockIdx.x, g = blockIdx.y, part = blockIdx.z, tid = threadIdx.x;
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint pos = d.pos + row;
    const uint first = f.begin + part * f.page_width;
    const uint last = min(f.end, min(first + f.page_width, pos / page_rows + 1u));
    float *act = c.arena(A, row);
    float sink[3];
    for (uint h = 0; h < 3; ++h) {
        const uint head = g * 3 + h;
        reinterpret_cast<float *>(tile.q[h])[tid] = act[d.q_off + head * HD + tid];
        sink[h] = act[d.sink_off + head];
    }
    if (tid < 3 * NREL) reinterpret_cast<float *>(tile.rel)[tid] = act[d.r_off + g * 3 * NREL + tid];
    __syncthreads();

    const auto *tables = reinterpret_cast<const uint64_t *>(f.table.value());
    const auto *relb = reinterpret_cast<const float4 *>(PB + d.relbias_w);
    const auto *mask = s.style != 0 && s.top != 0 && s.top < s.far ? mask_for(s, row / Group, g) : nullptr;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, z[3] = {};
    float4 val[3] = {};
    for (uint page = first; page < last; ++page) {
        const uint start = page * page_rows;
        const uint count = min(page_rows, pos - start + 1u);
        const bool far = s.style != 0 && page < s.far;
        const bool exact = !far || s.top >= s.far || (mask && ((mask[page / 32] >> (page % 32)) & 1u));
        if (exact) {
            const uint64_t raw_ptr = tables[page - f.begin];
            const bool v_only = (raw_ptr & 1ull) != 0ull;
            auto *kv = reinterpret_cast<half *>(raw_ptr & ~1ull);
            const sp::KExactPage *kexact_page =
                (Kv4 && v_only && s.style == 6)
                    ? reinterpret_cast<const sp::KExactPage *>(s.summary.value()) + page * NKV + g
                    : nullptr;
            float page_peak = -INFINITY;
            accumulate_page<Kv4>(tile, relb, kv, kexact_page, l, start, pos, count, g, lane, sg, d.lastbias, sink, m, z, val, page_peak);
            if (s.top >= s.far && s.counters.value() != 0 && page < s.far && lane == 0 && page_peak > -1e20f) {
                atomicMax(reinterpret_cast<uint *>(s.counters.value()) + page, sp::order(page_peak));
            }
        } else if ((s.use_centroids & 1u) && sg == page % 4) {
            // All three grouped query heads use the same selected/centroid decision.
            if (s.style == 1) {
                const auto *summary = reinterpret_cast<const sp::Wht2 *>(s.summary.value());
                accumulate_centroid_wht4(tile, summary[page*NKV+g], lane, sink, m, z, val);
            } else if (s.style == 4) {
                const auto *summary = reinterpret_cast<const sp::Wht4Sub16 *>(s.summary.value());
                accumulate_centroid_wht4(tile, summary[page*NKV+g], lane, sink, m, z, val);
            } else if (s.style == 6) {
                const auto *summary = reinterpret_cast<const sp::KExactPage *>(s.summary.value());
                accumulate_centroid_wht4(tile, summary[page*NKV+g], lane, sink, m, z, val);
            } else {
                const auto *summary = reinterpret_cast<const sp::Quest *>(s.summary.value());
                accumulate_centroid(tile, summary[page*NKV+g], lane, sink, m, z, val);
            }
        }
    }
    for (uint h = 0; h < 3; ++h) {
        if (lane == 0) { tile.m[sg][h] = m[h]; tile.l[sg][h] = z[h]; }
        tile.o[sg][h][lane] = val[h];
    }
    __syncthreads();
    for (uint h = 0; h < 3; ++h) {
        float m_all = -INFINITY, mass = 0.f, value = 0.f;
        for (uint w = 0; w < 4; ++w) m_all = max(m_all, tile.m[w][h]);
        for (uint w = 0; w < 4; ++w) if (tile.l[w][h] != 0.f) {
            const float n = expf(tile.m[w][h] - m_all);
            mass += n * tile.l[w][h];
            value += n * reinterpret_cast<const float *>(tile.o[w][h])[tid];
        }
        const uint head = g * 3 + h;
        if (f.tiles == 1) {
            resolve_range(act, f, head, tid, m_all, mass, value, scratch);
        } else {
            // The split applies to B=1 only. Entries are independent stores in
            // [tile][head][m, mass, rotated V], reused by the next Full visit.
            float *out = reinterpret_cast<float *>(f.partial.value()) + (size_t(part) * NH + head) * (HD + 2);
            if (tid == 0) { out[0] = m_all; out[1] = mass; }
            out[2 + tid] = value;
        }
    }
}

} // namespace

INK_KERNEL(k_wht_fold_pages) {
    __shared__ Fold tile;
    __shared__ float scratch[HD];
    fold_pages<false>(arg<FoldArgs>(packed_args), PB, A, tile, scratch);
}

INK_KERNEL(k_wht_fold_pages_kv4) {
    __shared__ Fold tile;
    __shared__ float scratch[HD];
    fold_pages<true>(arg<FoldArgs>(packed_args), PB, A, tile, scratch);
}

INK_KERNEL(k_wht_fold_pages_kv4_independent) {
    __shared__ Fold tile;
    __shared__ float scratch[HD];
    fold_pages<true, 1>(arg<FoldArgs>(packed_args), PB, A, tile, scratch);
}

INK_KERNEL(k_wht_merge_pages) {
    const auto f = arg<FoldArgs>(packed_args);
    const auto &a = f.sparse.base;
    const uint tid = threadIdx.x, h = blockIdx.y;
    float *act = a.chunk.arena(A, 0);
    const float *p = reinterpret_cast<const float *>(f.partial.value()) + h * (HD + 2);
    float high = -INFINITY, mass = 0.f, value = 0.f;
    for (uint t = 0; t < f.tiles; ++t) high = max(high, p[t * NH * (HD + 2)]);
    for (uint t = 0; t < f.tiles; ++t, p += NH * (HD + 2)) if (p[1] != 0.f) {
        const float w = expf(p[0] - high);
        mass += w * p[1];
        value += w * p[2 + tid];
    }
    __shared__ float scratch[HD];
    resolve_range(act, f, h, tid, high, mass, value, scratch);
}

// Stage one of the exact-recent hybrid, launched before WhtQuery: fold the eight native
// paged splits into the external [row][head][HD+2] buffer. Values stay in the original V
// basis; sink and gate are applied later, once, by the finish pass.
INK_KERNEL(k_wht_recent_save) {
    const auto a = arg<RecentArgs>(packed_args);
    const uint h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const float *part = a.chunk.arena(A, row) + a.chunk.attn.part_off + (h * PAGED_SPLITS) * (HD + 2);
    float *out = reinterpret_cast<float *>(a.recent.value()) + (row * NH + h) * (HD + 2);
    float m = -INFINITY, mass = 0.f, v = 0.f;
    for (uint s = 0; s < PAGED_SPLITS; ++s) {
        const float *p = part + s * (HD + 2);
        if (p[0] == -INFINITY) continue;
        if (m == -INFINITY) {
            m = p[0]; mass = p[1]; v = p[2 + tid];
            continue;
        }
        const float high = max(m, p[0]);
        const float old = expf(m - high), fresh = expf(p[0] - high);
        m = high;
        mass = mass * old + p[1] * fresh;
        v = v * old + p[2 + tid] * fresh;
    }
    if (tid == 0) { out[0] = m; out[1] = mass; }
    out[2 + tid] = v;
}

// Stage two, after the far folds packed {m, mass, rotated V} per head into A.part_off:
// undo the rotation and seasoning once, merge with the saved recent state, then apply
// the zero-logit sink and output gate once. Far pages always exist in this mode.
INK_KERNEL(k_wht_recent_finish) {
    const auto a = arg<RecentArgs>(packed_args);
    const auto &d = a.chunk.attn;
    const uint h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    float *act = a.chunk.arena(A, row);
    const float *saved = reinterpret_cast<const float *>(a.recent.value())
        + (row * NH + h) * (HD + 2);
    float m = saved[0], mass = saved[1], v = saved[2 + tid];
    const float *far = act + d.part_off + h * (HD + 2);
    __shared__ float scratch[HD];
    pool::Wave32 wave;
    const float unrotated = pool::transform(wave, far[2 + tid], tid, scratch)
        * pool::sign(a.visit, h / 3, tid);
    const float merged = max(m, far[0]);
    const float old = expf(m - merged), fresh = expf(far[0] - merged);
    mass = mass * old + far[1] * fresh;
    v = v * old + unrotated * fresh;
    const float high = max(0.f, merged), w = expf(merged - high);
    const float norm = expf(-high) + mass * w;
    const uint i = h * HD + tid;
    act[d.out_off + i] = v * w / norm * sigm(act[d.gate_off + i]);
}

namespace {
struct FetchArgs {
    SparseArgs sparse;
    WideWords target;
    uint words;
};
static_assert(sizeof(FetchArgs) == 796 && alignof(FetchArgs) == 4);
} // namespace

// Fold masks remain per query group/KV head; only the requested cold payloads
// are unioned. One readback for this visit, before any backing transfer.
// Group = 1 unions each row's exact mask, so a per-row trial transfers exactly the
// pages some row asked for: no padded bits, no page beyond the caller's far cutoff.
namespace {
template<uint Group>
__device__ __forceinline__ void fetch_union(FetchArgs f) {
    const uint word = blockIdx.x * blockDim.x + threadIdx.x;
    if (word >= f.words) return;
    const auto &s = f.sparse;
    const uint groups = (s.base.chunk.tokens + Group - 1) / Group;
    uint bits = 0;
    for (uint q = 0; q < groups; ++q)
        for (uint g = 0; g < NKV; ++g) bits |= mask_for(s, q, g)[word];
    reinterpret_cast<uint *>(f.target.value())[word] = bits;
}
} // namespace

INK_KERNEL(k_wht_fetch_union) {
    fetch_union<sp::subgroup>(arg<FetchArgs>(packed_args));
}

INK_KERNEL(k_wht_fetch_union_independent) {
    fetch_union<1>(arg<FetchArgs>(packed_args));
}

// ============================================================================
// Lightning Indexer (DeepSeek-V3.2-style learned sparse page selector)
// ============================================================================
namespace {
constexpr uint IDX_MAX_HEADS = 8;
constexpr uint IDX_MAX_DIM = 128;

struct IndexerProjKArgs {
    WideWords weights;
    WideWords keys;
    uint arena_base;
    uint arena_stride;
    uint xk_off;
    uint start_pos;
    uint rows;
    uint wk_off;
    uint knorm_w_off;
    uint knorm_b_off;
    uint head_dim;
};
static_assert(sizeof(IndexerProjKArgs) == 52 && alignof(IndexerProjKArgs) == 4);

struct TapPackHkArgs {
    WideWords out_f16;
    uint arena_base;
    uint arena_stride;
    uint xk_off;
    uint rows;
};
static_assert(sizeof(TapPackHkArgs) == 24 && alignof(TapPackHkArgs) == 4);

struct IndexerScoreArgs {
    SparseArgs sparse;
    WideWords weights;
    WideWords keys;
    WideWords q_buf;
    uint wq_off;
    uint w_head_off;
    uint xq_off;
    uint shape; // (num_heads << 16) | head_dim
};
static_assert(sizeof(IndexerScoreArgs) == 824 && alignof(IndexerScoreArgs) == 4);

constexpr uint IDX_Q_REC_WORDS = IDX_MAX_HEADS * (IDX_MAX_DIM / 4u) + IDX_MAX_HEADS; // 264 u32s

__device__ __forceinline__ float idx_bf16(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16u);
}

template<uint Group>
__device__ __forceinline__ void indexer_score_impl(IndexerScoreArgs ia, const float *A) {
    (void)A;
    const auto &a = ia.sparse;
    const auto &c = a.base.chunk;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint group = blockIdx.x, by = blockIdx.y;
    const uint first = group * Group;
    const uint end = min(first + Group, c.tokens);
    const uint nrows = end - first;
    if (nrows == 0) return;

    const uint num_heads = ia.shape >> 16u;
    const uint head_dim = ia.shape & 0xFFFFu;
    const uint dim_words = head_dim >> 2u;   // 16 (d=64) or 32 (d=128)
    const uint key_words = dim_words + 1u;   // 17 (d=64) or 33 (d=128)

    const auto *keys_u32 = reinterpret_cast<const uint32_t *>(ia.keys.value());
    const auto *qbuf_u32 = reinterpret_cast<const uint32_t *>(ia.q_buf.value());
    const auto *pins = reinterpret_cast<const uint *>(a.pins.value());
    auto *score = mask_for(a, group, 0) - a.far;

    __shared__ uint32_t q8[Group][IDX_MAX_HEADS][IDX_MAX_DIM / 4];
    __shared__ float w_sc[Group][IDX_MAX_HEADS];

    // 1. Load precomputed quantized q_I and scaled w_head for this query group from q_buf.
    for (uint r = 0; r < nrows; ++r) {
        const uint32_t *rec = qbuf_u32 + size_t(first + r) * IDX_Q_REC_WORDS;
        for (uint i = tid; i < IDX_MAX_HEADS * (IDX_MAX_DIM / 4u); i += 256) {
            const uint h = i >> 5u;
            const uint w = i & 31u;
            q8[r][h][w] = rec[i];
        }
        if (tid < IDX_MAX_HEADS) {
            w_sc[r][tid] = __uint_as_float(rec[IDX_MAX_HEADS * (IDX_MAX_DIM / 4u) + tid]);
        }
    }
    __syncthreads();

    // 2. Score far pages in parallel across (blockIdx.y, wave).
    //    Each wave owns 1 page (128 tokens = 4 iters x 32 lanes).
    const uint page_stride = gridDim.y * 8u;
    for (uint p = by * 8u + wave; p < a.far; p += page_stride) {
        if (pins && ((pins[p / 32] >> (p % 32)) & 1u)) {
            if (lane == 0) score[p] = 0xFFFFFFFFu;
            continue;
        }
        float page_best = -INFINITY;
        const uint base_tok = p * page_rows;
        for (uint it = 0; it < 4; ++it) {
            const uint tok = base_tok + it * 32u + lane;
            const uint32_t *rec = keys_u32 + size_t(tok) * key_words;
            uint32_t kw[IDX_MAX_DIM / 4];
            for (uint i = 0; i < dim_words; ++i) kw[i] = rec[i];
            const float k_sc = __uint_as_float(rec[dim_words]);

            for (uint r = 0; r < nrows; ++r) {
                float s = 0.f;
                for (uint h = 0; h < num_heads; ++h) {
                    int acc = 0;
                    for (uint i = 0; i < dim_words; ++i) acc = ink_dot4_s8(q8[r][h][i], kw[i], acc);
                    if (acc > 0) s += w_sc[r][h] * (float(acc) * k_sc);
                }
                page_best = max(page_best, s);
            }
        }
        page_best = simd_max(page_best);
        if (lane == 0) score[p] = sp::order(page_best);
    }
}
} // namespace

// Pack pre-attention normed h_k = xin[1] from strided f32 arena into contiguous f16 [rows, E].
// Grid: ((E + 255) / 256, rows, 1), Block: 256.
INK_KERNEL(k_tap_pack_hk_f16) {
    const auto a = arg<TapPackHkArgs>(packed_args);
    const uint d = blockIdx.x * 256u + threadIdx.x;
    const uint r = blockIdx.y;
    if (r >= a.rows || d >= E) return;
    const float *row_a = A + (a.arena_base - r * a.arena_stride) + a.xk_off;
    auto *dst = reinterpret_cast<uint16_t *>(a.out_f16.value());
    dst[size_t(r) * E + d] = __half_as_ushort(__float2half_rn(row_a[d]));
}

// Project and store int8 k_I = quant_i8(LayerNorm(W_k @ xin[1])) for `rows` tokens.
// Grid: (rows, 1, 1), Block: 256.
INK_KERNEL(k_indexer_proj_k) {
    const auto a = arg<IndexerProjKArgs>(packed_args);
    const uint r = blockIdx.x;
    if (r >= a.rows) return;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint head_dim = a.head_dim;
    const uint dim_words = head_dim >> 2u;
    const uint key_words = dim_words + 1u;

    const auto *w_base = reinterpret_cast<const uint8_t *>(a.weights.value());
    const auto *wk = reinterpret_cast<const uint16_t *>(w_base + a.wk_off);
    const auto *ln_w = reinterpret_cast<const float *>(w_base + a.knorm_w_off);
    const auto *ln_b = reinterpret_cast<const float *>(w_base + a.knorm_b_off);
    auto *keys_u32 = reinterpret_cast<uint32_t *>(a.keys.value());

    __shared__ float hk[E];
    __shared__ float k_raw[IDX_MAX_DIM];

    const float *row_a = A + (a.arena_base - r * a.arena_stride) + a.xk_off;
    for (uint i = tid; i < E; i += 256) hk[i] = row_a[i];
    __syncthreads();

    for (uint o = wave; o < head_dim; o += 8) {
        const uint16_t *wrow = wk + size_t(o) * E;
        float acc = 0.f;
        for (uint d = lane; d < E; d += 32) acc += idx_bf16(wrow[d]) * hk[d];
        acc = simd_sum(acc);
        if (lane == 0) k_raw[o] = acc;
    }
    __syncthreads();

    // Wave 0 computes exact LayerNorm(head_dim) + symmetric per-token int8 quantization
    if (wave == 0) {
        uint32_t *dst = keys_u32 + size_t(a.start_pos + r) * key_words;
        if (head_dim == 128u) {
            const float x0 = k_raw[lane * 4 + 0];
            const float x1 = k_raw[lane * 4 + 1];
            const float x2 = k_raw[lane * 4 + 2];
            const float x3 = k_raw[lane * 4 + 3];
            const float mean = simd_sum(x0 + x1 + x2 + x3) * (1.0f / 128.0f);
            const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
            const float var = simd_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * (1.0f / 128.0f);
            const float inv_std = rsqrtf(var + 1e-5f);
            const float y0 = d0 * inv_std * ln_w[lane * 4 + 0] + ln_b[lane * 4 + 0];
            const float y1 = d1 * inv_std * ln_w[lane * 4 + 1] + ln_b[lane * 4 + 1];
            const float y2 = d2 * inv_std * ln_w[lane * 4 + 2] + ln_b[lane * 4 + 2];
            const float y3 = d3 * inv_std * ln_w[lane * 4 + 3] + ln_b[lane * 4 + 3];

            const float amax = simd_max(max(max(fabsf(y0), fabsf(y1)), max(fabsf(y2), fabsf(y3))));
            const float sc = max(amax / 127.0f, 1e-7f);
            const float inv = 1.0f / sc;
            const int i0 = clamp(int(rintf(y0 * inv)), -127, 127);
            const int i1 = clamp(int(rintf(y1 * inv)), -127, 127);
            const int i2 = clamp(int(rintf(y2 * inv)), -127, 127);
            const int i3 = clamp(int(rintf(y3 * inv)), -127, 127);
            dst[lane] = (uint32_t(i0) & 0xFFu)
                | ((uint32_t(i1) & 0xFFu) << 8u)
                | ((uint32_t(i2) & 0xFFu) << 16u)
                | ((uint32_t(i3) & 0xFFu) << 24u);
            if (lane == 0) dst[32] = __float_as_uint(sc);
        } else {
            const float x0 = k_raw[lane * 2];
            const float x1 = k_raw[lane * 2 + 1];
            const float mean = simd_sum(x0 + x1) * (1.0f / 64.0f);
            const float d0 = x0 - mean;
            const float d1 = x1 - mean;
            const float var = simd_sum(d0 * d0 + d1 * d1) * (1.0f / 64.0f);
            const float inv_std = rsqrtf(var + 1e-5f);
            const float y0 = d0 * inv_std * ln_w[lane * 2] + ln_b[lane * 2];
            const float y1 = d1 * inv_std * ln_w[lane * 2 + 1] + ln_b[lane * 2 + 1];

            const float amax = simd_max(max(fabsf(y0), fabsf(y1)));
            const float sc = max(amax / 127.0f, 1e-7f);
            const float inv = 1.0f / sc;
            const int i0 = clamp(int(rintf(y0 * inv)), -127, 127);
            const int i1 = clamp(int(rintf(y1 * inv)), -127, 127);
            const int n0 = ink_subwarp_xor<4>(i0, 1);
            const int n1 = ink_subwarp_xor<4>(i1, 1);

            if ((lane & 1u) == 0) {
                dst[lane >> 1] = (uint32_t(i0) & 0xFFu)
                    | ((uint32_t(i1) & 0xFFu) << 8u)
                    | ((uint32_t(n0) & 0xFFu) << 16u)
                    | ((uint32_t(n1) & 0xFFu) << 24u);
            }
            if (lane == 0) dst[16] = __float_as_uint(sc);
        }
    }
}

// Project and quantize q_I (H_I x d_I int8) + w_head (H_I f32) ONCE per query row into q_buf.
// Grid: (rows, 1, 1), Block: 256.
INK_KERNEL(k_indexer_proj_q) {
    const auto ia = arg<IndexerScoreArgs>(packed_args);
    const auto &c = ia.sparse.base.chunk;
    const uint r = blockIdx.x;
    if (r >= c.tokens) return;
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint num_heads = ia.shape >> 16u;
    const uint head_dim = ia.shape & 0xFFFFu;
    const float inv_sqrt_d = rsqrtf(float(head_dim));

    const auto *w_base = reinterpret_cast<const uint8_t *>(ia.weights.value());
    const auto *wq = reinterpret_cast<const uint16_t *>(w_base + ia.wq_off);
    const auto *wh = reinterpret_cast<const uint16_t *>(w_base + ia.w_head_off);
    auto *rec = reinterpret_cast<uint32_t *>(ia.q_buf.value()) + size_t(r) * IDX_Q_REC_WORDS;

    __shared__ float hq[E];
    __shared__ float q_tmp[IDX_MAX_HEADS * IDX_MAX_DIM];
    __shared__ float w_h[IDX_MAX_HEADS];

    const float *row_a = A + (c.arena_base - r * c.arena_stride) + ia.xq_off;
    for (uint i = tid; i < E; i += 256) hq[i] = row_a[i];
    __syncthreads();

    const uint q_outs = num_heads * head_dim;
    for (uint o = wave; o < q_outs; o += 8) {
        const uint16_t *wrow = wq + size_t(o) * E;
        float acc = 0.f;
        for (uint d = lane; d < E; d += 32) acc += idx_bf16(wrow[d]) * hq[d];
        acc = simd_sum(acc);
        if (lane == 0) q_tmp[o] = acc;
    }
    if (wave < num_heads) {
        const uint16_t *wrow = wh + size_t(wave) * E;
        float acc = 0.f;
        for (uint d = lane; d < E; d += 32) acc += idx_bf16(wrow[d]) * hq[d];
        acc = simd_sum(acc);
        if (lane == 0) w_h[wave] = acc;
    }
    __syncthreads();

    if (wave < num_heads) {
        const float *qh = q_tmp + wave * head_dim;
        uint32_t *dst_q = rec + wave * (IDX_MAX_DIM / 4u);
        if (head_dim == 128u) {
            const float v0 = qh[lane * 4 + 0];
            const float v1 = qh[lane * 4 + 1];
            const float v2 = qh[lane * 4 + 2];
            const float v3 = qh[lane * 4 + 3];
            float amax = max(max(fabsf(v0), fabsf(v1)), max(fabsf(v2), fabsf(v3)));
            amax = simd_max(amax);
            const float sc = max(amax / 127.0f, 1e-7f);
            const float inv = 1.0f / sc;
            const int i0 = clamp(int(rintf(v0 * inv)), -127, 127);
            const int i1 = clamp(int(rintf(v1 * inv)), -127, 127);
            const int i2 = clamp(int(rintf(v2 * inv)), -127, 127);
            const int i3 = clamp(int(rintf(v3 * inv)), -127, 127);
            dst_q[lane] = (uint32_t(i0) & 0xFFu)
                | ((uint32_t(i1) & 0xFFu) << 8u)
                | ((uint32_t(i2) & 0xFFu) << 16u)
                | ((uint32_t(i3) & 0xFFu) << 24u);
            if (lane == 0) {
                rec[IDX_MAX_HEADS * (IDX_MAX_DIM / 4u) + wave] = __float_as_uint(w_h[wave] * sc * inv_sqrt_d);
            }
        } else {
            const float v0 = qh[lane * 2];
            const float v1 = qh[lane * 2 + 1];
            float amax = max(fabsf(v0), fabsf(v1));
            amax = simd_max(amax);
            const float sc = max(amax / 127.0f, 1e-7f);
            const float inv = 1.0f / sc;
            const int i0 = clamp(int(rintf(v0 * inv)), -127, 127);
            const int i1 = clamp(int(rintf(v1 * inv)), -127, 127);
            const int n0 = ink_subwarp_xor<4>(i0, 1);
            const int n1 = ink_subwarp_xor<4>(i1, 1);
            if ((lane & 1u) == 0) {
                dst_q[lane >> 1] = (uint32_t(i0) & 0xFFu)
                    | ((uint32_t(i1) & 0xFFu) << 8u)
                    | ((uint32_t(n0) & 0xFFu) << 16u)
                    | ((uint32_t(n1) & 0xFFu) << 24u);
            }
            if (lane == 0) {
                rec[IDX_MAX_HEADS * (IDX_MAX_DIM / 4u) + wave] = __float_as_uint(w_h[wave] * sc * inv_sqrt_d);
            }
        }
    }
}

INK_KERNEL(k_indexer_score) {
    indexer_score_impl<sp::subgroup>(arg<IndexerScoreArgs>(packed_args), A);
}

INK_KERNEL(k_indexer_score_independent) {
    indexer_score_impl<1>(arg<IndexerScoreArgs>(packed_args), A);
}

// 4-pass radix top-K over score[0..a.far] written by k_indexer_score, broadcast
// to all NKV=8 masks for this query group. Grid: (groups, 1, 1), Block: 256.
INK_KERNEL(k_indexer_topk) {
    const auto a = arg<SparseArgs>(packed_args);
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint group = blockIdx.x;
    auto *mask0 = mask_for(a, group, 0);
    const auto *score = mask0 - a.far;

    __shared__ uint hist[256], prefix, remaining, equal_base;
    __shared__ uint counts[8];

    for (uint i = tid; i < a.words; i += 256) mask0[i] = 0;
    if (tid == 0) {
        prefix = 0;
        remaining = a.top;
    }
    __syncthreads();

    uint known = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (uint p = tid; p < a.far; p += 256) {
            const uint v = score[p];
            if ((v & known) == prefix) atomicAdd(hist + ((v >> shift) & 255u), 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint cut = 255;
            while (hist[cut] < remaining) {
                remaining -= hist[cut];
                --cut;
            }
            prefix |= cut << shift;
        }
        known |= 255u << shift;
        __syncthreads();
    }
    if (tid == 0) equal_base = 0;
    __syncthreads();
    for (uint start = 0; start < a.far; start += 256) {
        const uint p = start + tid;
        const uint v = p < a.far ? score[p] : 0;
        const bool equal = p < a.far && v == prefix;
        const uint bits = uint(ink_ballot32(equal));
        if (lane == 0) counts[wave] = __popc(bits);
        __syncthreads();
        uint rank = equal_base + __popc(bits & ((1u << lane) - 1u));
        for (uint i = 0; i < wave; ++i) rank += counts[i];
        if (p < a.far && (v > prefix || (equal && rank < remaining)))
            atomicOr(mask0 + p / 32, 1u << (p % 32));
        __syncthreads();
        if (tid == 0) for (uint i = 0; i < 8; ++i) equal_base += counts[i];
        __syncthreads();
    }
    // Broadcast the shared MQA mask to all other KV heads g = 1..NKV-1
    for (uint g = 1; g < NKV; ++g) {
        auto *mg = mask_for(a, group, g);
        for (uint i = tid; i < a.words; i += 256) mg[i] = mask0[i];
    }
}

// Same 4-pass radix top-K over score[0..a.far], OR'd into existing per-head WHT masks
// (Hybrid mode: WHT per-head lexical top-K unioned with Lightning Indexer semantic top-K).
INK_KERNEL(k_indexer_topk_union) {
    const auto a = arg<SparseArgs>(packed_args);
    const uint tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint group = blockIdx.x;
    const auto *score = mask_for(a, group, 0) - a.far;

    __shared__ uint hist[256], prefix, remaining, equal_base;
    __shared__ uint counts[8];

    if (tid == 0) {
        prefix = 0;
        remaining = a.top;
    }
    __syncthreads();

    uint known = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (uint p = tid; p < a.far; p += 256) {
            const uint v = score[p];
            if ((v & known) == prefix) atomicAdd(hist + ((v >> shift) & 255u), 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint cut = 255;
            while (hist[cut] < remaining) {
                remaining -= hist[cut];
                --cut;
            }
            prefix |= cut << shift;
        }
        known |= 255u << shift;
        __syncthreads();
    }
    if (tid == 0) equal_base = 0;
    __syncthreads();
    for (uint start = 0; start < a.far; start += 256) {
        const uint p = start + tid;
        const uint v = p < a.far ? score[p] : 0;
        const bool equal = p < a.far && v == prefix;
        const uint bits = uint(ink_ballot32(equal));
        if (lane == 0) counts[wave] = __popc(bits);
        __syncthreads();
        uint rank = equal_base + __popc(bits & ((1u << lane) - 1u));
        for (uint i = 0; i < wave; ++i) rank += counts[i];
        if (p < a.far && (v > prefix || (equal && rank < remaining))) {
            const uint word = p / 32;
            const uint bit = 1u << (p % 32);
            for (uint g = 0; g < NKV; ++g) atomicOr(mask_for(a, group, g) + word, bit);
        }
        __syncthreads();
        if (tid == 0) for (uint i = 0; i < 8; ++i) equal_base += counts[i];
        __syncthreads();
    }
}

namespace {
struct CrossPassArgs {
    SparseArgs sparse;
    WideWords votes;
    uint mode;      // 0 = reset & record (slot 5), 1 = pin-if-hot + accumulate, 2 = pin-if-hot only (slot 23)
    uint min_votes; // consensus threshold across earlier passes (e.g. 6)
    uint groups;    // number of query groups (1..8 during decode/verify)
    uint _pad;
};
static_assert(sizeof(CrossPassArgs) == 808 && alignof(CrossPassArgs) == 4);
} // namespace

// Cross-pass consensus page pinning across Inkling 2 Mini's 3-pass loop (decode/verify only).
// Grid: (far.div_ceil(256), 1, 1), Block: 256.
INK_KERNEL(k_wht_cross_pass) {
    const auto ca = arg<CrossPassArgs>(packed_args);
    const auto &a = ca.sparse;
    const uint p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= a.far) return;

    auto *votes = reinterpret_cast<uint *>(ca.votes.value());
    const uint word = p / 32;
    const uint bit = 1u << (p % 32);

    // Count how many KV heads selected page `p` in group 0 of this visit.
    uint selected_heads = 0;
    for (uint g = 0; g < NKV; ++g) {
        if (mask_for(a, 0, g)[word] & bit) ++selected_heads;
    }

    if (ca.mode == 0) {
        votes[p] = selected_heads;
        return;
    }

    const uint prev = votes[p];
    if (prev >= ca.min_votes) {
        for (uint q = 0; q < ca.groups; ++q) {
            for (uint g = 0; g < NKV; ++g) {
                atomicOr(mask_for(a, q, g) + word, bit);
            }
        }
    }
    if (ca.mode == 1) {
        votes[p] = prev + selected_heads;
    }
}

namespace {
struct OrMaskArgs {
    SparseArgs sparse;
    WideWords extra_mask; // [NKV * mask_words] u32 bitmask from Salsa CPU oracle
    uint mask_words;
    uint groups;
};
static_assert(sizeof(OrMaskArgs) == 800 && alignof(OrMaskArgs) == 4);
} // namespace

// OR a per-KV-head bitmask `[NKV * mask_words]` into `mask_for(a, group, g)`.
// Grid: (mask_words.div_ceil(128), NKV, 1), Block: 128.
INK_KERNEL(k_wht_or_mask) {
    const auto oa = arg<OrMaskArgs>(packed_args);
    const uint word = blockIdx.x * blockDim.x + threadIdx.x;
    const uint g = blockIdx.y;
    if (word >= oa.mask_words || g >= NKV) return;
    const uint bits = reinterpret_cast<const uint *>(oa.extra_mask.value())[size_t(g) * oa.mask_words + word];
    if (bits == 0) return;
    for (uint q = 0; q < oa.groups; ++q) {
        mask_for(oa.sparse, q, g)[word] |= bits;
    }
}

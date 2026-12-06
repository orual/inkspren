#include "decode_common.h"
#include "routed_q4_layout.h"
#include "routed_q4_scratch.h"

namespace {
using namespace ink_routed_gu;
using namespace ink_routed_q4;
using ink_quant::block_q4_K;

constexpr uint columns = 16, groups_per_block = 8, groups_per_row = E / 32;
static_assert(groups_per_block * columns == 128);

__device__ __forceinline__ uint expert_of(float *arena, MoeBatchArgs batch, uint assignment) {
    const float id = batch.arena(arena, assignment / TOPK)[batch.moe.sel_off + assignment % TOPK];
    return id >= 0 && id < NEXP ? uint(id) : NEXP;
}

__device__ __forceinline__ I32x2 fragment(const block_q4_K &w, uint group, uint octet) {
    return {int32_t(nibble_word(w.qs, group, 2 * octet)),
            int32_t(nibble_word(w.qs, group, 2 * octet + 1))};
}

__device__ __forceinline__ void q3k_scales(const uchar *raw, int8_t (&sc)[16]) {
    const uint32_t s0 = le32(raw + 96u), s1 = le32(raw + 100u), s2 = le32(raw + 104u);
    const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    aux[0] = (s0 & km2) | (((s2 >> 0u) & km1) << 4u);
    aux[1] = (s1 & km2) | (((s2 >> 2u) & km1) << 4u);
    aux[2] = ((s0 >> 4u) & km2) | (((s2 >> 4u) & km1) << 4u);
    aux[3] = ((s1 >> 4u) & km2) | (((s2 >> 6u) & km1) << 4u);
    const uchar *u = reinterpret_cast<const uchar *>(aux);
    #pragma unroll
    for (uint i = 0; i < 16; ++i) sc[i] = int8_t(int(u[i]) - 32);
}

__device__ __forceinline__ void q3k_unpack_pair(
    uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
    uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3,
    uint g, uint shift, WmmaS8Frag &a0, WmmaS8Frag &a1) {
    const uint32_t m0 = ((~h0 >> g) & 0x01010101u) * 0xFCu;
    const uint32_t m1 = ((~h1 >> g) & 0x01010101u) * 0xFCu;
    const uint32_t m2 = ((~h2 >> g) & 0x01010101u) * 0xFCu;
    const uint32_t m3 = ((~h3 >> g) & 0x01010101u) * 0xFCu;
    a0 = ink_wmma_prep_s8(I32x2{
        int32_t(((q0 >> shift) & 0x03030303u) | m0),
        int32_t(((q1 >> shift) & 0x03030303u) | m1)});
    a1 = ink_wmma_prep_s8(I32x2{
        int32_t(((q2 >> shift) & 0x03030303u) | m2),
        int32_t(((q3 >> shift) & 0x03030303u) | m3)});
}

template <uint NT>
__device__ __forceinline__ void q3k_matrix_multi(const uchar *weights, float *arena,
    const ActivationGroup *q8, const uint *permutation, Tile tile, MoeBatchArgs batch,
    const HotWeights &hot, ActivationGroup (&staged)[4][4][columns]) {
    const uint tid = threadIdx.x;
    const uint lane = tid & 31u, column = lane & 15u, plane = lane >> 4;
    const uint channel = (blockIdx.x * 4u + (tid >> 5)) * columns;
    const auto &m = batch.moe;
    const uint ff = m.gu_expert_bytes / (2u * m.gu_row_bytes);
    const ulong base = (ulong(m.gu_hi) << 32 | m.gu_lo) + ulong(tile.expert) * m.gu_expert_bytes;
    const auto *expert = hot.expert(weights + base, tile.expert, m.gu_expert_bytes, hot.gu_lo, hot.gu_hi);
    const uchar *wg_raw = expert + ulong(channel + column) * m.gu_row_bytes;
    const uchar *wu_raw = expert + ulong(ff + channel + column) * m.gu_row_bytes;
    const uint load_tok = tid & 15u, load_slot = tid >> 4;
    const uint load_kg = load_slot & 3u, load_t0 = load_slot >> 2;
    const uint col_a0 = load_t0 * columns + load_tok;
    const uint tok_a0 = col_a0 < tile.count ? permutation[tile.first + col_a0] / TOPK : 0u;
    const uint col_a1 = (load_t0 + 2u) * columns + load_tok;
    const uint tok_a1 = (NT > 2u && col_a1 < tile.count) ? permutation[tile.first + col_a1] / TOPK : 0u;
    const uint woff0 = 4u * (2u * plane + 0u), woff1 = 4u * (2u * plane + 1u);
    const uint woff2 = 4u * (2u * plane + 4u), woff3 = 4u * (2u * plane + 5u);
    F32x8 gate[NT]{}, up[NT]{};
    for (uint b = 0; b < E / 256; ++b) {
        const uchar *wgb = wg_raw + ulong(b) * 110u;
        const uchar *wub = wu_raw + ulong(b) * 110u;
        const float gd = __half2float(__ushort_as_half(ushort(le16(wgb + 108u))));
        const float ud = __half2float(__ushort_as_half(ushort(le16(wub + 108u))));
        int8_t gsc[16], usc[16];
        q3k_scales(wgb, gsc);
        q3k_scales(wub, usc);
        const uint32_t gh0 = le32(wgb + woff0), gh1 = le32(wgb + woff1);
        const uint32_t gh2 = le32(wgb + woff2), gh3 = le32(wgb + woff3);
        const uint32_t uh0 = le32(wub + woff0), uh1 = le32(wub + woff1);
        const uint32_t uh2 = le32(wub + woff2), uh3 = le32(wub + woff3);
        #pragma unroll
        for (uint half = 0; half < 2u; ++half) {
            const uint gbase = b * 8u + half * 4u;
            if (load_t0 < NT) {
                if (col_a0 < tile.count) staged[load_kg][load_t0][load_tok] = q8[tok_a0 * groups_per_row + gbase + load_kg];
                else staged[load_kg][load_t0][load_tok] = {};
            }
            if constexpr (NT > 2u) {
                if (load_t0 + 2u < NT) {
                    if (col_a1 < tile.count) staged[load_kg][load_t0 + 2u][load_tok] = q8[tok_a1 * groups_per_row + gbase + load_kg];
                    else staged[load_kg][load_t0 + 2u][load_tok] = {};
                }
            }
            __syncthreads();
            const uchar *gqs = wgb + 32u + 32u * half;
            const uchar *uqs = wub + 32u + 32u * half;
            const uint32_t gq0 = le32(gqs + woff0), gq1 = le32(gqs + woff1);
            const uint32_t gq2 = le32(gqs + woff2), gq3 = le32(gqs + woff3);
            const uint32_t uq0 = le32(uqs + woff0), uq1 = le32(uqs + woff1);
            const uint32_t uq2 = le32(uqs + woff2), uq3 = le32(uqs + woff3);
            #pragma unroll 1
            for (uint kg = 0; kg < 4u; ++kg) {
                const uint g = half * 4u + kg, shift = 2u * kg;
                WmmaS8Frag ga0, ga1, ua0, ua1;
                q3k_unpack_pair(gh0, gh1, gh2, gh3, gq0, gq1, gq2, gq3, g, shift, ga0, ga1);
                q3k_unpack_pair(uh0, uh1, uh2, uh3, uq0, uq1, uq2, uq3, g, shift, ua0, ua1);
                const float my_gd0 = gd * float(gsc[2u * g]), my_gd1 = gd * float(gsc[2u * g + 1u]);
                const float my_ud0 = ud * float(usc[2u * g]), my_ud1 = ud * float(usc[2u * g + 1u]);
                float cgd0[8], cgd1[8], cud0[8], cud1[8];
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    const int row = int(ink_wmma_row(plane, i));
                    cgd0[i] = ink_shfl32(my_gd0, row); cgd1[i] = ink_shfl32(my_gd1, row);
                    cud0[i] = ink_shfl32(my_ud0, row); cud1[i] = ink_shfl32(my_ud1, row);
                }
                #pragma unroll
                for (uint t = 0; t < NT; ++t) {
                    const auto &x = staged[kg][t][column];
                    const WmmaS8Frag b0 = q8_wmma_words(x.values, 0, plane);
                    const WmmaS8Frag b1 = q8_wmma_words(x.values, 1, plane);
                    const auto ng0 = ink_wmma_s8_native(ga0, b0, I32x8{});
                    const auto ng1 = ink_wmma_s8_native(ga1, b1, I32x8{});
                    const auto nu0 = ink_wmma_s8_native(ua0, b0, I32x8{});
                    const auto nu1 = ink_wmma_s8_native(ua1, b1, I32x8{});
                    const float dx = x.values.d;
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) {
                        gate[t][i] = fmaf(fmaf(cgd0[i], float(ng0[i]), cgd1[i] * float(ng1[i])), dx, gate[t][i]);
                        up[t][i]   = fmaf(fmaf(cud0[i], float(nu0[i]), cud1[i] * float(nu1[i])), dx, up[t][i]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        gate[t] = ink_wmma_finish(gate[t]);
        up[t] = ink_wmma_finish(up[t]);
        const uint col = t * columns + column;
        if (col >= tile.count) continue;
        const uint assignment = permutation[tile.first + col];
        float *out = batch.arena(arena, assignment / TOPK) + m.act_off + (assignment % TOPK) * FF + channel + plane * 8u;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float g = gate[t][i], u = up[t][i];
            out[i] = m.beta * tanhf(g / m.beta) * sigm(g) * (m.lbeta > 0 ? m.lbeta * tanhf(u / m.lbeta) : u);
        }
    }
}

__device__ __forceinline__ void matrix(const uchar *weights, float *arena, const ActivationGroup *q8,
    const uint *permutation, Tile tile, MoeBatchArgs batch, const HotWeights &hot,
    ActivationGroup (&staged)[groups_per_block][columns]) {
    const uint lane = threadIdx.x % 32, column = lane % columns, plane = lane / columns;
    const uint channel = (blockIdx.x * 4 + threadIdx.x / 32) * columns;
    const auto &m = batch.moe;
    const ulong base = (ulong(m.gu_hi) << 32 | m.gu_lo) + ulong(tile.expert) * m.gu_expert_bytes;
    const auto *expert = hot.expert(weights + base, tile.expert, m.gu_expert_bytes, hot.gu_lo, hot.gu_hi);
    const auto *wg = reinterpret_cast<const block_q4_K *>(expert + ulong(channel + column) * m.gu_row_bytes);
    const auto *wu = reinterpret_cast<const block_q4_K *>(expert + ulong(FF + channel + column) * m.gu_row_bytes);
    const uint load_col = threadIdx.x % columns, load_group = threadIdx.x / columns;
    const uint load_token = load_col < tile.count ? permutation[tile.first + load_col] / TOPK : 0;
    F32x8 gate{}, up{};
    for (uint b = 0; b < E / 256; ++b) {
        auto &dst = staged[load_group][load_col];
        const auto &src = q8[load_token * groups_per_row + b * groups_per_block + load_group];
        // Padded tokens neither read a packed row nor write an output.
        if (load_col < tile.count) dst = src;
        else dst = {};
        __syncthreads();
        const float gd = __half2float(wg[b].d), gm = __half2float(wg[b].dmin);
        const float ud = __half2float(wu[b].d), um = __half2float(wu[b].dmin);
        for (uint g = 0; g < groups_per_block; ++g) {
            const auto &x = staged[g][column];
            const WmmaS8Frag b0 = q8_wmma_words(x.values, 0, plane);
            const WmmaS8Frag b1 = q8_wmma_words(x.values, 1, plane);
            const auto ng = ink_wmma_s8_native(ink_wmma_prep_s8(fragment(wg[b], g, plane + 2)), b1,
                ink_wmma_s8_native(ink_wmma_prep_s8(fragment(wg[b], g, plane)), b0, I32x8{}));
            const auto nu = ink_wmma_s8_native(ink_wmma_prep_s8(fragment(wu[b], g, plane + 2)), b1,
                ink_wmma_s8_native(ink_wmma_prep_s8(fragment(wu[b], g, plane)), b0, I32x8{}));
            const auto gs = scale_min(wg[b].scales, g), us = scale_min(wu[b].scales, g);
            const float cgd = gd * gs.scale, cgm = gm * gs.min;
            const float cud = ud * us.scale, cum = um * us.min;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const uint row = ink_wmma_row(plane, i);
                const float qsum = float(x.sum), dx = x.values.d;
                // The unsigned nibble dot alone omits Q4_K's affine minimum.
                gate[i] += dx * (ink_shfl32(cgd, int(row)) * float(ng[i]) - ink_shfl32(cgm, int(row)) * qsum);
                up[i] += dx * (ink_shfl32(cud, int(row)) * float(nu[i]) - ink_shfl32(cum, int(row)) * qsum);
            }
        }
        __syncthreads();
    }
    gate = ink_wmma_finish(gate);
    up = ink_wmma_finish(up);
    if (column >= tile.count) return;
    const uint assignment = permutation[tile.first + column];
    float *out = batch.arena(arena, assignment / TOPK) + m.act_off + (assignment % TOPK) * FF + channel + plane * 8;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const float g = gate[i], u = up[i];
        out[i] = m.beta * tanhf(g / m.beta) * sigm(g) * (m.lbeta > 0 ? m.lbeta * tanhf(u / m.lbeta) : u);
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(256) void k_q4_route_plan(float *arena, MoeBatchArgs batch,
    uint *scratch) {
    const Scratch work{scratch, batch.token_count};
    auto *permutation = work.perm(), *sparse = work.sparse(), *total = work.total();
    auto *tiles = work.tiles();
    __shared__ uint counts[NEXP], next[NEXP], first[NEXP], tile_first[NEXP];
    const uint lane = threadIdx.x, n = batch.token_count * TOPK;
    if (lane < NEXP) counts[lane] = 0;
    __syncthreads();
    for (uint a = lane; a < n; a += blockDim.x) {
        const uint e = expert_of(arena, batch, a);
        if (e < NEXP) atomicAdd(&counts[e], 1u);
    }
    __syncthreads();
    const bool is_q3k = batch.moe.gu_row_bytes == (E / 256) * 110u;
    const uint tile_cols = is_q3k ? 64u : columns;
    const uint min_busy = is_q3k ? 1u : 8u;
    if (lane == 0) {
        uint matrix_rows = 0, sparse_rows = 0, jobs = 0;
        for (uint e = 0; e < NEXP; ++e) {
            const uint c = counts[e];
            if (c >= min_busy) {
                first[e] = next[e] = matrix_rows;
                tile_first[e] = jobs;
                matrix_rows += c;
                jobs += (c + tile_cols - 1) / tile_cols;
            } else {
                next[e] = sparse_rows;
                sparse_rows += c;
            }
        }
        total[0] = sparse_rows;
        total[1] = jobs;
    }
    __syncthreads();
    for (uint a = lane; a < n; a += blockDim.x) {
        const uint e = expert_of(arena, batch, a);
        if (e >= NEXP) continue;
        auto *dst = counts[e] >= min_busy ? permutation : sparse;
        dst[atomicAdd(&next[e], 1u)] = a;
    }
    if (lane < NEXP && counts[lane] >= min_busy)
        for (uint i = 0; i < counts[lane]; i += tile_cols)
            tiles[tile_first[lane] + i / tile_cols] = {lane, first[lane] + i, min(tile_cols, counts[lane] - i)};
}

extern "C" __global__ __launch_bounds__(128) void k_q4_route_quantize(float *arena, MoeBatchArgs batch,
    uint *scratch) {
    const Scratch work{scratch, batch.token_count};
    if (work.total()[1] == 0) return;
    const uint g = blockIdx.x * 16 + threadIdx.x / 8, part = threadIdx.x % 8;
    if (g >= groups_per_row) return;
    quantize_group(batch.arena(arena, blockIdx.y) + batch.moe.x_off + 32 * g,
                   work.quant()[blockIdx.y * groups_per_row + g], part);
}

extern "C" __global__ __launch_bounds__(128) void k_q4_route_matrix(const uchar *weights, float *arena,
    HotArgs<MoeBatchArgs> args, uint *scratch) {
    const auto &batch = args.moe;
    const Scratch work{scratch, batch.token_count};
    __shared__ union {
        ActivationGroup q4[groups_per_block][columns];
        ActivationGroup q3k[4][4][columns];
    } staged;
    const bool is_q3k = batch.moe.gu_row_bytes == (E / 256) * 110u;
    for (uint j = blockIdx.y; j < work.total()[1]; j += gridDim.y) {
        const Tile tile = work.tiles()[j];
        if (!is_q3k) {
            matrix(weights, arena, work.quant(), work.perm(), tile, batch, args.hot, staged.q4);
        } else if (tile.count > 48u) {
            q3k_matrix_multi<4>(weights, arena, work.quant(), work.perm(), tile, batch, args.hot, staged.q3k);
        } else if (tile.count > 32u) {
            q3k_matrix_multi<3>(weights, arena, work.quant(), work.perm(), tile, batch, args.hot, staged.q3k);
        } else if (tile.count > 16u) {
            q3k_matrix_multi<2>(weights, arena, work.quant(), work.perm(), tile, batch, args.hot, staged.q3k);
        } else {
            q3k_matrix_multi<1>(weights, arena, work.quant(), work.perm(), tile, batch, args.hot, staged.q3k);
        }
    }
}

// Sum TOPK FP16 expert output planes per token into arena[sum_off + row] in FP32.
extern "C" __global__ __launch_bounds__(128) void k_q3k_down_sum(float *arena, MoeBatchArgs batch,
    uint *scratch) {
    const Scratch work{scratch, batch.token_count};
    const uint row = blockIdx.x * 128u + threadIdx.x;
    if (row >= E) return;
    const half *planes = work.down_out() + ulong(blockIdx.y) * (TOPK * E) + row;
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < TOPK; ++k) sum += __half2float(planes[k * E]);
    batch.arena(arena, blockIdx.y)[batch.sum_off + row] = sum;
}

// Pre-quantize each token's TOPK * ff SiTU activations once into work.quant() (reusing GU's dead Q8 buffer).
extern "C" __global__ __launch_bounds__(128) void k_q3k_route_down_quantize(float *arena,
    MoeBatchArgs batch, uint *scratch) {
    const Scratch work{scratch, batch.token_count};
    const uint groups_per_exp = (batch.moe.dn_row_bytes / 110u) * 8u;
    const uint total_groups = TOPK * groups_per_exp;
    const uint idx = blockIdx.x * 16u + threadIdx.x / 8u;
    if (idx >= total_groups) return;
    const uint k = idx / groups_per_exp, g = idx % groups_per_exp;
    const float *src = batch.arena(arena, blockIdx.y) + batch.moe.act_off + k * FF + 32u * g;
    quantize_group(src, work.quant()[blockIdx.y * total_groups + idx], threadIdx.x % 8u);
}

namespace {
template <uint NT>
__device__ __forceinline__ void q3k_route_down_multi(const uchar *weights, float *arena,
    const ActivationGroup *q8, half *down_out, const uint *assignments, uint expert, uint count,
    MoeBatchArgs batch, const HotWeights &hot,
    ActivationGroup (&staged)[4][4][columns]) {
    const uint tid = threadIdx.x;
    const uint lane = tid & 31u, column = lane & 15u, plane = lane >> 4;
    const uint channel = (blockIdx.x * 4u + (tid >> 5)) * columns;
    const auto &m = batch.moe;
    const uint nb = m.dn_row_bytes / 110u;
    const uint groups_per_exp = nb * groups_per_block;
    const ulong base = (ulong(m.dn_hi) << 32 | m.dn_lo) + ulong(expert) * m.dn_expert_bytes;
    const uchar *w_raw = hot.expert(weights + base, expert, m.dn_expert_bytes, hot.dn_lo, hot.dn_hi)
                       + ulong(channel + column) * m.dn_row_bytes;
    const uint load_tok = tid & 15u, load_slot = tid >> 4;
    const uint load_kg = load_slot & 3u, load_t0 = load_slot >> 2;
    const uint col_a0 = load_t0 * columns + load_tok;
    const uint a0 = col_a0 < count ? assignments[col_a0] : 0u;
    const uint base_a0 = (a0 / TOPK) * (TOPK * groups_per_exp) + (a0 % TOPK) * groups_per_exp;
    const uint col_a1 = (load_t0 + 2u) * columns + load_tok;
    const uint a1 = (NT > 2u && col_a1 < count) ? assignments[col_a1] : 0u;
    const uint base_a1 = (a1 / TOPK) * (TOPK * groups_per_exp) + (a1 % TOPK) * groups_per_exp;
    const uint woff0 = 4u * (2u * plane + 0u), woff1 = 4u * (2u * plane + 1u);
    const uint woff2 = 4u * (2u * plane + 4u), woff3 = 4u * (2u * plane + 5u);
    F32x8 acc[NT]{};
    for (uint b = 0; b < nb; ++b) {
        const uchar *wb = w_raw + ulong(b) * 110u;
        const float d = __half2float(__ushort_as_half(ushort(le16(wb + 108u))));
        int8_t sc[16];
        q3k_scales(wb, sc);
        const uint32_t h0 = le32(wb + woff0), h1 = le32(wb + woff1);
        const uint32_t h2 = le32(wb + woff2), h3 = le32(wb + woff3);
        #pragma unroll
        for (uint half = 0; half < 2u; ++half) {
            const uint gbase = b * 8u + half * 4u;
            if (load_t0 < NT) {
                if (col_a0 < count) staged[load_kg][load_t0][load_tok] = q8[base_a0 + gbase + load_kg];
                else staged[load_kg][load_t0][load_tok] = {};
            }
            if constexpr (NT > 2u) {
                if (load_t0 + 2u < NT) {
                    if (col_a1 < count) staged[load_kg][load_t0 + 2u][load_tok] = q8[base_a1 + gbase + load_kg];
                    else staged[load_kg][load_t0 + 2u][load_tok] = {};
                }
            }
            __syncthreads();
            const uchar *qs = wb + 32u + 32u * half;
            const uint32_t q0 = le32(qs + woff0), q1 = le32(qs + woff1);
            const uint32_t q2 = le32(qs + woff2), q3 = le32(qs + woff3);
            #pragma unroll 1
            for (uint kg = 0; kg < 4u; ++kg) {
                const uint g = half * 4u + kg, shift = 2u * kg;
                WmmaS8Frag wa0, wa1;
                q3k_unpack_pair(h0, h1, h2, h3, q0, q1, q2, q3, g, shift, wa0, wa1);
                const float my_cd0 = d * float(sc[2u * g]), my_cd1 = d * float(sc[2u * g + 1u]);
                float cd0[8], cd1[8];
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    const int row = int(ink_wmma_row(plane, i));
                    cd0[i] = ink_shfl32(my_cd0, row);
                    cd1[i] = ink_shfl32(my_cd1, row);
                }
                #pragma unroll
                for (uint t = 0; t < NT; ++t) {
                    const auto &x = staged[kg][t][column];
                    const auto n0 = ink_wmma_s8_native(wa0, q8_wmma_words(x.values, 0, plane), I32x8{});
                    const auto n1 = ink_wmma_s8_native(wa1, q8_wmma_words(x.values, 1, plane), I32x8{});
                    const float dx = x.values.d;
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) {
                        acc[t][i] = fmaf(fmaf(cd0[i], float(n0[i]), cd1[i] * float(n1[i])), dx, acc[t][i]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        acc[t] = ink_wmma_finish(acc[t]);
        const uint col = t * columns + column;
        if (col >= count) continue;
        const uint a = assignments[col];
        const float *token = batch.arena(arena, a / TOPK);
        const float weight = token[m.sel_off + TOPK + (a % TOPK)];
        half *dst = down_out + ulong(a) * E + channel + plane * 8u;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) dst[i] = __float2half_rn(weight * acc[t][i]);
    }
}
} // namespace

// Grid (E / 64, jobs), 128 threads: Wave32 INT8 WMMA grouped Q3_K down projection (up to 64 tokens/tile).
extern "C" __global__ __launch_bounds__(128) void k_q3k_route_down(const uchar *weights, float *arena,
    HotArgs<MoeBatchArgs> args, uint *scratch) {
    const auto &batch = args.moe;
    const Scratch work{scratch, batch.token_count};
    __shared__ ActivationGroup staged[4][4][columns];
    const uint tiles = work.total()[1];
    half *down_out = work.down_out();
    for (uint j = blockIdx.y; j < tiles; j += gridDim.y) {
        const Tile tile = work.tiles()[j];
        if (tile.count > 48u) {
            q3k_route_down_multi<4>(weights, arena, work.quant(), down_out, work.perm() + tile.first, tile.expert, tile.count, batch, args.hot, staged);
        } else if (tile.count > 32u) {
            q3k_route_down_multi<3>(weights, arena, work.quant(), down_out, work.perm() + tile.first, tile.expert, tile.count, batch, args.hot, staged);
        } else if (tile.count > 16u) {
            q3k_route_down_multi<2>(weights, arena, work.quant(), down_out, work.perm() + tile.first, tile.expert, tile.count, batch, args.hot, staged);
        } else {
            q3k_route_down_multi<1>(weights, arena, work.quant(), down_out, work.perm() + tile.first, tile.expert, tile.count, batch, args.hot, staged);
        }
    }
}

#if defined(__CUDACC__)
// Grid (down_groups / 16, tokens), 128 threads: the SiTU activation of every assignment as groups.
extern "C" __global__ __launch_bounds__(128) void k_q4_route_down_quantize(float *arena, MoeBatchArgs batch) {
    const uint g = blockIdx.x * 16 + threadIdx.x / 8;
    float *token = batch.arena(arena, blockIdx.y);
    auto *out = reinterpret_cast<ActivationGroup *>(token + batch.sum_off + TOPK * E);
    quantize_group(token + batch.moe.act_off + 32 * g, out[g], threadIdx.x % 8);
}

namespace {
constexpr uint down_rows = 32, down_blocks = FF / 32;

// Q8_0 or Q5_0 block b of one down row against the staged groups of `count` assignments.
template <uint Type>
__device__ __forceinline__ void down_block(const uchar *row, uint b, const ActivationGroup (&x)[columns][down_blocks],
    uint count, float (&acc)[columns]) {
    uint32_t lo[4], hi[4];
    const uchar *blk = row + b * (Type == 8 ? 34 : 22);
    const float d = __half2float(__ushort_as_half(ushort(le16(blk))));
    if constexpr (Type == 8) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            lo[i] = le32(blk + 2 + 4 * i);
            hi[i] = le32(blk + 18 + 4 * i);
        }
    } else {
        // Bit i of h becomes the fifth bit of byte i.
        const auto high = [](uint32_t h) {
            return ((h << 4) & 0x10u) | ((h << 11) & 0x1000u) | ((h << 18) & 0x100000u) | ((h << 25) & 0x10000000u);
        };
        const uint32_t qh = le32(blk + 2);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint32_t qs = le32(blk + 6 + 4 * i);
            lo[i] = (qs & 0x0f0f0f0fu) | high(qh >> (4 * i));
            hi[i] = ((qs >> 4) & 0x0f0f0f0fu) | high(qh >> (4 * i + 16));
        }
    }
    #pragma unroll
    for (uint c = 0; c < columns; ++c) {
        if (c >= count) break;
        const auto &g = x[c][b];
        int dot = Type == 8 ? 0 : -16 * g.sum;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            dot = ink_dot4_s8(lo[i], g.values.q[i], dot);
            dot = ink_dot4_s8(hi[i], g.values.q[i + 4], dot);
        }
        acc[c] += d * g.values.d * float(dot);
    }
}

// One expert's down rows row0.. for up to `columns` assignments, weighted into their planes.
__device__ __forceinline__ void route_down(const uchar *weights, float *arena, const uint *assignments,
    uint expert, uint count, MoeBatchArgs batch, const HotWeights &hot,
    ActivationGroup (&x)[columns][down_blocks]) {
    const auto &m = batch.moe;
    const uint tid = threadIdx.x, row = blockIdx.x * down_rows + tid / 4, quarter = tid % 4;
    for (uint n = tid; n < count * down_blocks * 10 / 4; n += blockDim.x) {
        const uint c = n / (down_blocks * 10 / 4), word = n % (down_blocks * 10 / 4);
        const uint a = assignments[c];
        const auto *src = reinterpret_cast<const uint4 *>(batch.arena(arena, a / TOPK) + batch.sum_off + TOPK * E
                                                          + a % TOPK * down_blocks * 10);
        reinterpret_cast<uint4 *>(x[c])[word] = src[word];
    }
    __syncthreads();
    const ulong base = (ulong(m.dn_hi) << 32 | m.dn_lo) + ulong(expert) * m.dn_expert_bytes;
    const uchar *w = hot.expert(weights + base, expert, m.dn_expert_bytes, hot.dn_lo, hot.dn_hi)
                   + ulong(row) * m.dn_row_bytes;
    float acc[columns] = {};
    for (uint b = quarter; b < down_blocks; b += 4) {
        if (m.dn_type == 8) down_block<8>(w, b, x, count, acc);
        else down_block<6>(w, b, x, count, acc);
    }
    #pragma unroll
    for (uint c = 0; c < columns; ++c) {
        if (c >= count) break;
        float y = acc[c];
        y += ink_subwarp_xor<4>(y, 2);
        y += ink_subwarp_xor<4>(y, 1);
        if (quarter == 0) {
            float *token = batch.arena(arena, assignments[c] / TOPK);
            const uint slot = assignments[c] % TOPK;
            token[batch.sum_off + slot * E + row] = token[m.sel_off + TOPK + slot] * y;
        }
    }
    __syncthreads();
}
} // namespace

// Grid (E / down_rows, jobs), 128 threads: the busy tiles of k_q4_route_plan, then each sparse
// assignment as a one-column job.
extern "C" __global__ __launch_bounds__(128) void k_q4_route_down(const uchar *weights, float *arena,
    HotArgs<MoeBatchArgs> args, uint *scratch) {
    const auto &batch = args.moe;
    const Scratch work{scratch, batch.token_count};
    __shared__ ActivationGroup staged[columns][down_blocks];
    const uint tiles = work.total()[1], jobs = tiles + work.total()[0];
    for (uint j = blockIdx.y; j < jobs; j += gridDim.y) {
        if (j < tiles) {
            const Tile tile = work.tiles()[j];
            route_down(weights, arena, work.perm() + tile.first, tile.expert, tile.count, batch, args.hot, staged);
        } else {
            const uint *a = work.sparse() + (j - tiles);
            route_down(weights, arena, a, expert_of(arena, batch, *a), 1, batch, args.hot, staged);
        }
    }
}

// Grid (E / 128, tokens), 128 threads: plane 0 becomes the sum of the TOPK planes.
extern "C" __global__ __launch_bounds__(128) void k_q4_route_down_sum(float *arena, MoeBatchArgs batch) {
    float *planes = batch.arena(arena, blockIdx.y) + batch.sum_off;
    const uint row = blockIdx.x * 128 + threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < TOPK; ++k) sum += planes[k * E + row];
    planes[row] = sum;
}
#endif

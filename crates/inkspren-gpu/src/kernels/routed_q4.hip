#include "decode_common.h"
#include "routed_q4_layout.h"
#include "routed_q4_scratch.h"
#include "cuda_routed_s8.h"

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

#if defined(INK_CUDA_ROUTED_S8)
// Async global -> shared copies (sm_80+); older targets fall back to plain loads.
__device__ __forceinline__ void copy_async16(void *dst, const void *src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(uint(__cvta_generic_to_shared(dst))), "l"(src));
#else
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#endif
}

__device__ __forceinline__ void copy_async8(void *dst, const void *src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(uint(__cvta_generic_to_shared(dst))), "l"(src));
#else
    *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(src);
#endif
}

__device__ __forceinline__ void copy_async4(void *dst, const void *src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(uint(__cvta_generic_to_shared(dst))), "l"(src));
#else
    *reinterpret_cast<uint *>(dst) = *reinterpret_cast<const uint *>(src);
#endif
}

__device__ __forceinline__ void copy_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void copy_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ uint q4_nibbles(const block_q4_K &w, uint group, uint word) {
    const uint packed = *reinterpret_cast<const uint *>(w.qs + (group / 2) * 32 + 4 * word);
    return (packed >> (4 * (group % 2))) & 0x0f0f0f0fu;
}

constexpr uint gu_rows = 4 * columns;  // channels per block (4 warps x 16)

struct GuStage {
    block_q4_K gate[gu_rows], up[gu_rows];
    ActivationGroup x[groups_per_block][columns];
};
static_assert(sizeof(block_q4_K) % 16 == 0 && sizeof(ActivationGroup) % 4 == 0);

// Stage super-block `b` of the block's 64 gate + 64 up rows and the tile's 16 activation columns.
__device__ __forceinline__ void gu_stage(GuStage &dst, const uchar *expert, uint row_bytes, uint channel0,
    uint b, bool aligned, const ActivationGroup *q8, const uint *tokens, uint count) {
    constexpr uint units = sizeof(block_q4_K) / 16, words = sizeof(block_q4_K) / 4;
    if (aligned) {
        for (uint u = threadIdx.x; u < 2 * gu_rows * units; u += blockDim.x) {
            const uint r = u / units, o = u % units;
            const uint row = r < gu_rows ? channel0 + r : FF + channel0 + (r - gu_rows);
            uchar *d = reinterpret_cast<uchar *>(r < gu_rows ? &dst.gate[r] : &dst.up[r - gu_rows]);
            copy_async16(d + 16 * o, expert + ulong(row) * row_bytes + b * sizeof(block_q4_K) + 16 * o);
        }
    } else {
        for (uint u = threadIdx.x; u < 2 * gu_rows * words; u += blockDim.x) {
            const uint r = u / words, o = u % words;
            const uint row = r < gu_rows ? channel0 + r : FF + channel0 + (r - gu_rows);
            uint *d = reinterpret_cast<uint *>(r < gu_rows ? &dst.gate[r] : &dst.up[r - gu_rows]);
            d[o] = *reinterpret_cast<const uint *>(expert + ulong(row) * row_bytes + b * sizeof(block_q4_K) + 4 * o);
        }
    }
    constexpr uint xw = sizeof(ActivationGroup) / 4;
    for (uint u = threadIdx.x; u < groups_per_block * columns * xw; u += blockDim.x) {
        const uint g = u / (columns * xw), col = (u / xw) % columns, w = u % xw;
        uint *d = reinterpret_cast<uint *>(&dst.x[g][col]) + w;
        // Padded tokens neither read a packed row nor write an output.
        if (col < count)
            copy_async4(d, reinterpret_cast<const uint *>(&q8[tokens[col] * groups_per_row + b * groups_per_block + g]) + w);
        else
            *d = 0;
    }
}

// Same tile and arithmetic as `matrix` below, in the native PTX m16n8k16 s8 layout (no gfx12
// fragment shuffles), with each super-block of weights and activations streamed into shared memory
// by coalesced async copies, double-buffered against the MMAs.
__device__ __forceinline__ void matrix_cuda(const uchar *weights, float *arena, const ActivationGroup *q8,
    const uint *permutation, Tile tile, MoeBatchArgs batch, const HotWeights &hot,
    GuStage (&stage)[2], uint (&tokens)[columns]) {
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint channel0 = blockIdx.x * gu_rows, warp_row = (threadIdx.x / 32) * columns;
    const auto &m = batch.moe;
    const ulong base = (ulong(m.gu_hi) << 32 | m.gu_lo) + ulong(tile.expert) * m.gu_expert_bytes;
    const auto *expert = hot.expert(weights + base, tile.expert, m.gu_expert_bytes, hot.gu_lo, hot.gu_hi);
    const bool aligned = ((reinterpret_cast<ulong>(expert) | m.gu_row_bytes) & 15) == 0;
    if (threadIdx.x < columns)
        tokens[threadIdx.x] = threadIdx.x < tile.count ? permutation[tile.first + threadIdx.x] / TOPK : 0;
    __syncthreads();
    gu_stage(stage[0], expert, m.gu_row_bytes, channel0, 0, aligned, q8, tokens, tile.count);
    copy_commit();
    F32x8 gate{}, up{};
    constexpr uint blocks = E / 256;
    for (uint b = 0; b < blocks; ++b) {
        if (b + 1 < blocks) {
            gu_stage(stage[(b + 1) & 1], expert, m.gu_row_bytes, channel0, b + 1, aligned, q8, tokens, tile.count);
            copy_commit();
            copy_wait<1>();
        } else {
            copy_wait<0>();
        }
        __syncthreads();
        const GuStage &s = stage[b & 1];
        const block_q4_K *wg[2] = {&s.gate[warp_row + lane.row(0)], &s.gate[warp_row + lane.row(1)]};
        const block_q4_K *wu[2] = {&s.up[warp_row + lane.row(0)], &s.up[warp_row + lane.row(1)]};
        float gd[2], gm[2], ud[2], um[2];
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            gd[h] = __half2float(wg[h]->d), gm[h] = __half2float(wg[h]->dmin);
            ud[h] = __half2float(wu[h]->d), um[h] = __half2float(wu[h]->dmin);
        }
        for (uint g = 0; g < groups_per_block; ++g) {
            I32x8 ng{}, nu{};
            #pragma unroll
            for (uint step = 0; step < 2; ++step) {
                const uint word = 4 * step + lane.k_word();
                const uint b0 = s.x[g][lane.b_column(0)].values.q[word];
                const uint b1 = s.x[g][lane.b_column(1)].values.q[word];
                ink_routed_s8::accumulate(q4_nibbles(*wg[0], g, word), q4_nibbles(*wg[1], g, word), b0, b1, ng);
                ink_routed_s8::accumulate(q4_nibbles(*wu[0], g, word), q4_nibbles(*wu[1], g, word), b0, b1, nu);
            }
            float cgd[2], cgm[2], cud[2], cum[2];
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const auto gs = scale_min(wg[h]->scales, g), us = scale_min(wu[h]->scales, g);
                cgd[h] = gd[h] * gs.scale, cgm[h] = gm[h] * gs.min;
                cud[h] = ud[h] * us.scale, cum[h] = um[h] * us.min;
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const auto &x = s.x[g][lane.c_column(i)];
                const uint h = lane.c_row_half(i);
                const float qsum = float(x.sum), dx = x.values.d;
                // The unsigned nibble dot alone omits Q4_K's affine minimum.
                gate[i] += dx * (cgd[h] * float(ng[i]) - cgm[h] * qsum);
                up[i] += dx * (cud[h] * float(nu[i]) - cum[h] * qsum);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const uint column = lane.c_column(i);
        if (column >= tile.count) continue;
        const uint assignment = permutation[tile.first + column];
        float *out = batch.arena(arena, assignment / TOPK) + m.act_off + (assignment % TOPK) * FF
            + channel0 + warp_row + lane.c_row(i);
        const float g = gate[i], u = up[i];
        *out = m.beta * tanhf(g / m.beta) * sigm(g) * (m.lbeta > 0 ? m.lbeta * tanhf(u / m.lbeta) : u);
    }
}
#endif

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
    if (lane == 0) {
        uint matrix_rows = 0, sparse_rows = 0, jobs = 0;
        for (uint e = 0; e < NEXP; ++e) {
            const uint c = counts[e];
            if (c >= 8) {
                first[e] = next[e] = matrix_rows;
                tile_first[e] = jobs;
                matrix_rows += c;
                jobs += (c + columns - 1) / columns;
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
        auto *dst = counts[e] >= 8 ? permutation : sparse;
        dst[atomicAdd(&next[e], 1u)] = a;
    }
    if (lane < NEXP && counts[lane] >= 8)
        for (uint i = 0; i < counts[lane]; i += columns)
            tiles[tile_first[lane] + i / columns] = {lane, first[lane] + i, min(columns, counts[lane] - i)};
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
#if defined(INK_CUDA_ROUTED_S8)
    __shared__ GuStage stage[2];
    __shared__ uint tokens[columns];
    for (uint j = blockIdx.y; j < work.total()[1]; j += gridDim.y) {
        matrix_cuda(weights, arena, work.quant(), work.perm(), work.tiles()[j], batch, args.hot, stage, tokens);
        __syncthreads(); // the next tile rewrites `tokens`
    }
#else
    __shared__ ActivationGroup staged[groups_per_block][columns];
    for (uint j = blockIdx.y; j < work.total()[1]; j += gridDim.y)
        matrix(weights, arena, work.quant(), work.perm(), work.tiles()[j], batch, args.hot, staged);
#endif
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

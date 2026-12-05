#include "decode_common.h"
#include "verifier_prefix.h"
#include "routed_gu_layout.h"
#include "lowbit_quant.h"
#include "routed_q8.h"
#include "cuda_routed_s8.h"
#include "routed_iq2_q8.h"

namespace {
using namespace ink_routed_gu;
constexpr uint32_t waves = 4;
template <Format F>
__device__ __forceinline__ uint64_t grid(uint32_t code) {
    if constexpr (F == Format::iq2_xxs) return grid_iq2_xxs[code];
    if constexpr (F == Format::iq2_xs) return grid_iq2_xs[code];
    if constexpr (F == Format::iq2_s) return grid_iq2_s[code];
    return uint64_t(grid_iq3_xxs[code >> 8]) << 32 | grid_iq3_xxs[code & 255];
}

template <Format F, uint32_t Tile>
__device__ __forceinline__ void gu_rows(INK_GLOBAL_ADDR(uint8_t) weight,
    const float *__restrict__ arena, const int64_t (&x_off)[Tile],
    uint32_t count, uint32_t lane, float (&sum)[Tile]) {
    for (uint32_t b = 0; b < width / block_cols; ++b) {
        const auto block = weight + b * block_bytes<F>;
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        float ds;
        int levels[8];
        if constexpr (F == Format::iq1_s) {
            const auto code = ink_quant::iq1_s_octet(block, lane, d);
            ds = code.scale;
            #pragma unroll
            for (uint32_t i = 0; i < 8; ++i) levels[i] = ink_quant::iq1_s_level(code, i);
        } else {
            const auto code = unpack<F>(block, lane);
            ds = scale<F>(d, code.twice_scale);
            const uint64_t packed = grid<F>(code.grid);
            #pragma unroll
            for (uint32_t i = 0; i < 8; ++i) levels[i] = level(uint32_t(packed >> (i / 4 * 32)), code.signs, i);
        }
        #pragma unroll
        for (uint32_t token = 0; token < Tile; ++token) {
            if (token >= count) break;
            const float *input = arena + x_off[token] + b * block_cols + lane * 8;
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
                partial = fmaf(float(levels[i]), input[i], partial);
            }
            sum[token] = fmaf(ds, partial, sum[token]);
        }
    }
    #pragma unroll
    for (uint32_t token = 0; token < Tile; ++token) {
        if (token >= count) break;
        sum[token] = simd_sum(sum[token]);
    }
}

template <Format F>
__device__ __forceinline__ float gu_dot(INK_GLOBAL_ADDR(uint8_t) weight,
    const float *__restrict__ arena, int64_t x_off, uint32_t lane) {
    const int64_t offsets[]{x_off};
    float sums[1]{};
    gu_rows<F>(weight, arena, offsets, 1, lane, sums);
    return sums[0];
}

struct Rows {
    uint32_t x;
    uint32_t routes;
    uint32_t y;
    int32_t stride;
};
static_assert(sizeof(Rows) == 16);

__device__ __forceinline__ float invalid_number() {
    return __int_as_float(0x7fc00000);
}

template <bool Indirect, bool GateUp>
__device__ __forceinline__ INK_GLOBAL_ADDR(uint8_t) expert_base(const uint8_t *stack,
    const ExpertAddress *addresses, uint32_t id, uint32_t bytes) {
    if constexpr (Indirect) {
        return as_global_ptr<uint8_t>(GateUp ? addresses[id].gu : addresses[id].down);
    } else {
        return as_global_ptr<uint8_t>(stack + id * bytes);
    }
}

__device__ __forceinline__ float situ(float gate, float up, float scale,
    float beta, float lbeta, float inv_beta, float inv_lbeta) {
    gate *= scale;
    up *= scale;
    if (!isfinite(gate) || !isfinite(up)) return invalid_number();
    const float g = beta * tanhf(gate * inv_beta);
    const float sigmoid = 1.0f / (1.0f + expf(-gate));
    return (g * sigmoid) * (lbeta * tanhf(up * inv_lbeta));
}

template <Format F, bool Indirect>
__device__ __forceinline__ void gate_up(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const float *arena, float *act, Rows rows, float beta, float lbeta,
    float inv_beta, float inv_lbeta) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const uint32_t token = blockIdx.z;
    const int64_t delta = int64_t(token) * rows.stride;
    const float id = arena[rows.routes + delta + slot];
    float value = invalid_number();
    if (valid_route(id)) {
        const uint32_t expert = uint32_t(id);
        const auto base = expert_base<Indirect, true>(stack, addresses, expert, expert_bytes<F>);
        if (base) {
            const int64_t x_off = int64_t(rows.x) + delta;
            float gate = gu_dot<F>(base + row * row_bytes<F>, arena, x_off, lane);
            float up = gu_dot<F>(base + (row + hidden) * row_bytes<F>, arena, x_off, lane);
            if (lane == 0) value = situ(gate, up, scales ? scales[expert] : 1.0f, beta, lbeta, inv_beta, inv_lbeta);
        }
    }
    if (lane == 0) act[(token * slots + slot) * hidden + row] = value;
}

template <Down F>
__device__ __forceinline__ float down_value(INK_GLOBAL_ADDR(uint8_t) row, uint32_t col) {
    const auto b = row + col / down_block_cols<F> * down_block_bytes<F>;
    const uint32_t i = col % down_block_cols<F>;
    if constexpr (F == Down::nvfp4) {
        return nvfp4_scale(b[i / 16]) * nvfp4_level(nvfp4_code(b, i));
    } else if constexpr (F == Down::q2_0) {
        return __half2float(__ushort_as_half(uint16_t(le16(b)))) * ink_quant::q2_0_level(b, i);
    } else {
        return __half2float(__ushort_as_half(uint16_t(le16(b)))) * levels_iq4_nl[iq4_nl_code(b, i)];
    }
}

template <Down F, bool Indirect>
__device__ __forceinline__ void down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *arena, const float *act, float *out, Rows rows) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const uint32_t token = blockIdx.z;
    const uint32_t assignment = token * slots + slot;
    const float id = arena[rows.routes + int64_t(token) * rows.stride + slot];
    float sum = invalid_number();
    if (valid_route(id)) {
        const auto base = expert_base<Indirect, false>(stack, addresses, uint32_t(id), width * down_row_bytes<F>);
        if (base) {
            const auto w = base + row * down_row_bytes<F>;
            const float *x = act + assignment * hidden;
            sum = 0.0f;
            for (uint32_t col = lane; col < hidden; col += 32) {
                sum = fmaf(down_value<F>(w, col), x[col], sum);
            }
            sum = simd_sum(sum);
        }
    }
    if (lane == 0) out[assignment * width + row] = sum;
}
constexpr uint32_t tile_width = 4;

template <uint32_t Width, Format F, bool Indirect>
__device__ __forceinline__ void grouped_gu(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const float *arena, float *act, Rows rows, const uint32_t *perm,
    Tile tile, float beta, float lbeta, float inv_beta, float inv_lbeta) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t output = blockIdx.x * waves + threadIdx.x / 32;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    int64_t x_off[Width];
    uint32_t assignments[Width];
    #pragma unroll
    for (uint32_t i = 0; i < Width; ++i) {
        if (i >= tile.count) break;
        assignments[i] = perm[tile.first + i];
        x_off[i] = int64_t(rows.x) + int64_t(assignments[i] / slots) * rows.stride;
    }
    float gate[Width]{}, up[Width]{};
    if (base) {
        gu_rows<F>(base + output * row_bytes<F>, arena, x_off, tile.count, lane, gate);
        gu_rows<F>(base + (output + hidden) * row_bytes<F>, arena, x_off, tile.count, lane, up);
    }
    if (lane == 0) {
        const float scale = scales ? scales[tile.expert] : 1.0f;
        #pragma unroll
        for (uint32_t i = 0; i < Width; ++i) {
            if (i >= tile.count) break;
            act[assignments[i] * hidden + output] = base ? situ(gate[i], up[i], scale,
                beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
        }
    }
}

template <uint32_t Width, Down F, bool Indirect>
__device__ __forceinline__ void grouped_down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *act, float *out, const uint32_t *perm, Tile tile) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t output = blockIdx.x * waves + threadIdx.x / 32;
    const auto base = expert_base<Indirect, false>(stack, addresses, tile.expert, width * down_row_bytes<F>);
    uint32_t assignments[Width];
    #pragma unroll
    for (uint32_t i = 0; i < Width; ++i) {
        if (i >= tile.count) break;
        assignments[i] = perm[tile.first + i];
    }
    float sums[Width]{};
    if (base) {
        const auto w = base + output * down_row_bytes<F>;
        for (uint32_t col = lane; col < hidden; col += 32) {
            const float d = down_value<F>(w, col);
            #pragma unroll
            for (uint32_t i = 0; i < Width; ++i) {
                if (i >= tile.count) break;
                sums[i] = fmaf(d, act[assignments[i] * hidden + col], sums[i]);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < Width; ++i) {
            if (i >= tile.count) break;
            sums[i] = simd_sum(sums[i]);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < Width; ++i) {
            if (i >= tile.count) break;
            out[assignments[i] * width + output] = base ? sums[i] : invalid_number();
        }
    }
}

constexpr uint32_t tensor_width = 16;
constexpr uint32_t tensor_min = 8;

__device__ __forceinline__ F16x8 half_fragment(const float *input) {
    F32x8 values;
    ink_memcpy(&values, input, sizeof(values));
    return ink_f32x8_to_f16x8(values);
}

template <Format F>
__device__ __forceinline__ F16x8 gu_fragment(INK_GLOBAL_ADDR(uint8_t) row, uint32_t col) {
    const auto block = row + col / block_cols * block_bytes<F>;
    const uint32_t octet = (col % block_cols) / 8;
    const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
    F32x8 weight;
    if constexpr (F == Format::iq1_s) {
        const auto code = ink_quant::iq1_s_octet(block, octet, d);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) weight[i] = code.scale * ink_quant::iq1_s_level(code, i);
    } else {
        const auto code = unpack<F>(block, octet);
        const auto bits = grid<F>(code.grid);
        const float ds = scale<F>(d, code.twice_scale);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) weight[i] = ds * float(level(uint32_t(bits >> (i / 4 * 32)), code.signs, i));
    }
    return ink_f32x8_to_f16x8(weight);
}

template <Down F>
__device__ __forceinline__ F16x8 down_fragment(INK_GLOBAL_ADDR(uint8_t) row, uint32_t col) {
    // 8-value fragments cannot straddle a scale or quant-block boundary.
    const auto b = row + col / down_block_cols<F> * down_block_bytes<F>;
    const uint32_t start = col % down_block_cols<F>;
    F32x8 weight;
    if constexpr (F == Down::nvfp4) {
        const float scale = nvfp4_scale(b[start / 16]);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) weight[i] = scale * nvfp4_level(nvfp4_code(b, start + i));
    } else {
        const float scale = __half2float(__ushort_as_half(uint16_t(le16(b))));
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            if constexpr (F == Down::q2_0) weight[i] = scale * ink_quant::q2_0_level(b, start + i);
            else weight[i] = scale * levels_iq4_nl[iq4_nl_code(b, start + i)];
        }
    }
    return ink_f32x8_to_f16x8(weight);
}

template <Format F, bool Indirect>
__device__ __forceinline__ void tensor_gu(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const float *arena, float *act, Rows rows, const uint32_t *perm,
    Tile tile, float beta, float lbeta, float inv_beta, float inv_lbeta) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t token = lane % tensor_width;
    const uint32_t plane = lane / tensor_width;
    const uint32_t frag = plane * 8;
    const uint32_t output = (blockIdx.x * waves + threadIdx.x / 32) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    const bool live = token < tile.count;
    const uint32_t assignment = live ? perm[tile.first + token] : 0;
    F32x8 gate{}, up{};
    if (base) {
        const auto w0 = base + (output + token) * row_bytes<F>;
        const auto w1 = w0 + hidden * row_bytes<F>;
        const float *x = arena + rows.x + int64_t(assignment / slots) * rows.stride;
        for (uint32_t k = 0; k < width; k += tensor_width) {
            const WmmaF16Frag input = live
                ? ink_wmma_f16_from_planes([&](uint32_t p) { return half_fragment(x + k + p * 8u); }, plane)
                : WmmaF16Frag{};
            gate = ink_wmma_f16_native(ink_wmma_prep_f16(gu_fragment<F>(w0, k + frag)), input, gate);
            up = ink_wmma_f16_native(ink_wmma_prep_f16(gu_fragment<F>(w1, k + frag)), input, up);
        }
        gate = ink_wmma_finish(gate);
        up = ink_wmma_finish(up);
    }
    if (!live) return;
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        act[assignment * hidden + output + frag + i] = base
            ? situ(gate[i], up[i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
    }
}

template <Down F, bool Indirect>
__device__ __forceinline__ void tensor_down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *act, float *out, const uint32_t *perm, Tile tile) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t token = lane % tensor_width;
    const uint32_t plane = lane / tensor_width;
    const uint32_t frag = plane * 8;
    const uint32_t output = (blockIdx.x * waves + threadIdx.x / 32) * tensor_width;
    const auto base = expert_base<Indirect, false>(stack, addresses, tile.expert, width * down_row_bytes<F>);
    const bool live = token < tile.count;
    const uint32_t assignment = live ? perm[tile.first + token] : 0;
    F32x8 values{};
    if (base) {
        const auto w = base + (output + token) * down_row_bytes<F>;
        const float *x = act + assignment * hidden;
        for (uint32_t k = 0; k < hidden; k += tensor_width) {
            const WmmaF16Frag input = live
                ? ink_wmma_f16_from_planes([&](uint32_t p) { return half_fragment(x + k + p * 8u); }, plane)
                : WmmaF16Frag{};
            values = ink_wmma_f16_native(ink_wmma_prep_f16(down_fragment<F>(w, k + frag)), input, values);
        }
        values = ink_wmma_finish(values);
    }
    if (!live) return;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        out[assignment * width + output + frag + i] = base ? values[i] : invalid_number();
    }
}
}  // namespace

extern "C" __global__ void k_routed_spill_mask(const float *arena, uint32_t routes,
    int32_t stride, uint32_t first, uint32_t count, uint32_t *mask) {
    __shared__ uint32_t selected[5];
    if (threadIdx.x < 5) selected[threadIdx.x] = 0;
    __syncthreads();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * slots) {
        const float id = arena[int64_t(routes) + int64_t(first + i / slots) * stride + i % slots];
        if (valid_route(id)) {
            const uint32_t expert = uint32_t(id);
            atomicOr(selected + expert / 32, 1u << (expert % 32));
        } else {
            atomicOr(selected + 4, 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 5 && selected[threadIdx.x]) {
        atomicOr(mask + threadIdx.x, selected[threadIdx.x]);
    }
}

// One direct B1 launch, otherwise a device counting sort. The permutation stores
// original flat assignments (token * 8 + slot), so no reduction order changes.
template <bool Tensor, bool Tail = false, bool Pair = false>
__device__ __forceinline__ void group(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *tile_count, uint32_t sparse_capacity,
    uint32_t first_live = 0, uint32_t matrix_capacity = 0) {
    static_assert(!Pair || Tensor);
    __shared__ uint32_t pair_begin[Pair ? experts : 1];
    __shared__ uint32_t counts[experts], live[Tensor && Tail ? experts : 1];
    __shared__ uint32_t begin[experts], fill[experts], tile_begin[experts], tensor_begin[experts];
    const uint32_t lane = threadIdx.x;
    if (lane < experts) {
        counts[lane] = 0; fill[lane] = 0;
        if constexpr (Tail) live[lane] = 0;
    }
    __syncthreads();
    for (uint32_t a = lane; a < n; a += blockDim.x) {
        const float id = arena[rows.routes + int64_t(a / slots) * rows.stride + a % slots];
        if (valid_route(id)) {
            atomicAdd(counts + uint32_t(id), 1u);
            if constexpr (Tail) if (a >= first_live) atomicAdd(live + uint32_t(id), 1u);
        }
    }
    __syncthreads();
    if (lane == 0) {
        uint32_t assignments = 0, jobs = 0, matrix_jobs = 0, gu_jobs = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            begin[e] = assignments;
            tile_begin[e] = jobs;
            tensor_begin[e] = matrix_jobs;
            const uint32_t count = Tail ? live[e] : counts[e];
            assignments += count;
            if constexpr (Tensor) {
                // Every assignment for a busy expert uses the same precision, regardless
                // of which lanes win the atomics. Matrix kernels mask the padded lanes.
                if (counts[e] >= tensor_min) {
                    const uint32_t matrix_tiles = (count + tensor_width - 1) / tensor_width;
                    matrix_jobs += matrix_tiles;
                    if constexpr (Pair) {
                        pair_begin[e] = gu_jobs;
                        const uint32_t full = count / tensor_width;
                        const uint32_t rem = (count % tensor_width) != 0 ? 1u : 0u;
                        const uint32_t tail = full & 3u;
                        gu_jobs += (full >> 2) + (tail >> 1) + (tail & 1u) + rem;
                    }
                } else jobs += (count + tile_width - 1) / tile_width;
            } else {
                jobs += (count + tile_width - 1) / tile_width;
            }
        }
        tile_count[0] = jobs;
        if constexpr (Tensor) tile_count[1] = matrix_jobs;
        if constexpr (Pair) tile_count[2] = gu_jobs;
    }
    __syncthreads();
    for (uint32_t a = first_live + lane; a < n; a += blockDim.x) {
        const float id = arena[rows.routes + int64_t(a / slots) * rows.stride + a % slots];
        if (valid_route(id)) {
            const auto e = uint32_t(id);
            perm[begin[e] + atomicAdd(fill + e, 1u)] = a;
        }
    }
    if (lane < experts) {
        const uint32_t count = Tail ? live[lane] : counts[lane];
        uint32_t used = 0;
        if constexpr (Tensor) {
            uint32_t j = 0;
            while (counts[lane] >= tensor_min && used < count) {
                const uint32_t n = min(tensor_width, count - used);
                tiles[sparse_capacity + tensor_begin[lane] + j++] = {lane, begin[lane] + used, n};
                used += n;
            }
        }
        if constexpr (Pair) {
            if (counts[lane] >= tensor_min) {
                // Keep the original N16 descriptors for quantization. The grouped queue packs
                // up to 4 consecutive full descriptors (job = (tile << 2) | (take - 1)) or
                // one trailing partial descriptor (take = 1).
                auto *gu = reinterpret_cast<uint32_t *>(tiles + sparse_capacity + matrix_capacity);
                uint32_t j = 0, tile = tensor_begin[lane];
                uint32_t full = count / tensor_width;
                while (full >= 4u) {
                    gu[pair_begin[lane] + j++] = (tile << 2) | 3u;
                    tile += 4u;
                    full -= 4u;
                }
                if (full >= 2u) {
                    gu[pair_begin[lane] + j++] = (tile << 2) | 1u;
                    tile += 2u;
                    full -= 2u;
                }
                if (full == 1u) {
                    gu[pair_begin[lane] + j++] = tile << 2;
                    tile += 1u;
                }
                if (count % tensor_width != 0) {
                    gu[pair_begin[lane] + j++] = tile << 2;
                }
            }
        }
        for (uint32_t i = used; i < count; i += tile_width) {
            tiles[tile_begin[lane] + (i - used) / tile_width] = {lane, begin[lane] + i, min(tile_width, count - i)};
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_routed_group(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *count) {
    group<false>(arena, rows, n, perm, tiles, count, 0);
}
extern "C" __global__ __launch_bounds__(256) void k_wmma_group(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *counts, uint32_t sparse_capacity) {
    group<true>(arena, rows, n, perm, tiles, counts, sparse_capacity);
}

extern "C" __global__ __launch_bounds__(256) void k_wmma_group_tail(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *counts, uint32_t sparse_capacity,
    uint32_t first_live) {
    group<true, true>(arena, rows, n, perm, tiles, counts, sparse_capacity, first_live);
}

extern "C" __global__ __launch_bounds__(256) void k_wmma_group_pair(const float *arena, Rows rows,
    uint32_t n, uint32_t *perm, Tile *tiles, uint32_t *counts, uint32_t sparse_capacity,
    uint32_t matrix_capacity, uint32_t first_live) {
    if (first_live == 0)
        group<true, false, true>(arena, rows, n, perm, tiles, counts, sparse_capacity, 0, matrix_capacity);
    else
        group<true, true, true>(arena, rows, n, perm, tiles, counts, sparse_capacity, first_live, matrix_capacity);
}

// Each logical tile owns distinct original-slot outputs. Keep blockIdx.x
// unchanged and visit logical Y indices with no atomics or readback.
template <bool Bounded, typename Run>
__device__ __forceinline__ void launch_tiles(uint32_t count, Run run) {
    if constexpr (Bounded) {
        for (uint32_t y = blockIdx.y; y < count; y += gridDim.y) run(y);
    } else {
        if (blockIdx.y < count) run(blockIdx.y);
    }
}

#define GU(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_gu_##format##_##mode( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const float *arena, float *act, Rows rows, float beta, float lbeta, float inv_beta, float inv_lbeta) { \
        gate_up<Format::format, indirect>(stack, addresses, scales, arena, act, rows, beta, lbeta, inv_beta, inv_lbeta); \
    }
#define GROUPED_GU(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_grouped_gu_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const float *arena, float *act, Rows rows, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *count) { \
        launch_tiles<bounded>(*count, [=](uint32_t y) { \
            const Tile tile = tiles[y]; \
            if (tile.count == 1) grouped_gu<1, Format::format, indirect>(stack, addresses, scales, arena, act, rows, perm, tile, beta, lbeta, inv_beta, inv_lbeta); \
            else grouped_gu<tile_width, Format::format, indirect>(stack, addresses, scales, arena, act, rows, perm, tile, beta, lbeta, inv_beta, inv_lbeta); \
        }); \
    }
#define GU_FORMAT(format) \
    GU(format, direct, false) GU(format, indirect, true) \
    GROUPED_GU(format, direct, false, , false) GROUPED_GU(format, indirect, true, , false) \
    GROUPED_GU(format, direct, false, _bounded, true) GROUPED_GU(format, indirect, true, _bounded, true)
GU_FORMAT(iq2_xxs)
GU_FORMAT(iq2_xs)
GU_FORMAT(iq2_s)
GU_FORMAT(iq3_xxs)
GU_FORMAT(iq1_s)
#undef GU_FORMAT
#undef GROUPED_GU
#undef GU

#define DOWN(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_##format##_##mode( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *arena, const float *act, float *out, Rows rows) { \
        down<Down::format, indirect>(stack, addresses, arena, act, out, rows); \
    }
#define GROUPED_DOWN(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_grouped_down_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *act, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *count) { \
        launch_tiles<bounded>(*count, [=](uint32_t y) { \
            const Tile tile = tiles[y]; \
            if (tile.count == 1) grouped_down<1, Down::format, indirect>(stack, addresses, act, out, perm, tile); \
            else grouped_down<tile_width, Down::format, indirect>(stack, addresses, act, out, perm, tile); \
        }); \
    }
#define DOWN_FORMAT(format) \
    DOWN(format, direct, false) DOWN(format, indirect, true) \
    GROUPED_DOWN(format, direct, false, , false) GROUPED_DOWN(format, indirect, true, , false) \
    GROUPED_DOWN(format, direct, false, _bounded, true) GROUPED_DOWN(format, indirect, true, _bounded, true)
DOWN_FORMAT(nvfp4)
DOWN_FORMAT(iq4_nl)
DOWN_FORMAT(q2_0)
#undef DOWN_FORMAT
#undef GROUPED_DOWN
#undef DOWN


#define MATRIX_GU(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_gu_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const float *arena, float *act, Rows rows, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        launch_tiles<bounded>(counts[1], [=](uint32_t y) { \
            tensor_gu<Format::format, indirect>(stack, addresses, scales, arena, act, rows, perm, \
                tiles[sparse_capacity + y], beta, lbeta, inv_beta, inv_lbeta); \
        }); \
    }
#define MATRIX_GU_FORMAT(format) \
    MATRIX_GU(format, direct, false, , false) MATRIX_GU(format, indirect, true, , false) \
    MATRIX_GU(format, direct, false, _bounded, true) MATRIX_GU(format, indirect, true, _bounded, true)
MATRIX_GU_FORMAT(iq2_xxs)
MATRIX_GU_FORMAT(iq2_xs)
MATRIX_GU_FORMAT(iq2_s)
MATRIX_GU_FORMAT(iq3_xxs)
MATRIX_GU_FORMAT(iq1_s)
#undef MATRIX_GU_FORMAT
#undef MATRIX_GU

namespace {
constexpr uint32_t q8_groups = width / q8_group_width;
constexpr uint32_t groups_per_block = block_cols / q8_group_width;

#if defined(INK_CUDA_ROUTED_S8)
__device__ __forceinline__ I32x2 iq3_words(INK_GLOBAL_ADDR(uint8_t) block, uint32_t group, uint32_t octet,
                                         uint32_t meta) {
    const uint32_t signs = signed_octet_mask((meta >> (octet * 7)) & 127);
    const auto codes = block + 2 + group * 8 + octet * 2;
    return {int32_t(signed_codebook_word(grid_iq3_xxs[codes[0]], signs)),
            int32_t(signed_codebook_word(grid_iq3_xxs[codes[1]], signs >> 4))};
}

template <Format F>
__device__ __forceinline__ I32x2 quant_words(INK_GLOBAL_ADDR(uint8_t) block, uint32_t group, uint32_t octet,
                                           uint32_t meta) {
    if constexpr (F == Format::iq3_xxs) return iq3_words(block, group, octet, meta);
    else if constexpr (F == Format::iq1_s) {
        const auto q = ink_quant::iq1_s_octet(block, group * 4 + octet, 1.0f);
        return {int32_t(ink_quant::iq1_s_word(q, 0)), int32_t(ink_quant::iq1_s_word(q, 1))};
    } else return decode_iq2_octet<F>(block, group * 4 + octet);
}
#endif

template <Format F>
__device__ __forceinline__ float quant_scale(INK_GLOBAL_ADDR(uint8_t) block, uint32_t octet, uint32_t meta, float d) {
    if constexpr (F == Format::iq1_s) return ink_quant::iq1_s_scale(ink_quant::iq1_s_meta(block, octet), d);
    else if constexpr (F == Format::iq3_xxs) return scale<F>(d, 1 + 2 * (meta >> 28));
    else return scale<F>(d, unpack<F>(block, octet).twice_scale);
}

#if !defined(INK_CUDA_ROUTED_S8)
template <Format F> struct CodebookLds;
template <> struct CodebookLds<Format::iq3_xxs> {
    uint32_t table[256];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 256u; i += 128u) table[i] = grid_iq3_xxs[i];
    }
};
template <> struct CodebookLds<Format::iq2_xxs> {
    uint64_t table[256];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 256u; i += 128u) table[i] = grid_iq2_xxs[i];
    }
};
template <> struct CodebookLds<Format::iq2_xs> {
    uint64_t table[512];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 512u; i += 128u) table[i] = grid_iq2_xs[i];
    }
};
template <> struct CodebookLds<Format::iq2_s> {
    uint64_t table[1024];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 1024u; i += 128u) table[i] = grid_iq2_s[i];
    }
};
template <> struct CodebookLds<Format::iq1_s> {
    uint16_t table[2048];
    __device__ __forceinline__ void load(uint32_t tid) {
        for (uint32_t i = tid; i < 2048u; i += 128u) table[i] = grid_iq1_s[i];
    }
};

template <Format F>
__device__ __forceinline__ I32x2 quant_words_lds(INK_GLOBAL_ADDR(uint8_t) block, uint32_t group,
                                                 uint32_t octet, uint32_t meta,
                                                 const CodebookLds<F> &cb) {
    if constexpr (F == Format::iq3_xxs) {
        const uint32_t signs = signed_octet_mask((meta >> (octet * 7)) & 127);
        const auto codes = block + 2 + group * 8 + octet * 2;
        return {int32_t(signed_codebook_word(cb.table[codes[0]], signs)),
                int32_t(signed_codebook_word(cb.table[codes[1]], signs >> 4))};
    } else if constexpr (F == Format::iq1_s) {
        const uint32_t oct = group * 4 + octet;
        const uint32_t m = ink_quant::iq1_s_meta(block, oct);
        const uint32_t code = block[2 + oct] | (((m >> (3 * (oct % 4))) & 7) << 8);
        const ink_quant::Iq1Octet q{cb.table[code], (m & 0x8000) ? -1 : 1, 1.0f};
        return {int32_t(ink_quant::iq1_s_word(q, 0)), int32_t(ink_quant::iq1_s_word(q, 1))};
    } else {
        const auto code = unpack<F>(block, group * 4 + octet);
        const uint64_t g = cb.table[code.grid];
        return {int32_t(signed_codebook_word(uint32_t(g), code.signs & 15)),
                int32_t(signed_codebook_word(uint32_t(g >> 32), code.signs >> 4))};
    }
}
#else
template <Format F> struct CodebookLds {
    __device__ __forceinline__ void load(uint32_t) {}
};
#endif

#if defined(INK_CUDA_ROUTED_S8)
template <Format F, bool Indirect, uint32_t NTiles>
__device__ __forceinline__ void tensor_gu_q8_cuda(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const Q8Group *quant, float *act, const uint32_t *perm,
    Tile tile, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta,
    Q8Group (*staged)[groups_per_block][tensor_width]) {
    constexpr bool iq3 = F == Format::iq3_xxs;
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint32_t output = (blockIdx.x * waves + threadIdx.x / 32) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    F32x8 gate[NTiles]{}, up[NTiles]{};
    if (base) {
        const auto *w0 = base + (output + lane.row(0)) * row_bytes<F>;
        const auto *w1 = base + (output + lane.row(1)) * row_bytes<F>;
        const uint32_t load_token = threadIdx.x % tensor_width;
        const uint32_t load_group = threadIdx.x / tensor_width;
        const bool live = ink_routed_s8::active_column<NTiles>(tile.count, load_token);
        uint32_t load_row[NTiles]{};
        #pragma unroll
        for (uint32_t t = 0; t < NTiles; ++t) {
            if (live) load_row[t] = perm[tile.first + t * tensor_width + load_token] / slots - first;
        }
        for (uint32_t b = 0; b < width / block_cols; ++b) {
            #pragma unroll
            for (uint32_t t = 0; t < NTiles; ++t) {
                const auto *src = quant + load_row[t] * q8_groups + b * groups_per_block;
                staged[t][load_group][load_token] = live ? src[load_group] : Q8Group{};
            }
            __syncthreads();
            const uint8_t *wg[2]{w0 + b * block_bytes<F>, w1 + b * block_bytes<F>};
            const uint8_t *wu[2]{wg[0] + hidden * row_bytes<F>, wg[1] + hidden * row_bytes<F>};
            const float dg[2]{__half2float(__ushort_as_half(uint16_t(le16(wg[0])))),
                              __half2float(__ushort_as_half(uint16_t(le16(wg[1]))))};
            const float du[2]{__half2float(__ushort_as_half(uint16_t(le16(wu[0])))),
                              __half2float(__ushort_as_half(uint16_t(le16(wu[1]))))};
            for (uint32_t g = 0; g < groups_per_block; ++g) {
                const uint32_t mg[2]{iq3 ? le32(wg[0] + 66 + 4 * g) : 0,
                                     iq3 ? le32(wg[1] + 66 + 4 * g) : 0};
                const uint32_t mu[2]{iq3 ? le32(wu[0] + 66 + 4 * g) : 0,
                                     iq3 ? le32(wu[1] + 66 + 4 * g) : 0};
                constexpr uint32_t steps = iq2_q8_scale_cols<F> == 16 && !iq3 ? 1 : 2;
                #pragma unroll
                for (uint32_t first_step = 0; first_step < 2; first_step += steps) {
                    I32x8 ng[NTiles]{}, nu[NTiles]{};
                    #pragma unroll
                    for (uint32_t step = first_step; step < first_step + steps; ++step) {
                        const uint32_t word = lane.k_word();
                        const uint32_t octet = word / 2 + 2 * step;
                        const uint32_t a0g = quant_words<F>(wg[0], g, octet, mg[0])[word % 2];
                        const uint32_t a1g = quant_words<F>(wg[1], g, octet, mg[1])[word % 2];
                        const uint32_t a0u = quant_words<F>(wu[0], g, octet, mu[0])[word % 2];
                        const uint32_t a1u = quant_words<F>(wu[1], g, octet, mu[1])[word % 2];
                        #pragma unroll
                        for (uint32_t t = 0; t < NTiles; ++t) {
                            const auto *x = staged[t][g];
                            const uint32_t b0 = x[lane.b_column(0)].q[4 * step + word];
                            const uint32_t b1 = x[lane.b_column(1)].q[4 * step + word];
                            ink_routed_s8::accumulate(a0g, a1g, b0, b1, ng[t]);
                            ink_routed_s8::accumulate(a0u, a1u, b0, b1, nu[t]);
                        }
                    }
                    const uint32_t octet = g * 4 + 2 * first_step;
                    float sg[2], su[2];
                    #pragma unroll
                    for (uint32_t j = 0; j < 2; ++j) {
                        sg[j] = quant_scale<F>(wg[j], octet, mg[j], dg[j]);
                        su[j] = quant_scale<F>(wu[j], octet, mu[j], du[j]);
                    }
                    #pragma unroll
                    for (uint32_t t = 0; t < NTiles; ++t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            const uint32_t j = lane.c_row_half(i);
                            const float d = staged[t][g][lane.c_column(i)].d;
                            gate[t][i] = fmaf(sg[j] * d, float(ng[t][i]), gate[t][i]);
                            up[t][i] = fmaf(su[j] * d, float(nu[t][i]), up[t][i]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t t = 0; t < NTiles; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t col = lane.c_column(i);
            if (ink_routed_s8::active_column<NTiles>(tile.count, col)) {
                const uint32_t assignment = perm[tile.first + t * tensor_width + col];
                act[assignment * hidden + output + lane.c_row(i)] = base
                    ? situ(gate[t][i], up[t][i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
            }
        }
    }
}
#endif

#if defined(INK_CUDA_ROUTED_S8)
__device__ __forceinline__ void gu_async4(void *dst, const void *src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src));
#else
    *reinterpret_cast<uint32_t *>(dst) = *reinterpret_cast<const uint32_t *>(src);
#endif
}

__device__ __forceinline__ void gu_async16(void *dst, const void *src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src));
#else
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#endif
}

__device__ __forceinline__ void gu_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void gu_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// Per 256-column super-block: the CTA's 64 gate + 64 up rows and up to 2 tiles' activation groups.
// IQ blocks are 2-byte aligned (98 / 82 / 74 / 66 / 50 B), so each row copies the 4-byte-aligned
// window around its block and records the block's offset inside the slot.
constexpr uint32_t gu_stage_rows = 2 * waves * tensor_width;  // 128
constexpr uint32_t gu_slot = 104;                             // >= 98 + 3 rounded up to 4 B words
struct GuStageCuda {
    uint8_t w[2][gu_stage_rows][gu_slot];
    Q8Group x[2][2][groups_per_block][tensor_width];
    uint32_t rows[2 * tensor_width];
};
__device__ __forceinline__ GuStageCuda &gu_stage_cuda() {
    __shared__ __align__(16) GuStageCuda stage;
    return stage;
}

template <Format F, uint32_t NTiles>
__device__ __forceinline__ void gu_stage(GuStageCuda &st, uint32_t buf, const uint8_t *base, uint32_t output,
    uint32_t b, const Q8Group *quant) {
    static_assert(block_bytes<F> + 6 <= gu_slot);
    const uint8_t *lo = base, *hi = base + expert_bytes<F>;
    constexpr uint32_t words = (gu_slot) / 4;
    for (uint32_t u = threadIdx.x; u < gu_stage_rows * words; u += blockDim.x) {
        const uint32_t r = u / words, o = u % words;
        const uint32_t row = r < gu_stage_rows / 2 ? output + r : hidden + output + (r - gu_stage_rows / 2);
        const uint8_t *block = base + row * row_bytes<F> + b * block_bytes<F>;
        const uint8_t *window = reinterpret_cast<const uint8_t *>(reinterpret_cast<uintptr_t>(block) & ~uintptr_t(3));
        const uint8_t *src = window + 4 * o;
        if (src >= block + block_bytes<F>) continue;  // past this block's last word
        uint8_t *dst = st.w[buf][r] + 4 * o;
        if (src >= lo && src + 4 <= hi) {
            gu_async4(dst, src);
        } else {
            for (uint32_t i = 0; i < 4; ++i)
                dst[i] = src + i >= lo && src + i < hi ? src[i] : 0;
        }
    }
    // Activations: per column, 8 consecutive Q8Groups (72 words) into x[t][g][col].
    constexpr uint32_t qwords = sizeof(Q8Group) / 4, col_words = groups_per_block * qwords;
    for (uint32_t u = threadIdx.x; u < NTiles * tensor_width * col_words; u += blockDim.x) {
        const uint32_t c = u / col_words, w = u % col_words;
        const uint32_t t = c / tensor_width, col = c % tensor_width, g = w / qwords, within = w % qwords;
        uint32_t *d = reinterpret_cast<uint32_t *>(&st.x[buf][t][g][col]) + within;
        const uint32_t row = st.rows[c];
        if (row != ~0u)
            gu_async4(d, reinterpret_cast<const uint32_t *>(quant + row * q8_groups + b * groups_per_block) + w);
        else
            *d = 0;
    }
}

// Same tile, K order and arithmetic as `tensor_gu_q8_cuda`, with IQ weights and Q8 activations
// streamed into a double-buffered shared stage by async copies.
template <Format F, bool Indirect, uint32_t NTiles>
__device__ __forceinline__ void tensor_gu_q8_cuda_staged(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const Q8Group *quant, float *act, const uint32_t *perm,
    Tile tile, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta) {
    constexpr bool iq3 = F == Format::iq3_xxs;
    GuStageCuda &st = gu_stage_cuda();
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint32_t block_output = blockIdx.x * waves * tensor_width;
    const uint32_t warp_row = (threadIdx.x / 32) * tensor_width;
    const uint32_t output = block_output + warp_row;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    if (threadIdx.x < NTiles * tensor_width) {
        const uint32_t c = threadIdx.x;
        st.rows[c] = ink_routed_s8::active_column<NTiles>(tile.count, c % tensor_width)
            ? perm[tile.first + c] / slots - first : ~0u;
    }
    __syncthreads();
    F32x8 gate[NTiles]{}, up[NTiles]{};
    if (base) {
        const uint8_t *wbase = reinterpret_cast<const uint8_t *>(base);
        constexpr uint32_t blocks = width / block_cols;
        gu_stage<F, NTiles>(st, 0, wbase, block_output, 0, quant);
        gu_commit();
        for (uint32_t b = 0; b < blocks; ++b) {
            if (b + 1 < blocks) {
                gu_stage<F, NTiles>(st, (b + 1) & 1, wbase, block_output, b + 1, quant);
                gu_commit();
                gu_wait<1>();
            } else {
                gu_wait<0>();
            }
            __syncthreads();
            const uint32_t buf = b & 1;
            const uint8_t *wg[2], *wu[2];
            #pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t r = warp_row + lane.row(h);
                const uintptr_t gblock = reinterpret_cast<uintptr_t>(wbase + (output + lane.row(h)) * row_bytes<F> + b * block_bytes<F>);
                const uintptr_t ublock = gblock + hidden * row_bytes<F>;
                wg[h] = st.w[buf][r] + (gblock & 3);
                wu[h] = st.w[buf][gu_stage_rows / 2 + r] + (ublock & 3);
            }
            const float dg[2]{__half2float(__ushort_as_half(uint16_t(le16(wg[0])))),
                              __half2float(__ushort_as_half(uint16_t(le16(wg[1]))))};
            const float du[2]{__half2float(__ushort_as_half(uint16_t(le16(wu[0])))),
                              __half2float(__ushort_as_half(uint16_t(le16(wu[1]))))};
            for (uint32_t g = 0; g < groups_per_block; ++g) {
                const uint32_t mg[2]{iq3 ? le32(wg[0] + 66 + 4 * g) : 0,
                                     iq3 ? le32(wg[1] + 66 + 4 * g) : 0};
                const uint32_t mu[2]{iq3 ? le32(wu[0] + 66 + 4 * g) : 0,
                                     iq3 ? le32(wu[1] + 66 + 4 * g) : 0};
                constexpr uint32_t steps = iq2_q8_scale_cols<F> == 16 && !iq3 ? 1 : 2;
                #pragma unroll
                for (uint32_t first_step = 0; first_step < 2; first_step += steps) {
                    I32x8 ng[NTiles]{}, nu[NTiles]{};
                    #pragma unroll
                    for (uint32_t step = first_step; step < first_step + steps; ++step) {
                        const uint32_t word = lane.k_word();
                        const uint32_t octet = word / 2 + 2 * step;
                        const uint32_t a0g = quant_words<F>(wg[0], g, octet, mg[0])[word % 2];
                        const uint32_t a1g = quant_words<F>(wg[1], g, octet, mg[1])[word % 2];
                        const uint32_t a0u = quant_words<F>(wu[0], g, octet, mu[0])[word % 2];
                        const uint32_t a1u = quant_words<F>(wu[1], g, octet, mu[1])[word % 2];
                        #pragma unroll
                        for (uint32_t t = 0; t < NTiles; ++t) {
                            const auto *x = st.x[buf][t][g];
                            const uint32_t b0 = x[lane.b_column(0)].q[4 * step + word];
                            const uint32_t b1 = x[lane.b_column(1)].q[4 * step + word];
                            ink_routed_s8::accumulate(a0g, a1g, b0, b1, ng[t]);
                            ink_routed_s8::accumulate(a0u, a1u, b0, b1, nu[t]);
                        }
                    }
                    const uint32_t octet = g * 4 + 2 * first_step;
                    float sg[2], su[2];
                    #pragma unroll
                    for (uint32_t j = 0; j < 2; ++j) {
                        sg[j] = quant_scale<F>(wg[j], octet, mg[j], dg[j]);
                        su[j] = quant_scale<F>(wu[j], octet, mu[j], du[j]);
                    }
                    #pragma unroll
                    for (uint32_t t = 0; t < NTiles; ++t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            const uint32_t j = lane.c_row_half(i);
                            const float d = st.x[buf][t][g][lane.c_column(i)].d;
                            gate[t][i] = fmaf(sg[j] * d, float(ng[t][i]), gate[t][i]);
                            up[t][i] = fmaf(su[j] * d, float(nu[t][i]), up[t][i]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t t = 0; t < NTiles; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t col = lane.c_column(i);
            if (ink_routed_s8::active_column<NTiles>(tile.count, col)) {
                const uint32_t assignment = perm[tile.first + t * tensor_width + col];
                act[assignment * hidden + output + lane.c_row(i)] = base
                    ? situ(gate[t][i], up[t][i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
            }
        }
    }
    __syncthreads(); // the next tile rewrites `rows` and the stage
}
#endif

template <Format F, bool Indirect>
__device__ __forceinline__ void tensor_gu_q8(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const Q8Group *quant, float *act, const uint32_t *perm,
    Tile tile, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta,
    Q8Group (&staged)[groups_per_block][tensor_width], const CodebookLds<F> &cb) {
#if defined(INK_CUDA_ROUTED_S8)
    (void)cb;
    (void)staged;
    tensor_gu_q8_cuda_staged<F, Indirect, 1>(stack, addresses, scales, quant, act, perm, tile,
        first, beta, lbeta, inv_beta, inv_lbeta);
#else
    constexpr bool iq3 = F == Format::iq3_xxs;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t token = lane % tensor_width;
    const uint32_t half = lane / tensor_width;
    const uint32_t frag = half * 8;
    const uint32_t output = (blockIdx.x * waves + threadIdx.x / 32) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    const bool live = token < tile.count;
    const uint32_t assignment = live ? perm[tile.first + token] : 0;
    F32x8 gate{}, up{};
    if (base) {
        const auto w = base + (output + token) * row_bytes<F>;
        const uint32_t load_token = threadIdx.x % tensor_width;
        const uint32_t load_group = threadIdx.x / tensor_width;
        const bool load_live = load_token < tile.count;
        static_assert(groups_per_block * tensor_width == 128);
        const uint32_t load_row = load_live ? perm[tile.first + load_token] / slots - first : 0;
        for (uint32_t b = 0; b < width / block_cols; ++b) {
            const Q8Group *src = quant + load_row * q8_groups + b * groups_per_block;
            staged[load_group][load_token] = load_live ? src[load_group] : Q8Group{};
            __syncthreads();
            const auto wg = w + b * block_bytes<F>;
            const auto wu = wg + hidden * row_bytes<F>;
            const float dg = __half2float(__ushort_as_half(uint16_t(le16(wg))));
            const float du = __half2float(__ushort_as_half(uint16_t(le16(wu))));
            for (uint32_t g = 0; g < groups_per_block; ++g) {
                const uint32_t mg = iq3 ? le32(wg + 66 + 4 * g) : 0;
                const uint32_t mu = iq3 ? le32(wu + 66 + 4 * g) : 0;
                const Q8Group &x = staged[g][token];
                constexpr uint32_t steps = iq2_q8_scale_cols<F> == 16 && !iq3 ? 1 : 2;
                #pragma unroll
                for (uint32_t first_step = 0; first_step < 2; first_step += steps) {
                    I32x8 ng{}, nu{};
                    #pragma unroll
                    for (uint32_t step = first_step; step < first_step + steps; ++step) {
                        const uint32_t octet = half + 2 * step;
                        const WmmaS8Frag v = q8_wmma_words(x, step, half);
                        ng = ink_wmma_s8_native(ink_wmma_prep_s8(quant_words_lds<F>(wg, g, octet, mg, cb)), v, ng);
                        nu = ink_wmma_s8_native(ink_wmma_prep_s8(quant_words_lds<F>(wu, g, octet, mu, cb)), v, nu);
                    }
                    const uint32_t octet = g * 4 + 2 * first_step;
                    const float sg = quant_scale<F>(wg, octet, mg, dg);
                    const float su = quant_scale<F>(wu, octet, mu, du);
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        const int row = int(ink_wmma_row(half, i));
                        gate[i] = fmaf(ink_shfl32(sg, row) * x.d, float(ng[i]), gate[i]);
                        up[i] = fmaf(ink_shfl32(su, row) * x.d, float(nu[i]), up[i]);
                    }
                }
            }
            __syncthreads();
        }
        gate = ink_wmma_finish(gate);
        up = ink_wmma_finish(up);
    }
    if (!live) return;
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        act[assignment * hidden + output + frag + i] = base
            ? situ(gate[i], up[i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
    }
#endif
}
template <Format F, bool Indirect, uint32_t NT>
__device__ __forceinline__ void tensor_gu_q8_multi(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const Q8Group *quant, float *act, const uint32_t *perm,
    Tile tile, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta,
    Q8Group (&staged)[4][4][tensor_width], const CodebookLds<F> &cb) {
#if defined(INK_CUDA_ROUTED_S8)
    (void)staged;
    (void)cb;
    if constexpr (NT == 2) {
        tensor_gu_q8_cuda_staged<F, Indirect, 2>(stack, addresses, scales, quant, act, perm, tile,
            first, beta, lbeta, inv_beta, inv_lbeta);
    } else {
        tensor_gu_q8_cuda_staged<F, Indirect, 2>(stack, addresses, scales, quant, act, perm, tile,
            first, beta, lbeta, inv_beta, inv_lbeta);
        Tile t2{tile.expert, tile.first + 2u * tensor_width, tensor_width};
        tensor_gu_q8_cuda_staged<F, Indirect, 2>(stack, addresses, scales, quant, act, perm, t2,
            first, beta, lbeta, inv_beta, inv_lbeta);
    }
#else
    static_assert(NT == 2 || NT == 4);
    constexpr bool iq3 = F == Format::iq3_xxs;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31;
    const uint32_t token = lane % tensor_width;
    const uint32_t half = lane / tensor_width;
    const uint32_t frag = half * 8;
    const uint32_t output = (blockIdx.x * waves + tid / 32) * tensor_width;
    const auto base = expert_base<Indirect, true>(stack, addresses, tile.expert, expert_bytes<F>);
    uint32_t assign[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        assign[t] = perm[tile.first + t * tensor_width + token];
    }
    F32x8 gate[NT]{}, up[NT]{};
    if (base) {
        const auto w = base + (output + token) * row_bytes<F>;
        // 128 threads = 16 tokens x 4 groups x 2 tiles -> loads 9.2 KB LDS in 1-2 loads/thread.
        const uint32_t load_tok = tid & 15u;
        const uint32_t load_slot = tid >> 4; // 0..7
        const uint32_t load_g = load_slot & 3u;
        const uint32_t load_t0 = load_slot >> 2; // 0..1
        const uint32_t load_row0 = perm[tile.first + load_t0 * tensor_width + load_tok] / slots - first;
        const uint32_t load_row1 = NT == 4
            ? perm[tile.first + (load_t0 + 2u) * tensor_width + load_tok] / slots - first
            : 0u;
        for (uint32_t b = 0; b < width / block_cols; ++b) {
            const auto wg = w + b * block_bytes<F>;
            const auto wu = wg + hidden * row_bytes<F>;
            const float dg = __half2float(__ushort_as_half(uint16_t(le16(wg))));
            const float du = __half2float(__ushort_as_half(uint16_t(le16(wu))));
            #pragma unroll 1
            for (uint32_t g_base = 0; g_base < groups_per_block; g_base += 4u) {
                staged[load_t0][load_g][load_tok] = quant[load_row0 * q8_groups + b * groups_per_block + g_base + load_g];
                if constexpr (NT == 4) {
                    staged[load_t0 + 2u][load_g][load_tok] = quant[load_row1 * q8_groups + b * groups_per_block + g_base + load_g];
                }
                __syncthreads();
                #pragma unroll 1
                for (uint32_t gl = 0; gl < 4u; ++gl) {
                    const uint32_t g = g_base + gl;
                    const uint32_t mg = iq3 ? le32(wg + 66 + 4 * g) : 0;
                    const uint32_t mu = iq3 ? le32(wu + 66 + 4 * g) : 0;
                    constexpr uint32_t steps = iq2_q8_scale_cols<F> == 16 && !iq3 ? 1 : 2;
                    #pragma unroll 1
                    for (uint32_t first_step = 0; first_step < 2; first_step += steps) {
                        const uint32_t octet_base = g * 4 + 2 * first_step;
                        WmmaS8Frag wg_i8[steps];
                        #pragma unroll
                        for (uint32_t s = 0; s < steps; ++s) {
                            wg_i8[s] = ink_wmma_prep_s8(quant_words_lds<F>(wg, g, half + 2 * (first_step + s), mg, cb));
                        }
                        const float sg = quant_scale<F>(wg, octet_base, mg, dg);
                        float gscale[8];
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) gscale[i] = ink_shfl32(sg, int(ink_wmma_row(half, i)));
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            const Q8Group &xt = staged[t][gl][token];
                            I32x8 ng{};
                            #pragma unroll
                            for (uint32_t s = 0; s < steps; ++s) {
                                ng = ink_wmma_s8_native(wg_i8[s], q8_wmma_words(xt, first_step + s, half), ng);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < 8; ++i) {
                                gate[t][i] = fmaf(gscale[i] * xt.d, float(ng[i]), gate[t][i]);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }

                        WmmaS8Frag wu_i8[steps];
                        #pragma unroll
                        for (uint32_t s = 0; s < steps; ++s) {
                            wu_i8[s] = ink_wmma_prep_s8(quant_words_lds<F>(wu, g, half + 2 * (first_step + s), mu, cb));
                        }
                        const float su = quant_scale<F>(wu, octet_base, mu, du);
                        float uscale[8];
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) uscale[i] = ink_shfl32(su, int(ink_wmma_row(half, i)));
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            const Q8Group &xt = staged[t][gl][token];
                            I32x8 nu{};
                            #pragma unroll
                            for (uint32_t s = 0; s < steps; ++s) {
                                nu = ink_wmma_s8_native(wu_i8[s], q8_wmma_words(xt, first_step + s, half), nu);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < 8; ++i) {
                                up[t][i] = fmaf(uscale[i] * xt.d, float(nu[i]), up[t][i]);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    const float scale = scales ? scales[tile.expert] : 1.0f;
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        const F32x8 g_out = ink_wmma_finish(gate[t]);
        const F32x8 u_out = ink_wmma_finish(up[t]);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            act[assign[t] * hidden + output + frag + i] = base
                ? situ(g_out[i], u_out[i], scale, beta, lbeta, inv_beta, inv_lbeta) : invalid_number();
        }
    }
#endif
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_route_quantize_q8(
    const float *arena, Rows rows, uint32_t first, const uint32_t *counts, Q8Group *quant) {
    if (counts[1] == 0) return;
    constexpr uint32_t threads_per_group = 8;
    const uint32_t group = blockIdx.x * (128 / threads_per_group) + threadIdx.x / threads_per_group;
    if (group >= q8_groups) return;
    const uint32_t part = threadIdx.x % threads_per_group;
    const uint32_t token = blockIdx.y;
    const float *p = arena + rows.x + int64_t(first + token) * rows.stride + group * q8_group_width;
    quantize_q8_part(p, quant[token * q8_groups + group], part);
}

#define MATRIX_Q8(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_q8_gu_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const Q8Group *quant, float *act, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        if (blockIdx.y >= counts[1]) return; \
        __shared__ Q8Group staged[groups_per_block][tensor_width]; \
        __shared__ CodebookLds<Format::format> cb; \
        cb.load(threadIdx.x); \
        __syncthreads(); \
        launch_tiles<bounded>(counts[1], [&](uint32_t y) { \
            tensor_gu_q8<Format::format, indirect>(stack, addresses, scales, quant, act, perm, tiles[sparse_capacity + y], \
                first, beta, lbeta, inv_beta, inv_lbeta, staged, cb); \
        }); \
    }
#define MATRIX_Q8_FORMAT(format) \
    MATRIX_Q8(format, direct, false, , false) MATRIX_Q8(format, indirect, true, , false) \
    MATRIX_Q8(format, direct, false, _bounded, true) MATRIX_Q8(format, indirect, true, _bounded, true)
MATRIX_Q8_FORMAT(iq2_xxs)
MATRIX_Q8_FORMAT(iq2_xs)
MATRIX_Q8_FORMAT(iq2_s)
MATRIX_Q8_FORMAT(iq3_xxs)
MATRIX_Q8_FORMAT(iq1_s)
#undef MATRIX_Q8_FORMAT
#undef MATRIX_Q8

#define MATRIX_Q8_PAIR(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_q8_gu_##format##_##mode##_pair( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const Q8Group *quant, float *act, uint32_t first, float beta, float lbeta, float inv_beta, float inv_lbeta, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity, uint32_t matrix_capacity) { \
        if (blockIdx.y >= counts[2]) return; \
        union SharedQ8 { \
            Q8Group multi[4][4][tensor_width]; \
            Q8Group single[groups_per_block][tensor_width]; \
        }; \
        __shared__ SharedQ8 staged; \
        __shared__ CodebookLds<Format::format> cb; \
        cb.load(threadIdx.x); \
        __syncthreads(); \
        const auto *m = tiles + sparse_capacity; \
        const auto *gu = reinterpret_cast<const uint32_t *>(m + matrix_capacity); \
        launch_tiles<true>(counts[2], [&](uint32_t y) { \
            const uint32_t job = gu[y]; \
            const uint32_t base_tile = job >> 2; \
            const uint32_t take = (job & 3u) + 1u; \
            if (take == 4u) \
                tensor_gu_q8_multi<Format::format, indirect, 4>(stack, addresses, scales, quant, act, perm, m[base_tile], \
                    first, beta, lbeta, inv_beta, inv_lbeta, staged.multi, cb); \
            else if (take == 2u) \
                tensor_gu_q8_multi<Format::format, indirect, 2>(stack, addresses, scales, quant, act, perm, m[base_tile], \
                    first, beta, lbeta, inv_beta, inv_lbeta, staged.multi, cb); \
            else \
                tensor_gu_q8<Format::format, indirect>(stack, addresses, scales, quant, act, perm, m[base_tile], \
                    first, beta, lbeta, inv_beta, inv_lbeta, staged.single, cb); \
        }); \
    }
#define MATRIX_Q8_PAIR_FORMAT(format) \
    MATRIX_Q8_PAIR(format, direct, false) MATRIX_Q8_PAIR(format, indirect, true)
MATRIX_Q8_PAIR_FORMAT(iq2_xxs)
MATRIX_Q8_PAIR_FORMAT(iq2_xs)
MATRIX_Q8_PAIR_FORMAT(iq2_s)
MATRIX_Q8_PAIR_FORMAT(iq3_xxs)
MATRIX_Q8_PAIR_FORMAT(iq1_s)
#undef MATRIX_Q8_PAIR_FORMAT
#undef MATRIX_Q8_PAIR

#define MATRIX_DOWN(format, mode, indirect, suffix, bounded) \
    extern "C" __global__ __launch_bounds__(128) void k_wmma_down_##format##_##mode##suffix( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *act, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        launch_tiles<bounded>(counts[1], [=](uint32_t y) { \
            tensor_down<Down::format, indirect>(stack, addresses, act, out, perm, tiles[sparse_capacity + y]); \
        }); \
    }
#define MATRIX_DOWN_FORMAT(format) \
    MATRIX_DOWN(format, direct, false, , false) MATRIX_DOWN(format, indirect, true, , false) \
    MATRIX_DOWN(format, direct, false, _bounded, true) MATRIX_DOWN(format, indirect, true, _bounded, true)
MATRIX_DOWN_FORMAT(nvfp4)
MATRIX_DOWN_FORMAT(iq4_nl)
MATRIX_DOWN_FORMAT(q2_0)
#undef MATRIX_DOWN_FORMAT
#undef MATRIX_DOWN

namespace {

__device__ __forceinline__ float routed_sum(const float *scales, const float *values,
                                          const float *routes, uint32_t *failed) {
    float sum;
    const bool valid = routed_fold<width>(scales, values, routes, sum);
    if (ink_ballot32(!valid) && (threadIdx.x & 31) == 0) atomicOr(failed, 1u);
    return valid ? sum : invalid_number();
}

} // namespace

extern "C" __global__ __launch_bounds__(128) void k_routed_reduce(
    const float *scales, const float *down, float *arena, uint32_t *failed, Rows rows) {
    const uint32_t token = blockIdx.y;
    const uint32_t col = blockIdx.x * 128 + threadIdx.x;
    const int64_t delta = int64_t(token) * rows.stride;
    arena[rows.y + delta + col] = routed_sum(scales, down + token * slots * width + col,
                                           arena + rows.routes + delta, failed);
}

extern "C" __global__ __launch_bounds__(128) void k_routed_reduce_post(
    const float *scales, const float *down, float *arena, uint32_t *failed, Rows rows,
    const uint8_t *pb, float *cs, PostOffsets post) {
    const uint32_t col = blockIdx.x * 128 + threadIdx.x;
    const float sum = routed_sum(scales, down + col, arena + rows.routes, failed);
    arena[rows.y + col] = sum;
    moe_post_channel(cs + post.history + 3 * col,
                     reinterpret_cast<const float *>(pb + post.convw) + 4 * col,
                     arena[post.residual + col], arena + post.out + col, sum);
}

template <uint32_t Tokens>
__device__ __forceinline__ void routed_reduce_post_prefix_static(
    const float *__restrict__ scales, const float *__restrict__ down,
    float *__restrict__ arena, uint32_t *__restrict__ failed, Rows rows,
    const uint8_t *__restrict__ pb, float *__restrict__ cs, PostOffsets post,
    VerifierPrefix prefix) {
    static_assert(Tokens >= 2 && Tokens <= 4 && Tokens * slots <= 32);
    const uint32_t lane = threadIdx.x;
    const uint32_t col = blockIdx.x * 32u + lane;
    float my_sc = 1.0f, my_w = 0.0f;
    bool my_ok = true;
    if (lane < Tokens * slots) {
        const uint32_t lt = lane / slots;
        const uint32_t ls = lane % slots;
        const float *rptr = arena + int64_t(rows.routes) + int64_t(lt) * rows.stride;
        const float id = rptr[ls];
        if (pruned_route(id) && rptr[slots + ls] == 0.0f) {
            my_ok = true;
            my_sc = 0.0f;
            my_w = 0.0f;
        } else {
            my_ok = valid_route(id);
            for (uint32_t p = 0; p < ls; ++p) {
                if (!pruned_route(rptr[p])) my_ok &= (id != rptr[p]);
            }
            if (my_ok) {
                if (scales) my_sc = scales[uint32_t(id)];
                my_w = rptr[slots + ls];
            }
        }
    }
    const uint32_t bad_mask = ink_ballot32(!my_ok);

    // Preload all Tokens x 8 down values & accumulate in parallel across tokens.
    float ys[Tokens];
    bool any_bad = false;
    #pragma unroll
    for (uint32_t t = 0; t < Tokens; ++t) {
        const bool tok_ok = ((bad_mask >> (t * slots)) & 0xFFu) == 0u;
        float sum = 0.0f;
        bool any = false;
        if (tok_ok) {
            const float *dp = down + t * slots * width + col;
            #pragma unroll
            for (uint32_t s = 0; s < slots; ++s) {
                const int src_lane = int(t * slots + s);
                const float sc = ink_shfl32(my_sc, src_lane);
                const float wt = ink_shfl32(my_w, src_lane);
                if (wt == 0.0f) continue;
                const float d = dp[s * width];
                const float weighted = (scales ? d * sc : d) * wt;
                sum = any ? sum + weighted : weighted;
                any = true;
            }
        }
        const bool ok = tok_ok && any && isfinite(sum);
        any_bad |= !ok;
        ys[t] = ok ? sum : invalid_number();
    }
    if (ink_ballot32(any_bad) && lane == 0) atomicOr(failed, 1u);

    float *h = cs + post.history + 3u * col;
    const float *w = reinterpret_cast<const float *>(pb + post.convw) + 4u * col;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    #pragma unroll
    for (uint32_t t = 0; t < Tokens; ++t) {
        const int64_t delta = int64_t(t) * rows.stride;
        const float y = ys[t];
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        if (prefix && t + 3u < Tokens) prefix.record(post.history / 3u + col, t, y);
        if (t + 1u == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        arena[int64_t(post.out) + delta + col] =
            moe_post_output(arena[int64_t(post.residual) + delta + col], y, conv);
    }
    if (!prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}

// Fused multi-token MoE reduce + chronological 4-tap post-conv + verifier prefix journal.
// Replaces k_routed_reduce + k_moe_post_chunk_prefix on verify rows without MoE hooks.
// Grid: (E / 32, 1, 1), block: 32.
extern "C" __global__ __launch_bounds__(32) void k_routed_reduce_post_prefix(
    const float *__restrict__ scales, const float *__restrict__ down,
    float *__restrict__ arena, uint32_t *__restrict__ failed, Rows rows,
    const uint8_t *__restrict__ pb, float *__restrict__ cs, PostOffsets post,
    uint32_t tokens, uint32_t prefix_lo, uint32_t prefix_hi, uint32_t prefix_keep) {
    const VerifierPrefix prefix{prefix_lo, prefix_hi, prefix_keep};
    switch (tokens) {
        case 2: routed_reduce_post_prefix_static<2>(scales, down, arena, failed, rows, pb, cs, post, prefix); return;
        case 3: routed_reduce_post_prefix_static<3>(scales, down, arena, failed, rows, pb, cs, post, prefix); return;
        case 4: routed_reduce_post_prefix_static<4>(scales, down, arena, failed, rows, pb, cs, post, prefix); return;
        default: break;
    }
    const uint32_t col = blockIdx.x * 32u + threadIdx.x;
    float *h = cs + post.history + 3u * col;
    const float *w = reinterpret_cast<const float *>(pb + post.convw) + 4u * col;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint32_t token = 0; token < tokens; ++token) {
        const int64_t delta = int64_t(token) * rows.stride;
        const float y = routed_sum(scales, down + token * slots * width + col,
                                   arena + int64_t(rows.routes) + delta, failed);
        const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * y;
        h0 = h1; h1 = h2; h2 = y;
        if (prefix && token + 3u < tokens) prefix.record(post.history / 3u + col, token, y);
        if (token + 1u == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        arena[int64_t(post.out) + delta + col] =
            moe_post_output(arena[int64_t(post.residual) + delta + col], y, conv);
    }
    if (!prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}

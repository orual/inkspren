#include "decode_common.h"
#include "routed_down_q8_layout.h"
#include "routed_q8.h"
#include "cuda_routed_s8.h"

namespace {
using namespace ink_routed_gu;

constexpr uint32_t q8_groups = hidden / q8_group_width;
constexpr uint32_t matrix_width = 16;
constexpr uint32_t waves = 4;
static_assert(hidden % 128 == 0 && width % (matrix_width * waves) == 0);

template <Down F, class Ptr>
__device__ __forceinline__ I32x2 down_fragment(Ptr block, uint32_t start) {
    return {int(down_q8_word<F>(block, start)), int(down_q8_word<F>(block, start + 1))};
}

#if defined(INK_CUDA_ROUTED_S8)
template <Down F, bool Indirect, uint32_t NTiles>
__device__ __forceinline__ void project_cuda(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, const Tile (&tiles)[NTiles]) {
    constexpr uint32_t bytes = down_block_bytes<F>;
    constexpr bool block_scale = F != Down::nvfp4;
    constexpr uint32_t groups_per_block = down_block_cols<F> / q8_group_width;
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint32_t first_row = (blockIdx.x * waves + threadIdx.x / 32) * matrix_width;
    const auto *base = Indirect
        ? reinterpret_cast<const uint8_t *>(addresses[tiles[0].expert].down)
        : stack + tiles[0].expert * width * down_row_bytes<F>;
    const Q8Group *inputs[NTiles][2]{};
    const Q8Group *outputs[NTiles][4]{};
    uint32_t assignment[NTiles][4]{};
    #pragma unroll
    for (uint32_t t = 0; t < NTiles; ++t) {
        #pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t col = lane.b_column(h);
            if (ink_routed_s8::active_column<NTiles>(tiles[t].count, col))
                inputs[t][h] = q8 + perm[tiles[t].first + col] * q8_groups;
        }
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t col = lane.token(j);
            if (ink_routed_s8::active_column<NTiles>(tiles[t].count, col)) {
                assignment[t][j] = perm[tiles[t].first + col];
                outputs[t][j] = q8 + assignment[t][j] * q8_groups;
            }
        }
    }
    F32x8 values[NTiles]{};
    if (base) {
        const uint8_t *weights[2]{base + (first_row + lane.row(0)) * down_row_bytes<F>,
                                  base + (first_row + lane.row(1)) * down_row_bytes<F>};
        for (uint32_t k = 0; k < q8_groups; ++k) {
            const uint8_t *blocks[2]{weights[0] + (k / groups_per_block) * bytes,
                                     weights[1] + (k / groups_per_block) * bytes};
            constexpr uint32_t steps = block_scale ? 2 : 1;
            #pragma unroll
            for (uint32_t first = 0; first < 2; first += steps) {
                I32x8 dots[NTiles]{};
                #pragma unroll
                for (uint32_t step = first; step < first + steps; ++step) {
                    const uint32_t xword = 4 * step + lane.k_word();
                    const uint32_t wword = (k % groups_per_block) * 8 + xword;
                    const uint32_t a0 = down_q8_word<F>(blocks[0], wword);
                    const uint32_t a1 = down_q8_word<F>(blocks[1], wword);
                    #pragma unroll
                    for (uint32_t t = 0; t < NTiles; ++t) {
                        const uint32_t b0 = inputs[t][0] ? inputs[t][0][k].q[xword] : 0;
                        const uint32_t b1 = inputs[t][1] ? inputs[t][1][k].q[xword] : 0;
                        ink_routed_s8::accumulate(a0, a1, b0, b1, dots[t]);
                    }
                }
                const uint32_t sub = (k % 2) * 2 + first;
                float dw[2];
                #pragma unroll
                for (uint32_t r = 0; r < 2; ++r) {
                    dw[r] = block_scale ? __half2float(__ushort_as_half(uint16_t(le16(blocks[r]))))
                                : nvfp4_scale(blocks[r][sub]);
                }
                #pragma unroll
                for (uint32_t t = 0; t < NTiles; ++t) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        const auto *x = outputs[t][lane.c_token_slot(i)];
                        const float d = x ? x[k].d : 0.0f;
                        values[t][i] += (float(dots[t][i]) * dw[lane.c_row_half(i)]) * d;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < NTiles; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t j = lane.c_token_slot(i);
            if (outputs[t][j])
                out[assignment[t][j] * width + first_row + lane.c_row(i)] =
                    base ? values[t][i] : __int_as_float(0x7fc00000);
        }
    }
}
#endif

#if defined(INK_CUDA_ROUTED_S8)
__device__ __forceinline__ void async_copy(void *dst, const void *src, uint32_t bytes) {
#if __CUDA_ARCH__ >= 800
    const uint32_t d = uint32_t(__cvta_generic_to_shared(dst));
    if (bytes == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
    else if (bytes == 8) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(d), "l"(src));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(d), "l"(src));
#else
    if (bytes == 16) *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
    else if (bytes == 8) *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(src);
    else *reinterpret_cast<uint32_t *>(dst) = *reinterpret_cast<const uint32_t *>(src);
#endif
}

__device__ __forceinline__ void async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ uint32_t copy_unit(unsigned long align) {
    return (align & 15) == 0 ? 16 : (align & 7) == 0 ? 8 : (align & 3) == 0 ? 4 : 2;
}

// 128-column K chunks (4 Q8 groups) of the CTA's 64 down rows and of up to 32 activation columns.
constexpr uint32_t chunk_groups = 4, chunk_cols = chunk_groups * q8_group_width;
constexpr uint32_t stage_rows = waves * matrix_width;
static_assert(q8_groups % chunk_groups == 0);
template <Down F> constexpr uint32_t chunk_bytes = chunk_cols / down_block_cols<F> * down_block_bytes<F>;
struct DownStage {
    uint8_t w[2][stage_rows * 72];               // max chunk_bytes (nvfp4 / iq4_nl)
    Q8Group x[2][2 * matrix_width][chunk_groups];
};

template <Down F, uint32_t NTiles>
__device__ __forceinline__ void stage_down(DownStage &st, uint32_t buf, const uint8_t *rows, uint32_t wunit,
    const Q8Group *q8, const uint32_t *cols, uint32_t xunit, uint32_t chunk) {
    constexpr uint32_t bytes = chunk_bytes<F>;
    static_assert(bytes <= 72);
    const uint8_t *src = rows + chunk * bytes;
    if (wunit >= 4) {
        const uint32_t units = bytes / wunit;
        for (uint32_t u = threadIdx.x; u < stage_rows * units; u += blockDim.x) {
            const uint32_t r = u / units, o = u % units;
            async_copy(st.w[buf] + r * bytes + o * wunit, src + r * down_row_bytes<F> + o * wunit, wunit);
        }
    } else {
        constexpr uint32_t units = bytes / 2;
        for (uint32_t u = threadIdx.x; u < stage_rows * units; u += blockDim.x) {
            const uint32_t r = u / units, o = u % units;
            *reinterpret_cast<uint16_t *>(st.w[buf] + r * bytes + o * 2) =
                *reinterpret_cast<const uint16_t *>(src + r * down_row_bytes<F> + o * 2);
        }
    }
    constexpr uint32_t col_bytes = chunk_groups * sizeof(Q8Group);  // 144
    const uint32_t units = col_bytes / xunit;
    for (uint32_t u = threadIdx.x; u < NTiles * matrix_width * units; u += blockDim.x) {
        const uint32_t c = u / units, o = u % units;
        uint8_t *d = reinterpret_cast<uint8_t *>(&st.x[buf][c][0]) + o * xunit;
        if (cols[c] != ~0u)
            async_copy(d, reinterpret_cast<const uint8_t *>(q8 + cols[c] * q8_groups + chunk * chunk_groups) + o * xunit, xunit);
        else
            for (uint32_t i = 0; i < xunit; i += 4) *reinterpret_cast<uint32_t *>(d + i) = 0;
    }
}

// One shared stage and column list per CTA, shared by the 1- and 2-tile variants.
struct DownShared {
    DownStage stage;
    uint32_t cols[2 * matrix_width];
};
__device__ __forceinline__ DownShared &down_shared() {
    __shared__ __align__(16) DownShared shared;
    return shared;
}

// Same tile, K order and arithmetic as `project_cuda`, with weights and Q8 activations streamed into
// a double-buffered shared stage by coalesced async copies.
template <Down F, bool Indirect, uint32_t NTiles>
__device__ __forceinline__ void project_cuda_staged(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, const Tile (&tiles)[NTiles]) {
    DownStage &st = down_shared().stage;
    uint32_t *cols = down_shared().cols;
    constexpr uint32_t bytes = down_block_bytes<F>;
    constexpr bool block_scale = F != Down::nvfp4;
    constexpr uint32_t groups_per_block = down_block_cols<F> / q8_group_width;
    const ink_routed_s8::Layout lane{threadIdx.x & 31};
    const uint32_t block_row = blockIdx.x * stage_rows;
    const uint32_t warp_row = (threadIdx.x / 32) * matrix_width;
    const auto *base = Indirect
        ? reinterpret_cast<const uint8_t *>(addresses[tiles[0].expert].down)
        : stack + tiles[0].expert * width * down_row_bytes<F>;
    if (threadIdx.x < NTiles * matrix_width) {
        const uint32_t t = threadIdx.x / matrix_width, col = threadIdx.x % matrix_width;
        cols[threadIdx.x] = ink_routed_s8::active_column<NTiles>(tiles[t].count, col)
            ? perm[tiles[t].first + col] : ~0u;
    }
    __syncthreads();
    F32x8 values[NTiles]{};
    if (base) {
        const uint8_t *rows = base + block_row * down_row_bytes<F>;
        const uint32_t wunit = copy_unit(reinterpret_cast<unsigned long>(rows) | down_row_bytes<F> | chunk_bytes<F>);
        const uint32_t xunit = copy_unit(reinterpret_cast<unsigned long>(q8) | (q8_groups * sizeof(Q8Group)) | 144);
        constexpr uint32_t chunks = q8_groups / chunk_groups;
        stage_down<F, NTiles>(st, 0, rows, wunit, q8, cols, xunit < 4 ? 4 : xunit, 0);
        async_commit();
        for (uint32_t ch = 0; ch < chunks; ++ch) {
            if (ch + 1 < chunks) {
                stage_down<F, NTiles>(st, (ch + 1) & 1, rows, wunit, q8, cols, xunit < 4 ? 4 : xunit, ch + 1);
                async_commit();
                async_wait<1>();
            } else {
                async_wait<0>();
            }
            __syncthreads();
            const uint32_t buf = ch & 1;
            const uint8_t *wrow[2]{st.w[buf] + (warp_row + lane.row(0)) * chunk_bytes<F>,
                                   st.w[buf] + (warp_row + lane.row(1)) * chunk_bytes<F>};
            #pragma unroll
            for (uint32_t kl = 0; kl < chunk_groups; ++kl) {
                const uint32_t k = ch * chunk_groups + kl;
                const uint8_t *blocks[2]{wrow[0] + (kl / groups_per_block) * bytes,
                                         wrow[1] + (kl / groups_per_block) * bytes};
                constexpr uint32_t steps = block_scale ? 2 : 1;
                #pragma unroll
                for (uint32_t first = 0; first < 2; first += steps) {
                    I32x8 dots[NTiles]{};
                    #pragma unroll
                    for (uint32_t step = first; step < first + steps; ++step) {
                        const uint32_t xword = 4 * step + lane.k_word();
                        const uint32_t wword = (k % groups_per_block) * 8 + xword;
                        const uint32_t a0 = down_q8_word<F>(blocks[0], wword);
                        const uint32_t a1 = down_q8_word<F>(blocks[1], wword);
                        #pragma unroll
                        for (uint32_t t = 0; t < NTiles; ++t) {
                            const uint32_t b0 = st.x[buf][t * matrix_width + lane.b_column(0)][kl].q[xword];
                            const uint32_t b1 = st.x[buf][t * matrix_width + lane.b_column(1)][kl].q[xword];
                            ink_routed_s8::accumulate(a0, a1, b0, b1, dots[t]);
                        }
                    }
                    const uint32_t sub = (k % 2) * 2 + first;
                    float dw[2];
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; ++r) {
                        dw[r] = block_scale ? __half2float(__ushort_as_half(uint16_t(le16(blocks[r]))))
                                            : nvfp4_scale(blocks[r][sub]);
                    }
                    #pragma unroll
                    for (uint32_t t = 0; t < NTiles; ++t) {
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            const float d = st.x[buf][t * matrix_width + lane.c_column(i)][kl].d;
                            values[t][i] += (float(dots[t][i]) * dw[lane.c_row_half(i)]) * d;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < NTiles; ++t) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t c = cols[t * matrix_width + lane.c_column(i)];
            if (c != ~0u)
                out[c * width + block_row + warp_row + lane.c_row(i)] = base ? values[t][i] : __int_as_float(0x7fc00000);
        }
    }
    __syncthreads(); // the next tile rewrites `cols` and the stage
}
#endif

template <Down F, bool Indirect>
__device__ __forceinline__ void project(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, Tile tile) {
#if defined(INK_CUDA_ROUTED_S8)
    const Tile tiles[1]{tile};
    project_cuda_staged<F, Indirect>(stack, addresses, q8, out, perm, tiles);
#else
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t column = lane % matrix_width;
    const uint32_t plane = lane / matrix_width;
    const uint32_t first_row = (blockIdx.x * waves + threadIdx.x / 32) * matrix_width;
    const bool live = column < tile.count;
    const uint32_t assignment = live ? perm[tile.first + column] : 0;
    const auto base = Indirect
        ? as_global_ptr<uint8_t>(addresses[tile.expert].down)
        : as_global_ptr<uint8_t>(stack + tile.expert * width * down_row_bytes<F>);
    F32x8 values{};
    if (base) {
        const auto w = base + (first_row + column) * down_row_bytes<F>;
        const auto *x = q8 + assignment * q8_groups;
        for (uint32_t k = 0; k < q8_groups; ++k) {
            constexpr uint32_t bytes = down_block_bytes<F>;
            constexpr uint32_t groups_per_block = down_block_cols<F> / q8_group_width;
            const float d = live ? x[k].d : 0.0f;
            if constexpr (F != Down::nvfp4) {
                const auto block = w + (k / groups_per_block) * bytes;
                const uint32_t word = (k % groups_per_block) * 8 + plane * 2;
                const WmmaS8Frag a0 = ink_wmma_prep_s8(down_fragment<F>(block, word));
                const WmmaS8Frag a1 = ink_wmma_prep_s8(down_fragment<F>(block, word + 4));
                const WmmaS8Frag b0 = live ? q8_wmma_words(x[k], 0, plane) : WmmaS8Frag{};
                const WmmaS8Frag b1 = live ? q8_wmma_words(x[k], 1, plane) : WmmaS8Frag{};
                const auto dots = ink_wmma_s8_native(a1, b1, ink_wmma_s8_native(a0, b0, I32x8{}));
                const float my_dw = __half2float(__ushort_as_half(uint16_t(le16(block))));
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    const float dw = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
                    values[i] += (float(dots[i]) * dw) * d;
                }
            } else {
                const auto block = w + (k / 2) * bytes;
                #pragma unroll
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t sub = (k % 2) * 2 + half;
                    const WmmaS8Frag a = ink_wmma_prep_s8(down_fragment<F>(block, sub * 4 + plane * 2));
                    const WmmaS8Frag b = live ? q8_wmma_words(x[k], half, plane) : WmmaS8Frag{};
                    const auto dots = ink_wmma_s8_native(a, b, I32x8{});
                    const float my_dw = nvfp4_scale(block[sub]);
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        const float dw = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
                        values[i] += (float(dots[i]) * dw) * d;
                    }
                }
            }
        }
        values = ink_wmma_finish(values);
    }
    if (live) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            out[assignment * width + first_row + plane * 8 + i] =
                base ? values[i] : __int_as_float(0x7fc00000);
        }
    }
#endif
}
template <Down F, bool Indirect, uint32_t NT>
__device__ __forceinline__ void project_multi(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, const Tile *matrix, uint32_t base_tile,
    Q8Group (&staged)[4][4][matrix_width]) {
#if defined(INK_CUDA_ROUTED_S8)
    (void)staged;
    if constexpr (NT == 2) {
        const Tile tiles[2]{matrix[base_tile], matrix[base_tile + 1]};
        project_cuda_staged<F, Indirect>(stack, addresses, q8, out, perm, tiles);
    } else if constexpr (NT == 3) {
        const Tile pair[2]{matrix[base_tile], matrix[base_tile + 1]};
        project_cuda_staged<F, Indirect>(stack, addresses, q8, out, perm, pair);
        const Tile rem[1]{matrix[base_tile + 2]};
        project_cuda_staged<F, Indirect>(stack, addresses, q8, out, perm, rem);
    } else {
        const Tile pair0[2]{matrix[base_tile], matrix[base_tile + 1]};
        project_cuda_staged<F, Indirect>(stack, addresses, q8, out, perm, pair0);
        const Tile pair1[2]{matrix[base_tile + 2], matrix[base_tile + 3]};
        project_cuda_staged<F, Indirect>(stack, addresses, q8, out, perm, pair1);
    }
#else
    static_assert(NT >= 2 && NT <= 4 && q8_groups % 4 == 0);
    const Tile first_tile = matrix[base_tile];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t column = lane & 15u;
    const uint32_t plane = lane >> 4;
    const uint32_t first_row = (blockIdx.x * waves + (tid >> 5)) * matrix_width;
    const auto base = Indirect
        ? as_global_ptr<uint8_t>(addresses[first_tile.expert].down)
        : as_global_ptr<uint8_t>(stack + first_tile.expert * width * down_row_bytes<F>);

    uint32_t assignments[NT];
    #pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        assignments[t] = perm[first_tile.first + t * matrix_width + column];
    }

    F32x8 values[NT]{};
    if (base) {
        const auto w = base + (first_row + column) * down_row_bytes<F>;
        const uint32_t load_tok = tid & 15u;
        const uint32_t load_slot = tid >> 4; // 0..7
        const uint32_t load_kg = load_slot & 3u;
        const uint32_t load_t0 = load_slot >> 2; // 0..1
        const uint32_t load_a0 = perm[first_tile.first + load_t0 * matrix_width + load_tok];
        const uint32_t load_a1 = (NT == 4 || (NT == 3 && load_t0 == 0))
            ? perm[first_tile.first + (load_t0 + 2u) * matrix_width + load_tok]
            : 0u;

        constexpr uint32_t bytes = down_block_bytes<F>;
        for (uint32_t k_base = 0; k_base < q8_groups; k_base += 4u) {
            staged[load_kg][load_t0][load_tok] = q8[load_a0 * q8_groups + k_base + load_kg];
            if constexpr (NT == 4) {
                staged[load_kg][load_t0 + 2u][load_tok] = q8[load_a1 * q8_groups + k_base + load_kg];
            } else if constexpr (NT == 3) {
                if (load_t0 == 0) {
                    staged[load_kg][2u][load_tok] = q8[load_a1 * q8_groups + k_base + load_kg];
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t kg = 0; kg < 4u; ++kg) {
                const uint32_t k = k_base + kg;
                if constexpr (F != Down::nvfp4) {
                    constexpr uint32_t groups_per_block = down_block_cols<F> / q8_group_width;
                    const auto block = w + (k / groups_per_block) * bytes;
                    const uint32_t word = (k % groups_per_block) * 8 + plane * 2;
                    const WmmaS8Frag a0 = ink_wmma_prep_s8(down_fragment<F>(block, word));
                    const WmmaS8Frag a1 = ink_wmma_prep_s8(down_fragment<F>(block, word + 4));
                    const float my_dw = __half2float(__ushort_as_half(uint16_t(le16(block))));
                    float dw[8];
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) dw[i] = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
                    #pragma unroll
                    for (uint32_t t = 0; t < NT; ++t) {
                        const Q8Group &xt = staged[kg][t][column];
                        const auto dots = ink_wmma_s8_native(a1, q8_wmma_words(xt, 1, plane),
                            ink_wmma_s8_native(a0, q8_wmma_words(xt, 0, plane), I32x8{}));
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) {
                            values[t][i] = fmaf(float(dots[i]) * dw[i], xt.d, values[t][i]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                } else {
                    const auto block = w + (k / 2) * bytes;
                    #pragma unroll 1
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t sub = (k % 2) * 2 + half;
                        const WmmaS8Frag a = ink_wmma_prep_s8(down_fragment<F>(block, sub * 4 + plane * 2));
                        const float my_dw = nvfp4_scale(block[sub]);
                        float dw[8];
                        #pragma unroll
                        for (uint32_t i = 0; i < 8; ++i) dw[i] = ink_shfl32(my_dw, int(ink_wmma_row(plane, i)));
                        #pragma unroll
                        for (uint32_t t = 0; t < NT; ++t) {
                            const Q8Group &xt = staged[kg][t][column];
                            const auto dots = ink_wmma_s8_native(a, q8_wmma_words(xt, half, plane), I32x8{});
                            #pragma unroll
                            for (uint32_t i = 0; i < 8; ++i) {
                                values[t][i] = fmaf(float(dots[i]) * dw[i], xt.d, values[t][i]);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (uint32_t rhs = 0; rhs < NT; ++rhs) {
        const F32x8 v = ink_wmma_finish(values[rhs]);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            out[assignments[rhs] * width + first_row + plane * 8 + i] =
                base ? v[i] : __int_as_float(0x7fc00000);
        }
    }
#endif
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_routed_down_quant_q8(const float *act,
    Q8Group *q8, const uint32_t *perm, const Tile *tiles, const uint32_t *counts,
    uint32_t sparse_capacity) {
    const uint32_t group = blockIdx.x * 4 + threadIdx.x / 32;
    const uint32_t token = (threadIdx.x % 32) / 8;
    const uint32_t part = threadIdx.x % 8;
    for (uint32_t y = blockIdx.y; y < counts[1]; y += gridDim.y) {
        const auto tile = tiles[sparse_capacity + y];
        // Only published matrix assignments have an SiTU row to read here.
        for (uint32_t t = token; t < tile.count; t += 4) {
            const uint32_t assignment = perm[tile.first + t];
            quantize_q8_part(act + assignment * hidden + group * q8_group_width,
                             q8[assignment * q8_groups + group], part);
        }
    }
}

#define DOWN_MMQ(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_mmq_##format##_##mode( \
        const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        for (uint32_t y = blockIdx.y; y < counts[1]; y += gridDim.y) { \
            project<Down::format, indirect>(stack, addresses, q8, out, perm, tiles[sparse_capacity + y]); \
        } \
    }
DOWN_MMQ(iq4_nl, direct, false)
DOWN_MMQ(iq4_nl, indirect, true)
DOWN_MMQ(nvfp4, direct, false)
DOWN_MMQ(nvfp4, indirect, true)
DOWN_MMQ(q2_0, direct, false)
DOWN_MMQ(q2_0, indirect, true)
#undef DOWN_MMQ

#define DOWN_PAIR(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_mmq_##format##_##mode##_pair( \
        const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity, \
        uint32_t matrix_capacity) { \
        __shared__ Q8Group staged[4][4][matrix_width]; \
        const auto *matrix = tiles + sparse_capacity; \
        const auto *queue = reinterpret_cast<const uint32_t *>(matrix + matrix_capacity); \
        for (uint32_t y = blockIdx.y; y < counts[2]; y += gridDim.y) { \
            const uint32_t job = queue[y]; \
            const uint32_t base_tile = job >> 2; \
            const uint32_t take = (job & 3u) + 1u; \
            if (take == 4u) \
                project_multi<Down::format, indirect, 4>(stack, addresses, q8, out, perm, matrix, base_tile, staged); \
            else if (take == 2u) \
                project_multi<Down::format, indirect, 2>(stack, addresses, q8, out, perm, matrix, base_tile, staged); \
            else \
                project<Down::format, indirect>(stack, addresses, q8, out, perm, matrix[base_tile]); \
        } \
    }
DOWN_PAIR(iq4_nl, direct, false)
DOWN_PAIR(iq4_nl, indirect, true)
DOWN_PAIR(nvfp4, direct, false)
DOWN_PAIR(nvfp4, indirect, true)
DOWN_PAIR(q2_0, direct, false)
DOWN_PAIR(q2_0, indirect, true)
#undef DOWN_PAIR

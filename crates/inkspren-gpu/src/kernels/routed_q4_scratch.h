#pragma once
#include "routed_q8.h"

namespace ink_routed_q4 {
struct ActivationGroup { ink_routed_gu::Q8Group values; int32_t sum; };
static_assert(sizeof(ActivationGroup) == 40 && sizeof(ink_routed_gu::Tile) == 12);

// Compact perm and sparse each admit tokens*TOPK; tiles holds up to tokens + NEXP entries
// (covering both busy >=8 and Q3_K all-experts >=1). All regions are word-aligned.
struct Scratch {
    uint32_t *base;
    uint32_t tokens;
    __device__ uint32_t *total() const { return base; }
    __device__ uint32_t *perm() const { return base + 2; }
    __device__ uint32_t *sparse() const { return perm() + tokens * TOPK; }
    __device__ ink_routed_gu::Tile *tiles() const {
        return reinterpret_cast<ink_routed_gu::Tile *>(sparse() + tokens * TOPK);
    }
    __device__ ActivationGroup *quant() const {
        return reinterpret_cast<ActivationGroup *>(tiles() + tokens + NEXP);
    }
    __device__ half *down_out() const {
        return reinterpret_cast<half *>(quant() + tokens * (TOPK * (FF / 32)));
    }
};

// Grouped down (CUDA): per token, TOPK weighted output planes of E words at sum_off, then the
// SiTU activation as TOPK * FF / 32 groups. The planes fold into plane 0, the expert sum.
constexpr uint32_t down_groups = TOPK * FF / 32;
constexpr uint32_t down_scratch_words = TOPK * E + down_groups * 10;
static_assert(sizeof(ActivationGroup) == 40);

// Eight lanes quantize one 32-value group; part is the lane's index among them.
__device__ __forceinline__ void quantize_group(const float *group_start, ActivationGroup &out, uint32_t part) {
    const uint32_t packed = ink_routed_gu::quantize_q8_part(group_start, out.values, part);
    int32_t sum = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) sum += int8_t(uint8_t(packed >> (8 * i)));
    for (uint32_t offset = 4; offset != 0; offset /= 2) sum += ink_subwarp_xor<8>(sum, int(offset));
    if (part == 0) out.sum = sum;
}
} // namespace ink_routed_q4

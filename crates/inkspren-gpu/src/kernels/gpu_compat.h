#pragma once

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define INK_GPU_CC 1
#elif defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define INK_GPU_CC 1
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifdef INK_GPU_CC

__device__ __forceinline__ void ink_memcpy(void *dst, const void *src, size_t bytes) {
#if defined(__HIPCC__) && !defined(__CUDACC__)
    __builtin_memcpy(dst, src, bytes);
#else
    memcpy(dst, src, bytes);
#endif
}

#if defined(__CUDACC__)
using ink_f16 = __half;

__device__ __forceinline__ ink_f16 ink_to_f16(float x) { return __float2half_rn(x); }
__device__ __forceinline__ float ink_from_f16(ink_f16 x) { return __half2float(x); }

template <class T>
__device__ __forceinline__ T ink_shfl32(T val, int src_lane) {
    return __shfl_sync(0xffffffffu, val, src_lane, 32);
}

template <class T>
__device__ __forceinline__ T ink_shfl_xor32(T val, int lane_mask) {
    return __shfl_xor_sync(0xffffffffu, val, lane_mask, 32);
}

template <int Width, class T>
__device__ __forceinline__ T ink_subwarp_xor(T val, int lane_mask) {
    static_assert(Width == 4 || Width == 8 || Width == 16);
    const uint32_t base = (threadIdx.x & 31u) & ~uint32_t(Width - 1);
    const uint32_t mask = ((1u << Width) - 1u) << base;
    return __shfl_xor_sync(mask, val, lane_mask, Width);
}

__device__ __forceinline__ uint64_t ink_ballot32(int pred) {
    return uint64_t(__ballot_sync(0xffffffffu, pred));
}

__device__ __forceinline__ uint32_t ink_atomic_fetch_add_acq_rel(uint32_t *ptr, uint32_t val) {
    uint32_t prior;
    asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], %2;" : "=r"(prior) : "l"(ptr), "r"(val) : "memory");
    return prior;
}

__device__ __forceinline__ uint32_t ink_atomic_load_acquire(const uint32_t *ptr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void ink_atomic_store_release(uint32_t *ptr, uint32_t val) {
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void ink_trap() { __trap(); }

__device__ __forceinline__ int ink_dot4_s8(uint32_t a, uint32_t b, int sum = 0) {
    return __dp4a(int(a), int(b), sum);
}

struct alignas(16) F16x8 {
    __half v[8];
    __device__ __forceinline__ __half &operator[](int i) { return v[i]; }
    __device__ __forceinline__ const __half &operator[](int i) const { return v[i]; }
};

struct alignas(16) F32x8 {
    float v[8];
    __device__ __forceinline__ float &operator[](int i) { return v[i]; }
    __device__ __forceinline__ const float &operator[](int i) const { return v[i]; }
    __device__ __forceinline__ F32x8 &operator*=(float s) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= s;
        return *this;
    }
    __device__ __forceinline__ F32x8 operator*(float s) const {
        F32x8 out;
#pragma unroll
        for (int i = 0; i < 8; ++i) out.v[i] = v[i] * s;
        return out;
    }
    __device__ __forceinline__ F32x8 operator-(float s) const {
        F32x8 out;
#pragma unroll
        for (int i = 0; i < 8; ++i) out.v[i] = v[i] - s;
        return out;
    }
};

struct alignas(8) I32x2 {
    int32_t v[2];
    __device__ __forceinline__ int32_t &operator[](int i) { return v[i]; }
    __device__ __forceinline__ const int32_t &operator[](int i) const { return v[i]; }
};

struct alignas(16) I32x8 {
    int32_t v[8];
    __device__ __forceinline__ int32_t &operator[](int i) { return v[i]; }
    __device__ __forceinline__ const int32_t &operator[](int i) const { return v[i]; }
};

struct alignas(8) I8x8 {
    int8_t v[8];
    __device__ __forceinline__ int8_t &operator[](int i) { return v[i]; }
    __device__ __forceinline__ const int8_t &operator[](int i) const { return v[i]; }
};

struct alignas(8) U8x8 {
    uint8_t v[8];
    __device__ __forceinline__ uint8_t &operator[](int i) { return v[i]; }
    __device__ __forceinline__ const uint8_t &operator[](int i) const { return v[i]; }
    __device__ __forceinline__ U8x8 operator>>(uint32_t s) const {
        U8x8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = uint8_t(v[i] >> s);
        return o;
    }
    __device__ __forceinline__ U8x8 operator<<(uint32_t s) const {
        U8x8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = uint8_t(v[i] << s);
        return o;
    }
    __device__ __forceinline__ U8x8 operator&(uint8_t m) const {
        U8x8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = uint8_t(v[i] & m);
        return o;
    }
    __device__ __forceinline__ U8x8 operator|(const U8x8 &r) const {
        U8x8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = uint8_t(v[i] | r.v[i]);
        return o;
    }
};

static_assert(sizeof(F16x8) == 16 && sizeof(F32x8) == 32);
static_assert(sizeof(I32x2) == 8 && sizeof(I32x8) == 32);
static_assert(sizeof(I8x8) == 8 && sizeof(U8x8) == 8);

__device__ __forceinline__ F16x8 ink_f32x8_to_f16x8(const F32x8 &x) {
    F16x8 o;
#pragma unroll
    for (int i = 0; i < 8; ++i) o.v[i] = __float2half_rn(x.v[i]);
    return o;
}

__device__ __forceinline__ F16x8 ink_i8x8_scaled_to_f16x8(const I8x8 &q, ink_f16 scale) {
    const float s = __half2float(scale);
    F16x8 o;
#pragma unroll
    for (int i = 0; i < 8; ++i) o.v[i] = __float2half_rn(float(q.v[i]) * s);
    return o;
}

__device__ __forceinline__ F32x8 ink_u8x8_to_f32x8(const U8x8 &q) {
    F32x8 o;
#pragma unroll
    for (int i = 0; i < 8; ++i) o.v[i] = float(q.v[i]);
    return o;
}

namespace ink_cuda_mma {

template <uint32_t XorMask, int RegBit, class T>
__device__ __forceinline__ void swap_lane_reg_bit(T (&v)[8]) {
    const uint32_t hi = (threadIdx.x & 31u) & XorMask;
#pragma unroll
    for (int base = 0; base < 8; ++base) {
        if ((base & RegBit) == 0) {
            const T a = v[base], b = v[base | RegBit];
            const T send = hi ? a : b;
            const T recv = __shfl_xor_sync(0xffffffffu, send, XorMask, 32);
            v[base] = hi ? recv : a;
            v[base | RegBit] = hi ? b : recv;
        }
    }
}

template <class T>
__device__ __forceinline__ void gfx12_to_mma_acc(T (&v)[8]) {
    swap_lane_reg_bit<1, 1>(v);
    swap_lane_reg_bit<16, 2>(v);
    swap_lane_reg_bit<8, 4>(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int src = int((((g >> 1) & 1u) << 4) | (((g >> 2) & 1u) << 3) | (t << 1) | (g & 1u));
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __shfl_sync(0xffffffffu, v[k], src, 32);
}

template <class T>
__device__ __forceinline__ void mma_to_gfx12_acc(T (&v)[8]) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r1 = (lane >> 4) & 1u, r2 = (lane >> 3) & 1u;
    const uint32_t t = (lane >> 1) & 3u, r0 = lane & 1u;
    const uint32_t g = (r2 << 2) | (r1 << 1) | r0;
    const int src = int((g << 2) | t);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __shfl_sync(0xffffffffu, v[k], src, 32);
    swap_lane_reg_bit<8, 4>(v);
    swap_lane_reg_bit<16, 2>(v);
    swap_lane_reg_bit<1, 1>(v);
}

__device__ __forceinline__ void pack_s8_16x16(I32x2 x, uint32_t &o0, uint32_t &o1) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t u0 = uint32_t(x.v[0]), u1 = uint32_t(x.v[1]);
    const uint32_t send = (lane & 8u) ? u0 : u1;
    const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 8, 32);
    const uint32_t s0 = (lane & 8u) ? recv : u0;
    const uint32_t s1 = (lane & 8u) ? u1 : recv;
    const int src = int(((lane & 3u) << 3) | (lane >> 2));
    o0 = __shfl_sync(0xffffffffu, s0, src, 32);
    o1 = __shfl_sync(0xffffffffu, s1, src, 32);
}

__device__ __forceinline__ void pack_f16_16x16(const F16x8 &x,
    uint32_t &o0, uint32_t &o1, uint32_t &o2, uint32_t &o3) {
    uint32_t u[4];
    memcpy(u, &x, sizeof(u));
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t s01 = (lane & 8u) ? u[0] : u[1];
    const uint32_t r01 = __shfl_xor_sync(0xffffffffu, s01, 8, 32);
    const uint32_t p0 = (lane & 8u) ? r01 : u[0];
    const uint32_t p1 = (lane & 8u) ? u[1] : r01;

    const uint32_t s23 = (lane & 8u) ? u[2] : u[3];
    const uint32_t r23 = __shfl_xor_sync(0xffffffffu, s23, 8, 32);
    const uint32_t p2 = (lane & 8u) ? r23 : u[2];
    const uint32_t p3 = (lane & 8u) ? u[3] : r23;

    const uint32_t sa = (lane & 16u) ? p0 : p2;
    const uint32_t ra = __shfl_xor_sync(0xffffffffu, sa, 16, 32);
    const uint32_t q0 = (lane & 16u) ? ra : p0;
    const uint32_t q2 = (lane & 16u) ? p2 : ra;

    const uint32_t sb = (lane & 16u) ? p1 : p3;
    const uint32_t rb = __shfl_xor_sync(0xffffffffu, sb, 16, 32);
    const uint32_t q1 = (lane & 16u) ? rb : p1;
    const uint32_t q3 = (lane & 16u) ? p3 : rb;

    const int src = int(((lane & 3u) << 3) | (lane >> 2));
    o0 = __shfl_sync(0xffffffffu, q0, src, 32);
    o1 = __shfl_sync(0xffffffffu, q1, src, 32);
    o2 = __shfl_sync(0xffffffffu, q2, src, 32);
    o3 = __shfl_sync(0xffffffffu, q3, src, 32);
}

__device__ __forceinline__ void mma_s8_m16n8k16(
    uint32_t a0, uint32_t a1, uint32_t b0, int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(d0), "r"(d1), "r"(d2), "r"(d3));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(d0), "r"(d1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d2), "=r"(d3)
        : "r"(a1), "r"(b0), "r"(d2), "r"(d3));
#else
    (void)a0; (void)a1; (void)b0;
#endif
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float &d0, float &d1, float &d2, float &d3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a2), "r"(a3), "r"(b1), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

} // namespace ink_cuda_mma

__device__ __forceinline__ I32x8 ink_wmma_i32_16x16x16_s8(I32x2 a, I32x2 b, I32x8 acc) {
    uint32_t a0, a1, bl, br;
    ink_cuda_mma::pack_s8_16x16(a, a0, a1);
    ink_cuda_mma::pack_s8_16x16(b, bl, br);
    int32_t d[8]{};
    ink_cuda_mma::mma_s8_m16n8k16(a0, a1, bl, d[0], d[1], d[2], d[3]);
    ink_cuda_mma::mma_s8_m16n8k16(a0, a1, br, d[4], d[5], d[6], d[7]);
    ink_cuda_mma::mma_to_gfx12_acc(d);
    I32x8 out;
#pragma unroll
    for (int i = 0; i < 8; ++i) out.v[i] = acc.v[i] + d[i];
    return out;
}

__device__ __forceinline__ F32x8 ink_wmma_f32_16x16x16_f16(const F16x8 &a, const F16x8 &b, const F32x8 &c) {
    uint32_t a0, a1, a2, a3, bl0, br0, bl1, br1;
    ink_cuda_mma::pack_f16_16x16(a, a0, a1, a2, a3);
    ink_cuda_mma::pack_f16_16x16(b, bl0, br0, bl1, br1);
    float d[8];
    memcpy(d, &c, sizeof(d));
    ink_cuda_mma::gfx12_to_mma_acc(d);
    ink_cuda_mma::mma_f16_m16n8k16(a0, a1, a2, a3, bl0, bl1, d[0], d[1], d[2], d[3]);
    ink_cuda_mma::mma_f16_m16n8k16(a0, a1, a2, a3, br0, br1, d[4], d[5], d[6], d[7]);
    ink_cuda_mma::mma_to_gfx12_acc(d);
    F32x8 out;
    memcpy(&out, d, sizeof(out));
    return out;
}

using WmmaS8Frag = I32x2;
using WmmaF16Frag = F16x8;

__device__ __forceinline__ uint32_t ink_wmma_row(uint32_t plane, uint32_t i) {
    return (plane << 3) | i;
}

template <class Vec8>
__device__ __forceinline__ Vec8 ink_wmma_finish(Vec8 acc) {
    return acc;
}

template <class Vec8>
__device__ __forceinline__ Vec8 ink_wmma_enter(Vec8 acc) {
    return acc;
}

__device__ __forceinline__ WmmaS8Frag ink_wmma_prep_s8(I32x2 x) {
    return x;
}

__device__ __forceinline__ WmmaF16Frag ink_wmma_prep_f16(const F16x8 &x) {
    return x;
}

__device__ __forceinline__ WmmaF16Frag ink_wmma_prep_prob(const F16x8 &x) {
    return x;
}

template <class LoadHalf>
__device__ __forceinline__ WmmaS8Frag ink_wmma_s8_from_planes(LoadHalf &&load_half, uint32_t plane) {
    return load_half(plane);
}

template <class LoadHalf>
__device__ __forceinline__ WmmaF16Frag ink_wmma_f16_from_planes(LoadHalf &&load_half, uint32_t plane) {
    return load_half(plane);
}

__device__ __forceinline__ I32x8 ink_wmma_s8_native(WmmaS8Frag a, WmmaS8Frag b, I32x8 acc) {
    return ink_wmma_i32_16x16x16_s8(a, b, acc);
}

__device__ __forceinline__ F32x8 ink_wmma_f16_native(const WmmaF16Frag &a, const WmmaF16Frag &b, const F32x8 &c) {
    return ink_wmma_f32_16x16x16_f16(a, b, c);
}

#else // __HIPCC__

using ink_f16 = _Float16;

__device__ __forceinline__ ink_f16 ink_to_f16(float x) { return static_cast<_Float16>(x); }
__device__ __forceinline__ float ink_from_f16(ink_f16 x) { return static_cast<float>(x); }

template <class T>
__device__ __forceinline__ T ink_shfl32(T val, int src_lane) {
    return __shfl(val, src_lane, 32);
}

template <class T>
__device__ __forceinline__ T ink_shfl_xor32(T val, int lane_mask) {
    return __shfl_xor(val, lane_mask, 32);
}

template <int Width, class T>
__device__ __forceinline__ T ink_subwarp_xor(T val, int lane_mask) {
    static_assert(Width == 4 || Width == 8 || Width == 16);
    return __shfl_xor(val, lane_mask, Width);
}

__device__ __forceinline__ uint64_t ink_ballot32(int pred) {
    return __ballot(pred);
}

__device__ __forceinline__ uint32_t ink_atomic_fetch_add_acq_rel(uint32_t *ptr, uint32_t val) {
    return __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ uint32_t ink_atomic_load_acquire(const uint32_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void ink_atomic_store_release(uint32_t *ptr, uint32_t val) {
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void ink_trap() { __builtin_trap(); }

__device__ __forceinline__ int ink_dot4_s8(uint32_t a, uint32_t b, int sum = 0) {
#if defined(__GFX10__)
    return __builtin_amdgcn_sdot4(int(a), int(b), sum, false);
#else
    return __builtin_amdgcn_sudot4(true, int(a), true, int(b), sum, false);
#endif
}

using F16x8 = _Float16 __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using I32x2 = int32_t __attribute__((ext_vector_type(2)));
using I32x8 = int32_t __attribute__((ext_vector_type(8)));
using I8x8 = int8_t __attribute__((ext_vector_type(8)));
using U8x8 = uint8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ F16x8 ink_f32x8_to_f16x8(const F32x8 &x) {
    return __builtin_convertvector(x, F16x8);
}

__device__ __forceinline__ F16x8 ink_i8x8_scaled_to_f16x8(const I8x8 &q, ink_f16 scale) {
    return __builtin_convertvector(q, F16x8) * scale;
}

__device__ __forceinline__ F32x8 ink_u8x8_to_f32x8(const U8x8 &q) {
    return __builtin_convertvector(q, F32x8);
}

#if defined(__GFX11__)
namespace ink_gfx11_wmma {
using F16x16 = _Float16 __attribute__((ext_vector_type(16)));
using I32x4 = int32_t __attribute__((ext_vector_type(4)));
static_assert(sizeof(F16x8) == 16 && sizeof(F16x16) == 32 && sizeof(I32x4) == 16);

__device__ __forceinline__ I32x4 widen_i32x2(I32x2 x) {
    const bool hi = (threadIdx.x & 16u) != 0u;
    const int32_t p0 = __shfl_xor(x[0], 16, 32);
    const int32_t p1 = __shfl_xor(x[1], 16, 32);
    return I32x4{hi ? p0 : x[0], hi ? p1 : x[1], hi ? x[0] : p0, hi ? x[1] : p1};
}

__device__ __forceinline__ F16x16 widen_f16x8(F16x8 x) {
    const bool hi = (threadIdx.x & 16u) != 0u;
    uint32_t u[4];
    __builtin_memcpy(u, &x, sizeof(u));
    uint32_t out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t p = __shfl_xor(u[i], 16, 32);
        out[i]     = hi ? p : u[i];
        out[i + 4] = hi ? u[i] : p;
    }
    F16x16 r;
    __builtin_memcpy(&r, out, sizeof(r));
    return r;
}

template <class Vec8>
__device__ __forceinline__ Vec8 acc_gfx12_to_gfx11(Vec8 g12) {
    const bool hi = (threadIdx.x & 16u) != 0u;
    Vec8 g11{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const auto send = hi ? g12[2 * k] : g12[2 * k + 1];
        const auto recv = __shfl_xor(send, 16, 32);
        g11[k]     = hi ? recv : g12[2 * k];
        g11[k + 4] = hi ? g12[2 * k + 1] : recv;
    }
    return g11;
}

template <class Vec8>
__device__ __forceinline__ Vec8 acc_gfx11_to_gfx12(Vec8 g11) {
    const bool hi = (threadIdx.x & 16u) != 0u;
    Vec8 g12{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const auto send = hi ? g11[k] : g11[k + 4];
        const auto recv = __shfl_xor(send, 16, 32);
        g12[2 * k]     = hi ? recv : g11[k];
        g12[2 * k + 1] = hi ? g11[k + 4] : recv;
    }
    return g12;
}

// Convert native gfx11 accumulator-order F16x8 (hi=0: k=0,2,4,6,8,10,12,14; hi=1: k=1,3,5,7,9,11,13,15)
// directly into replicated F16x16 (k=0..15) in 4 lane shuffles.
__device__ __forceinline__ F16x16 interleave_native_f16x8_to_f16x16(F16x8 x) {
    const bool hi = (threadIdx.x & 16u) != 0u;
    uint32_t u[4], out[8];
    __builtin_memcpy(u, &x, sizeof(u));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t p = __shfl_xor(u[i], 16, 32);
        const uint32_t ev = hi ? p : u[i];
        const uint32_t od = hi ? u[i] : p;
        out[2 * i]     = (ev & 0xFFFFu) | ((od & 0xFFFFu) << 16);
        out[2 * i + 1] = (ev >> 16) | (od & 0xFFFF0000u);
    }
    F16x16 r;
    __builtin_memcpy(&r, out, sizeof(r));
    return r;
}

__device__ __forceinline__ I32x8 wmma_s8(I32x4 a, I32x4 b, I32x8 acc) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, acc, false);
}

__device__ __forceinline__ F32x8 wmma_f16(F16x16 a, F16x16 b, F32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
} // namespace ink_gfx11_wmma

using WmmaS8Frag = ink_gfx11_wmma::I32x4;
using WmmaF16Frag = ink_gfx11_wmma::F16x16;

__device__ __forceinline__ uint32_t ink_wmma_row(uint32_t plane, uint32_t i) {
    return (i << 1) | plane;
}

template <class Vec8>
__device__ __forceinline__ Vec8 ink_wmma_finish(Vec8 acc) {
    return ink_gfx11_wmma::acc_gfx11_to_gfx12(acc);
}

template <class Vec8>
__device__ __forceinline__ Vec8 ink_wmma_enter(Vec8 acc) {
    return ink_gfx11_wmma::acc_gfx12_to_gfx11(acc);
}

__device__ __forceinline__ WmmaS8Frag ink_wmma_prep_s8(I32x2 x) {
    return ink_gfx11_wmma::widen_i32x2(x);
}

__device__ __forceinline__ WmmaF16Frag ink_wmma_prep_f16(F16x8 x) {
    return ink_gfx11_wmma::widen_f16x8(x);
}

__device__ __forceinline__ WmmaF16Frag ink_wmma_prep_prob(F16x8 x) {
    return ink_gfx11_wmma::interleave_native_f16x8_to_f16x16(x);
}

template <class LoadHalf>
__device__ __forceinline__ WmmaS8Frag ink_wmma_s8_from_planes(LoadHalf &&load_half, uint32_t) {
    const I32x2 lo = load_half(0u);
    const I32x2 hi = load_half(1u);
    return WmmaS8Frag{lo[0], lo[1], hi[0], hi[1]};
}

template <class LoadHalf>
__device__ __forceinline__ WmmaF16Frag ink_wmma_f16_from_planes(LoadHalf &&load_half, uint32_t) {
    const F16x8 lo = load_half(0u);
    const F16x8 hi = load_half(1u);
    WmmaF16Frag out;
    __builtin_memcpy(&out, &lo, sizeof(lo));
    __builtin_memcpy(reinterpret_cast<uint8_t *>(&out) + sizeof(lo), &hi, sizeof(hi));
    return out;
}

__device__ __forceinline__ I32x8 ink_wmma_s8_native(WmmaS8Frag a, WmmaS8Frag b, I32x8 acc) {
    return ink_gfx11_wmma::wmma_s8(a, b, acc);
}

__device__ __forceinline__ F32x8 ink_wmma_f16_native(WmmaF16Frag a, WmmaF16Frag b, F32x8 c) {
    return ink_gfx11_wmma::wmma_f16(a, b, c);
}

// Canonical-layout WMMA wrappers kept for external callers (tests/gpu-kernels/oracle.cu).
__device__ __forceinline__ I32x8 ink_wmma_i32_16x16x16_s8(I32x2 a, I32x2 b, I32x8 acc) {
    return acc + ink_wmma_finish(
        ink_wmma_s8_native(ink_wmma_prep_s8(a), ink_wmma_prep_s8(b), I32x8{}));
}

__device__ __forceinline__ F32x8 ink_wmma_f32_16x16x16_f16(F16x8 a, F16x8 b, F32x8 c) {
    return ink_wmma_finish(
        ink_wmma_f16_native(ink_wmma_prep_f16(a), ink_wmma_prep_f16(b), ink_wmma_enter(c)));
}
#else
using WmmaS8Frag = I32x2;
using WmmaF16Frag = F16x8;

__device__ __forceinline__ uint32_t ink_wmma_row(uint32_t plane, uint32_t i) {
    return (plane << 3) | i;
}

template <class Vec8>
__device__ __forceinline__ Vec8 ink_wmma_finish(Vec8 acc) {
    return acc;
}

template <class Vec8>
__device__ __forceinline__ Vec8 ink_wmma_enter(Vec8 acc) {
    return acc;
}

__device__ __forceinline__ WmmaS8Frag ink_wmma_prep_s8(I32x2 x) {
    return x;
}

__device__ __forceinline__ WmmaF16Frag ink_wmma_prep_f16(F16x8 x) {
    return x;
}

__device__ __forceinline__ WmmaF16Frag ink_wmma_prep_prob(F16x8 x) {
    return x;
}

template <class LoadHalf>
__device__ __forceinline__ WmmaS8Frag ink_wmma_s8_from_planes(LoadHalf &&load_half, uint32_t plane) {
    return load_half(plane);
}

template <class LoadHalf>
__device__ __forceinline__ WmmaF16Frag ink_wmma_f16_from_planes(LoadHalf &&load_half, uint32_t plane) {
    return load_half(plane);
}

#if defined(__GFX12__)
__device__ __forceinline__ I32x8 ink_wmma_i32_16x16x16_s8(I32x2 a, I32x2 b, I32x8 acc) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, false);
}

__device__ __forceinline__ F32x8 ink_wmma_f32_16x16x16_f16(F16x8 a, F16x8 b, F32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#elif defined(__GFX10__)
// RDNA 2 (gfx1030..gfx1036) Wave32 16x16x16 WMMA fallback using canonical GFX12 lane
// layout: lane = col + 16*plane (col in 0..15, plane in 0..1); a[lane] holds row=col,
// k=8*plane..8*plane+7; b[lane] holds col=col, k=8*plane..8*plane+7; acc[i] holds
// (row=(plane<<3)|i, col). Uses 100% VALU v_permlane16/v_permlanex16 + hardware
// v_dot4_i32_i8 (sdot4) and v_dot2_f32_f16 (fdot2), with ZERO ds_bpermute and ZERO LDS.
__device__ __forceinline__ void ink_gfx10_prep_a_word(
    uint32_t v, bool lo_half, uint32_t &lo_r, uint32_t &hi_r) {
    // plane 0 (lanes 0..15) needs plane-0 rows 0..7 in local 0..7, plane-1 rows 0..7 in local 0..7.
    // plane 1 (lanes 16..31) needs plane-0 rows 8..15 in local 0..7, plane-1 rows 8..15 in local 0..7.
    const uint32_t x_swap = __builtin_amdgcn_permlanex16(0u, v, 0xFEDCBA98u, 0x76543210u, false, false);
    const uint32_t x_id   = __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xFEDCBA98u, false, false);
    const uint32_t s_swap = __builtin_amdgcn_permlane16(0u, v, 0xFEDCBA98u, 0x76543210u, false, false);
    lo_r = lo_half ? v : x_swap;
    hi_r = lo_half ? x_id : s_swap;
}

__device__ __forceinline__ I32x8 ink_wmma_i32_16x16x16_s8(I32x2 a, I32x2 b, I32x8 acc) {
    const bool lo_half = (threadIdx.x & 31u) < 16u;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t bv = uint32_t(b[p]);
        const uint32_t bx = __builtin_amdgcn_permlanex16(0u, bv, 0x76543210u, 0xFEDCBA98u, false, false);
        const uint32_t b_lo = lo_half ? bv : bx;
        const uint32_t b_hi = lo_half ? bx : bv;
        uint32_t a_lo, a_hi;
        ink_gfx10_prep_a_word(uint32_t(a[p]), lo_half, a_lo, a_hi);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t sel = 0x11111111u * uint32_t(i);
            const uint32_t al = __builtin_amdgcn_permlane16(0u, a_lo, sel, sel, false, false);
            const uint32_t ah = __builtin_amdgcn_permlane16(0u, a_hi, sel, sel, false, false);
            int s = acc[i];
            s = ink_dot4_s8(al, b_lo, s);
            s = ink_dot4_s8(ah, b_hi, s);
            acc[i] = s;
        }
    }
    return acc;
}

__device__ __forceinline__ F32x8 ink_wmma_f32_16x16x16_f16(F16x8 a, F16x8 b, F32x8 c) {
    using F16x2 = _Float16 __attribute__((ext_vector_type(2)));
    const bool lo_half = (threadIdx.x & 31u) < 16u;
    uint32_t au[4], bu[4];
    __builtin_memcpy(au, &a, sizeof(au));
    __builtin_memcpy(bu, &b, sizeof(bu));
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t bx = __builtin_amdgcn_permlanex16(0u, bu[p], 0x76543210u, 0xFEDCBA98u, false, false);
        const uint32_t lo_u = lo_half ? bu[p] : bx;
        const uint32_t hi_u = lo_half ? bx : bu[p];
        F16x2 blo, bhi;
        __builtin_memcpy(&blo, &lo_u, sizeof(F16x2));
        __builtin_memcpy(&bhi, &hi_u, sizeof(F16x2));
        uint32_t alo_r, ahi_r;
        ink_gfx10_prep_a_word(au[p], lo_half, alo_r, ahi_r);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t sel = 0x11111111u * uint32_t(i);
            const uint32_t a_lo_u = __builtin_amdgcn_permlane16(0u, alo_r, sel, sel, false, false);
            const uint32_t a_hi_u = __builtin_amdgcn_permlane16(0u, ahi_r, sel, sel, false, false);
            F16x2 alo, ahi;
            __builtin_memcpy(&alo, &a_lo_u, sizeof(F16x2));
            __builtin_memcpy(&ahi, &a_hi_u, sizeof(F16x2));
            float s = c[i];
            s = __builtin_amdgcn_fdot2(alo, blo, s, false);
            s = __builtin_amdgcn_fdot2(ahi, bhi, s, false);
            c[i] = s;
        }
    }
    return c;
}
#elif defined(__HIP_DEVICE_COMPILE__)
#  error "inkspren HIP WMMA requires __GFX10__ (RDNA 2), __GFX11__ (RDNA 3/3.5), or __GFX12__ (RDNA 4)"
#else
__device__ __forceinline__ I32x8 ink_wmma_i32_16x16x16_s8(I32x2, I32x2, I32x8 acc) {
    return acc;
}

__device__ __forceinline__ F32x8 ink_wmma_f32_16x16x16_f16(F16x8, F16x8, F32x8 c) {
    return c;
}
#endif

__device__ __forceinline__ I32x8 ink_wmma_s8_native(WmmaS8Frag a, WmmaS8Frag b, I32x8 acc) {
    return ink_wmma_i32_16x16x16_s8(a, b, acc);
}

__device__ __forceinline__ F32x8 ink_wmma_f16_native(WmmaF16Frag a, WmmaF16Frag b, F32x8 c) {
    return ink_wmma_f32_16x16x16_f16(a, b, c);
}

#if defined(__GFX10__)
template <uint32_t NT, class LoadBPlane>
__device__ __forceinline__ void ink_wmma_f16_multi(
    WmmaF16Frag a, LoadBPlane &&load_b_plane, F32x8 (&c)[NT]) {
    using F16x2 = _Float16 __attribute__((ext_vector_type(2)));
    const bool lo_half = (threadIdx.x & 31u) < 16u;
    uint32_t au[4], alo_r[4], ahi_r[4];
    __builtin_memcpy(au, &a, sizeof(au));
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        ink_gfx10_prep_a_word(au[p], lo_half, alo_r[p], ahi_r[p]);
    }
    F16x2 blo[NT][4], bhi[NT][4];
#pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        const F16x8 bl = load_b_plane(t, 0u);
        const F16x8 bh = load_b_plane(t, 1u);
        __builtin_memcpy(blo[t], &bl, sizeof(blo[t]));
        __builtin_memcpy(bhi[t], &bh, sizeof(bhi[t]));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t sel = 0x11111111u * uint32_t(i);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t lo_u = __builtin_amdgcn_permlane16(0u, alo_r[p], sel, sel, false, false);
            const uint32_t hi_u = __builtin_amdgcn_permlane16(0u, ahi_r[p], sel, sel, false, false);
            F16x2 alo, ahi;
            __builtin_memcpy(&alo, &lo_u, sizeof(F16x2));
            __builtin_memcpy(&ahi, &hi_u, sizeof(F16x2));
#pragma unroll
            for (uint32_t t = 0; t < NT; ++t) {
                float s = c[t][i];
                s = __builtin_amdgcn_fdot2(alo, blo[t][p], s, false);
                s = __builtin_amdgcn_fdot2(ahi, bhi[t][p], s, false);
                c[t][i] = s;
            }
        }
    }
}

template <uint32_t NT, class LoadBPlane>
__device__ __forceinline__ void ink_wmma_s8_multi(
    WmmaS8Frag a, LoadBPlane &&load_b_plane, I32x8 (&acc)[NT]) {
    const bool lo_half = (threadIdx.x & 31u) < 16u;
    uint32_t a_lo0, a_hi0, a_lo1, a_hi1;
    ink_gfx10_prep_a_word(uint32_t(a[0]), lo_half, a_lo0, a_hi0);
    ink_gfx10_prep_a_word(uint32_t(a[1]), lo_half, a_lo1, a_hi1);
    I32x2 b_lo[NT], b_hi[NT];
#pragma unroll
    for (uint32_t t = 0; t < NT; ++t) {
        b_lo[t] = load_b_plane(t, 0u);
        b_hi[t] = load_b_plane(t, 1u);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t sel = 0x11111111u * uint32_t(i);
        const uint32_t al0 = __builtin_amdgcn_permlane16(0u, a_lo0, sel, sel, false, false);
        const uint32_t al1 = __builtin_amdgcn_permlane16(0u, a_lo1, sel, sel, false, false);
        const uint32_t ah0 = __builtin_amdgcn_permlane16(0u, a_hi0, sel, sel, false, false);
        const uint32_t ah1 = __builtin_amdgcn_permlane16(0u, a_hi1, sel, sel, false, false);
#pragma unroll
        for (uint32_t t = 0; t < NT; ++t) {
            int s = acc[t][i];
            s = ink_dot4_s8(al0, uint32_t(b_lo[t][0]), s);
            s = ink_dot4_s8(al1, uint32_t(b_lo[t][1]), s);
            s = ink_dot4_s8(ah0, uint32_t(b_hi[t][0]), s);
            s = ink_dot4_s8(ah1, uint32_t(b_hi[t][1]), s);
            acc[t][i] = s;
        }
    }
}
#endif
#endif

#endif // __CUDACC__ vs __HIPCC__

#endif // INK_GPU_CC

#include "dense_dequant.h"
#include "cuda_dense_fp16.h"

#include <cstdlib>
#include <cstdio>
#include <vector>

namespace native_q8 {
#define k_mv_q8_wmma native_q8_projection
#define k_quant_x_q8 native_q8_quantize
#include "q8_wmma.hip"
#undef k_quant_x_q8
#undef k_mv_q8_wmma
}
namespace native_qk {
#define k_mv_qk_wmma native_qk_projection
#include "qk_wmma.hip"
#undef k_mv_qk_wmma
}
#define INK_CUDA_DENSE_GFX12_LAYOUT
namespace reference_q8 {
#define k_mv_q8_wmma adapter_q8_projection
#define k_quant_x_q8 adapter_q8_quantize
#include "q8_wmma.hip"
#undef k_quant_x_q8
#undef k_mv_q8_wmma
}
namespace reference_qk {
#define k_mv_qk_wmma adapter_qk_projection
#include "qk_wmma.hip"
#undef k_mv_qk_wmma
}
#undef INK_CUDA_DENSE_GFX12_LAYOUT

namespace {
using namespace ink_quant;
constexpr uint KWidth = 512, Rows = 128, In = 4, Out = In + KWidth + 4;
constexpr uint Stride = Out + Rows + 4, MaxTokens = 48;
constexpr float Poison = -654321.f;

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

template<class T> struct Device {
    T *ptr;
    explicit Device(size_t count) { check(cudaMalloc(reinterpret_cast<void **>(&ptr), count * sizeof(T))); }
    ~Device() { check(cudaFree(ptr)); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    void put(const std::vector<T> &v) { check(cudaMemcpy(ptr, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice)); }
    void get(std::vector<T> &v) { check(cudaMemcpy(v.data(), ptr, v.size()*sizeof(T), cudaMemcpyDeviceToHost)); }
};

int bits(uint seed) { return int((seed * 107u + seed * seed * 3u + 173u) % 251u); }
float input(uint tok, uint k) { return (bits(tok*541+k)%31-15) / 16.f; }

// Construct nonconstant GGUF-format bytes; decode with the row-major logical
// group/column equations, independently of either CUDA fragment layout.
void init(block_q8_0 &b, uint seed) {
    b.d = __float2half(1.f/64);
    for (uint j=0; j<32; ++j) b.qs[j] = int8_t(bits(seed+j)-127);
}
float decode(const block_q8_0 &b, uint k) { return b.qs[k]/64.f; }

void init(block_q5_K &b, uint seed) {
    b.d = __float2half(1.f/512);
    b.dmin = __float2half(1.f/64);
    for (uint j=0; j<12; ++j) b.scales[j] = uchar(bits(seed+j));
    for (uint j=0; j<32; ++j) b.qh[j] = uchar(bits(seed+12+j));
    for (uint j=0; j<128; ++j) b.qs[j] = uchar(bits(seed+44+j));
}
float decode(const block_q5_K &b, uint k) {
    const uint i = k / 32, col = k % 32;
    const uint qs = b.qs[32*(i/2)+col], qh = b.qh[col];
    const uint q = ((i % 2 ? qs / 16 : qs) % 16) + 16 * ((qh >> i) % 2);
    const uint s = i < 4 ? b.scales[i] % 64 : b.scales[i+4] % 16 + (b.scales[i-4] / 64)*16;
    const uint m = i < 4 ? b.scales[i+4] % 64 : b.scales[i+4]/16 + (b.scales[i] / 64)*16;
    return __half2float(__float2half(float(int(s*q)-int(8*m))/512));
}

void init(block_q6_K &b, uint seed) {
    b.d = __float2half(1.f/2048);
    for (uint j=0; j<128; ++j) b.ql[j] = uchar(bits(seed+j));
    for (uint j=0; j<64; ++j) b.qh[j] = uchar(bits(seed+128+j));
    for (uint j=0; j<16; ++j) b.scales[j] = int8_t(bits(seed+192+j)%31-15);
}
float decode(const block_q6_K &b, uint k) {
    const uint half_block = k / 128, quarter = (k % 128) / 32, col = k % 32;
    const uint lo = b.ql[64*half_block+32*(quarter%2)+col];
    const uint hi = b.qh[32*half_block+col];
    const int q = int((quarter<2 ? lo : lo/16)%16 + 16*((hi>>(2*quarter))%4))-32;
    return __half2float(__float2half(float(q*b.scales[k/16])/2048));
}

ArgPack packed_args(uint weight_type, uint block_bytes, uint count, uint weight_src) {
    MvQ8Args a{};
    a.mv.nseg = 2;
    a.mv.tstride = Stride;
    a.tokens = count;
    for (uint i=0; i<2; ++i) {
        auto &s = a.mv.seg[i];
        s.w_lo = (1+i*64) * block_bytes;
        s.row_bytes = block_bytes;
        s.wtype = weight_type;
        s.nrows = 64;
        s.K = KWidth;
        s.tg_start = i;
        s.in_off = In;
        s.out_off = Out + 64*i;
        s.weight_src = weight_src;
        s.in2_off = -1; // no pre-quantized activations, as the scheduler sets for plain projections
    }
    ArgPack packed{};
    std::memcpy(packed.bytes, &a, sizeof(a));
    return packed;
}

template<class Block, uint WeightType, uint BlockK>
void verify() {
    constexpr uint PerRow = KWidth/BlockK;
    std::vector<Block> weight((1+Rows)*PerRow);
    for (uint i=0; i<weight.size(); ++i) init(weight[i], i*229);
    Device<Block> w(weight.size());
    w.put(weight);
    std::vector<float> arena(MaxTokens*Stride, Poison), expected = arena;
    for (uint t=0; t<MaxTokens; ++t)
        for (uint k=0; k<KWidth; ++k) arena[t*Stride+In+k] = input(t,k);
    Device<float> dn(arena.size()), dr(arena.size());
    for (uint count : {16u, 32u, 48u}) {
        expected = arena;
        // Dyadic inputs and small coefficients bound every partial integer
        // numerator below 2^24, regardless of the MMA reduction tree.
        for (uint t=0; t<count; ++t) for (uint row=0; row<Rows; ++row) {
            double dot = 0;
            for (uint k=0; k<KWidth; ++k)
                dot += double(input(t,k))*decode(weight[(1+row)*PerRow+k/BlockK],k%BlockK);
            expected[t*Stride+Out+row] = float(dot);
        }
        dn.put(arena);
        dr.put(arena);
        const auto *base = reinterpret_cast<const uchar *>(w.ptr);
        const uint src = count % 32 != 0;
        const uchar *main = src ? nullptr : base, *params = src ? base : nullptr;
        const auto a = packed_args(WeightType, PerRow*sizeof(Block), count, src);
        const dim3 grid(2, (count+31)/32, 1);
        if constexpr (WeightType == 8) {
            native_q8::native_q8_projection<<<grid,128>>>(main,params,dn.ptr,nullptr,nullptr,nullptr,a);
            reference_q8::adapter_q8_projection<<<grid,128>>>(main,params,dr.ptr,nullptr,nullptr,nullptr,a);
        } else {
            native_qk::native_qk_projection<<<grid,128>>>(main,params,dn.ptr,nullptr,nullptr,nullptr,a);
            reference_qk::adapter_qk_projection<<<grid,128>>>(main,params,dr.ptr,nullptr,nullptr,nullptr,a);
        }
        check(cudaGetLastError());
        std::vector<float> candidate(arena.size()), reference(arena.size());
        dn.get(candidate);
        dr.get(reference);
        for (uint i=0; i<expected.size(); ++i) {
            if (candidate[i] == expected[i] && reference[i] == expected[i]) continue;
            std::fprintf(stderr,"Q%u N%u word %u native %.9g adapter %.9g scalar %.9g\n",
                         WeightType,count,i,candidate[i],reference[i],expected[i]);
            std::exit(1);
        }
        std::printf("Q%u N%u: %u outputs and untouched guards match both references\n",WeightType,count,count*Rows);
    }
}
} // namespace

int main() {
    verify<block_q8_0,8,32>();
    verify<block_q5_K,13,256>();
    verify<block_q6_K,14,256>();
}

# CUDA dense FP16 projection differential test

Compile and run this test on a GPU matching `sm_75` (T4) or `sm_89` (L4):

```sh
nvcc -arch=sm_75 -std=c++17 -O3 --fmad=false -Icrates/inkspren-gpu/src/kernels \
  tests/gpu-kernels/cuda_dense_fp16.cu -o /tmp/cuda-dense-fp16
/tmp/cuda-dense-fp16
```

This binary compares the production CUDA projection kernels (both the native lane layout and the earlier GFX12 adapter) against an independent scalar oracle. It exercises `Q8_0`, `Q5_K`, and `Q6_K` weights across `K=512`, 128 output channels, and batch sizes of 16, 32, and 48 tokens, checking both weight pointers, input/output offsets, and untouched guard values. Because it uses dyadic inputs, the check is exact without assuming arbitrary FP16 matrix products match a scalar reduction. You don't need a GGUF file or an inference session to run it.

To build a comparison binary using the older layout, compile both `crates/inkspren-gpu/src/kernels/q8_wmma.hip` and `crates/inkspren-gpu/src/kernels/qk_wmma.hip` with `-DINK_CUDA_DENSE_GFX12_LAYOUT`. Setting a Rust environment variable without forwarding that define to the C++/CUDA compiler won't switch adapters, since the symbol names and dispatcher are identical. HIP always uses its original path. Note that this test only covers dense projections—not attention, routed experts, or single-token decode.

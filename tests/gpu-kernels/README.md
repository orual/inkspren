# Shared GPU kernel numerical smoke test

Compile these binaries from the repository root and run them on a matching GPU. To test the 8-bit encoded KV cache path as well, compile a second binary with `-DINK_KV8` and a different output path.

```sh
nvcc -arch=sm_75 -std=c++17 -O3 --fmad=false -Icrates/inkspren-gpu/src/kernels \
  tests/gpu-kernels/oracle.cu -o /tmp/ink-gpu-oracle-t4
nvcc -arch=sm_89 -std=c++17 -O3 --fmad=false -Icrates/inkspren-gpu/src/kernels \
  tests/gpu-kernels/oracle.cu -o /tmp/ink-gpu-oracle-l4
hipcc --offload-arch=gfx1201 -mno-wavefrontsize64 -x hip -std=c++17 \
  -O3 -ffp-contract=off -Wall -Wextra -Werror -Icrates/inkspren-gpu/src/kernels \
  tests/gpu-kernels/oracle.cu -o /tmp/ink-gpu-oracle-rocm
```

The oracle runs two checks:

- **Tensor adapter check:** Compares all 256 outputs of both the signed-byte and FP16 matrix adapters against scalar dot products, using nonzero accumulators across three consecutive K tiles.
- **Paged attention check:** Runs the production scalar paged-attention kernels across a pitched dense prefix, a published GPU page, a ragged page staged from host RAM, and the current token. An independent scalar softmax checks all 24 heads, including the 1,024-row relative-score cutoff, the current-row offset, the attention gate, and one attention sink.

FP16 and `KV8` are each checked against their own encoded inputs. This binary only tests the standalone kernels—it doesn't cover Rust pager admission, CUDA graph capture, or end-to-end inference.

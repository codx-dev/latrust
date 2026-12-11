# latrust-ml-kem

[![crates.io](https://img.shields.io/crates/v/latrust-ml-kem?label=latest)](https://crates.io/crates/latrust-ml-kem)
[![Documentation](https://docs.rs/latrust-ml-kem/badge.svg)](https://docs.rs/latrust-ml-kem/)
[![License](https://img.shields.io/crates/l/latrust-ml-kem.svg)]()

Lattice-Rust ML-KEM: a Rust implementation of lattice-based, “post-quantum” (until said otherwise) cryptography.

Currently research-only. With a good enough reason, can be productionized.

### CUDA

Enable the `cuda` feature to use `latrust_ml_kem::cuda::CudaKem`. Set `CUPQC_SDK_DIR` to the extracted cuPQC 0.6.1 SDK and make CUDA Toolkit 13.3 or later available through `CUDA_PATH` or `nvcc` on `PATH`. The default target is `sm_120` (RTX 5080). Set `CUDA_ARCH` to build for another supported GPU. Run the GPU tests with `just test-cuda`. [NVIDIA cuPQC release notes](https://docs.nvidia.com/cuda/cupqc/additional/release_notes.html)

Create output slots with `kem.batch(count)` and pass them directly from `keygen` to `encaps` and `decaps`. Each call waits for its CUDA stream. Use `upload` and `download` when moving bytes between the host and the GPU.

Run `just bench-simd` to compare the naive and SIMD backends with RustCrypto’s `ml-kem` and `libcrux-ml-kem`. `just bench-cuda` adds CUDA and includes SIMD when supported. Both commands time ML-KEM-768 keygen, encaps, and decaps for batches of 1 and 8. The two external crates process each item sequentially with identical randomness prepared before timing. CUDA timings include stream synchronization, and shared secrets are downloaded after timing to verify the round trip.

### Benchmarks

```
CUPQC_SDK_DIR="$HOME/opt/cupqc-sdk/latest" just bench-cuda
```

Results:

- Intel(R) Core(TM) i9-9900X CPU @ 3.50GHz
- NVIDIA GeForce RTX 5080

```
naive          keygen batch=1: 78.82 us/batch, 78.82 us/item, 12687 items/s
naive          encaps batch=1: 89.13 us/batch, 89.13 us/item, 11220 items/s
naive          decaps batch=1: 116.69 us/batch, 116.69 us/item, 8570 items/s
simd           keygen batch=1: 22.99 us/batch, 22.99 us/item, 43491 items/s
simd           encaps batch=1: 21.27 us/batch, 21.27 us/item, 47025 items/s
simd           decaps batch=1: 29.21 us/batch, 29.21 us/item, 34234 items/s
ml-kem         keygen batch=1: 24.18 us/batch, 24.18 us/item, 41358 items/s
ml-kem         encaps batch=1: 7.96 us/batch, 7.96 us/item, 125665 items/s
ml-kem         decaps batch=1: 13.38 us/batch, 13.38 us/item, 74735 items/s
libcrux-ml-kem keygen batch=1: 12.16 us/batch, 12.16 us/item, 82234 items/s
libcrux-ml-kem encaps batch=1: 13.23 us/batch, 13.23 us/item, 75562 items/s
libcrux-ml-kem decaps batch=1: 14.16 us/batch, 14.16 us/item, 70613 items/s
cuda           keygen batch=1: 201.21 us/batch, 201.21 us/item, 4970 items/s
cuda           encaps batch=1: 208.18 us/batch, 208.18 us/item, 4803 items/s
cuda           decaps batch=1: 208.30 us/batch, 208.30 us/item, 4801 items/s
naive          keygen batch=8: 632.68 us/batch, 79.09 us/item, 12645 items/s
naive          encaps batch=8: 736.25 us/batch, 92.03 us/item, 10866 items/s
naive          decaps batch=8: 954.23 us/batch, 119.28 us/item, 8384 items/s
simd           keygen batch=8: 149.20 us/batch, 18.65 us/item, 53621 items/s
simd           encaps batch=8: 159.71 us/batch, 19.96 us/item, 50090 items/s
simd           decaps batch=8: 188.81 us/batch, 23.60 us/item, 42370 items/s
ml-kem         keygen batch=8: 220.09 us/batch, 27.51 us/item, 36349 items/s
ml-kem         encaps batch=8: 63.39 us/batch, 7.92 us/item, 126195 items/s
ml-kem         decaps batch=8: 106.63 us/batch, 13.33 us/item, 75027 items/s
libcrux-ml-kem keygen batch=8: 96.91 us/batch, 12.11 us/item, 82548 items/s
libcrux-ml-kem encaps batch=8: 105.13 us/batch, 13.14 us/item, 76100 items/s
libcrux-ml-kem decaps batch=8: 112.93 us/batch, 14.12 us/item, 70839 items/s
cuda           keygen batch=8: 202.88 us/batch, 25.36 us/item, 39432 items/s
cuda           encaps batch=8: 208.87 us/batch, 26.11 us/item, 38301 items/s
cuda           decaps batch=8: 208.35 us/batch, 26.04 us/item, 38397 items/s
```

### Pending items

- [ ] implement other constants than ML-KEM-768
- [ ] formal verification (maybe lean prover?)
- [ ] zeroize keys
- [ ] profile and optimize

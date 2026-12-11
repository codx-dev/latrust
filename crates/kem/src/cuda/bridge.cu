#include <cuda_runtime.h>
#include <hash.hpp>
#include <pk.hpp>
#include <cstdint>

using namespace cupqc;

namespace {
template <auto F> using Kem = decltype(ML_KEM_768() + Function<F>() + Block() + BlockDim<128>());
using Keygen = Kem<function::Keygen>;
using Encaps = Kem<function::Encaps>;
using Decaps = Kem<function::Decaps>;
using Sha3_256Thread = decltype(SHA3_256() + Thread());
using Sha3_512Thread = decltype(SHA3_512() + Thread());
using Shake128 = decltype(SHAKE_128() + Thread());
using Shake256 = decltype(SHAKE_256() + Thread());

static_assert(Keygen::public_key_size == 1184 && Keygen::secret_key_size == 2400);
static_assert(Encaps::ciphertext_size == 1088 && Encaps::shared_secret_size == 32);

template <class Op> __device__ uint8_t* workspace_for(uint8_t* workspace, size_t item) {
    if constexpr (Op::workspace_size > 0) return workspace + item * Op::workspace_size;
    return nullptr;
}

__global__ void keygen_kernel(uint8_t* ek, uint8_t* dk, uint8_t* work, uint8_t* entropy) {
    __shared__ __align__(8) uint8_t smem[Keygen::shared_memory_size];
    const size_t i = blockIdx.x;
    Keygen().execute(ek + i * Keygen::public_key_size, dk + i * Keygen::secret_key_size,
                     entropy + i * Keygen::entropy_size, workspace_for<Keygen>(work, i), smem);
}

__global__ void encaps_kernel(const uint8_t* ek, uint8_t* shared, uint8_t* ct, uint8_t* work,
                              uint8_t* entropy) {
    __shared__ __align__(8) uint8_t smem[Encaps::shared_memory_size];
    const size_t i = blockIdx.x;
    Encaps().execute(ct + i * Encaps::ciphertext_size, shared + i * Encaps::shared_secret_size,
                     ek + i * Encaps::public_key_size, entropy + i * Encaps::entropy_size,
                     workspace_for<Encaps>(work, i), smem);
}

__global__ void decaps_kernel(const uint8_t* dk, const uint8_t* ct, uint8_t* shared,
                              uint8_t* work) {
    __shared__ __align__(8) uint8_t smem[Decaps::shared_memory_size];
    const size_t i = blockIdx.x;
    Decaps().execute(shared + i * Decaps::shared_secret_size, ct + i * Decaps::ciphertext_size,
                     dk + i * Decaps::secret_key_size, workspace_for<Decaps>(work, i), smem);
}

constexpr int sdk_error = -2;

template <class Op, bool needs_entropy, class Launch>
int run_pk(cudaStream_t stream, unsigned count, Launch launch) {
    uint8_t *work = nullptr, *entropy = nullptr;
    int status = 0;
    try {
        if constexpr (Op::workspace_size > 0) work = make_workspace<Op>(count, stream);
        if constexpr (needs_entropy) entropy = get_entropy<Op>(count, stream);
        launch(work, entropy);
        status = cudaGetLastError();
    } catch (...) {
        status = sdk_error;
    }
    // SDK allocations and releases are ordered on the same stream as the kernel.
    try {
        if (entropy) release_entropy(entropy, stream);
    } catch (...) {
        status = sdk_error;
    }
    try {
        if (work) destroy_workspace(work, stream);
    } catch (...) {
        status = sdk_error;
    }
    auto completed = cudaStreamSynchronize(stream);
    return status ? status : completed;
}

template <class Hash>
__device__ void digest(const uint8_t* data, size_t len, uint8_t* out, size_t out_len) {
    Hash hash{};
    hash.reset();
    if (len) hash.update(data, len);
    hash.finalize();
    hash.digest(out, out_len);
}

struct Span {
    size_t offset, len;
};
enum class HashAlgorithm : unsigned { Sha3_256, Sha3_512, Shake128, Shake256 };

template <class Hash>
__global__ void hash_batch(unsigned count, const uint8_t* data, const Span* spans,
                           size_t uniform_len, uint8_t* out, size_t out_len) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t stride = (uniform_len + 7) & ~size_t(7);
    const Span item = spans ? spans[i] : Span{i * stride, uniform_len};
    const size_t out_stride = (out_len + 7) & ~size_t(7);
    auto result = out + i * out_stride;
    digest<Hash>(item.len ? data + item.offset : nullptr, item.len, result, out_len);
    // Downloads copy the packed buffer, including alignment padding between digests.
    for (size_t j = out_len; j < out_stride; ++j) result[j] = 0;
}

__global__ void check_keys(unsigned count, const uint8_t* keys, bool secret, int* invalid) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr size_t encoded = Keygen::public_key_size - 32;
    if (secret) {
        const auto ek = keys + i * Keygen::secret_key_size + encoded;
        alignas(8) uint8_t hash[32];
        digest<Sha3_256Thread>(ek, Keygen::public_key_size, hash, sizeof(hash));
        unsigned diff = 0;
        for (unsigned j = 0; j < sizeof(hash); ++j)
            diff |= hash[j] ^ ek[Keygen::public_key_size + j];
        if (diff) atomicExch(invalid, 1);
    } else {
        const auto ek = keys + i * Keygen::public_key_size;
        for (size_t j = 0; j < encoded; j += 3) {
            const unsigned a = ek[j] | ((ek[j + 1] & 15u) << 8);
            const unsigned b = (ek[j + 1] >> 4) | (ek[j + 2] << 4);
            if (a >= 3329 || b >= 3329) {
                atomicExch(invalid, 1);
                return;
            }
        }
    }
}
} // namespace

extern "C" int latrust_keygen(cudaStream_t stream, unsigned n, uint8_t* ek, uint8_t* dk) {
    return run_pk<Keygen, true>(stream, n, [&](auto work, auto entropy) {
        keygen_kernel<<<n, Keygen::BlockDim, 0, stream>>>(ek, dk, work, entropy);
    });
}

extern "C" int latrust_encaps(cudaStream_t stream, unsigned n, const uint8_t* ek, uint8_t* shared,
                              uint8_t* ct) {
    return run_pk<Encaps, true>(stream, n, [&](auto work, auto entropy) {
        encaps_kernel<<<n, Encaps::BlockDim, 0, stream>>>(ek, shared, ct, work, entropy);
    });
}

extern "C" int latrust_decaps(cudaStream_t stream, unsigned n, const uint8_t* dk, const uint8_t* ct,
                              uint8_t* shared) {
    return run_pk<Decaps, false>(stream, n, [&](auto work, auto) {
        decaps_kernel<<<n, Decaps::BlockDim, 0, stream>>>(dk, ct, shared, work);
    });
}

extern "C" int latrust_check_keys(cudaStream_t stream, unsigned n, const uint8_t* keys, bool secret,
                                  int* flag) {
    auto status = cudaMemsetAsync(flag, 0, sizeof(int), stream);
    if (status != cudaSuccess) return status;
    check_keys<<<(n + 127) / 128, 128, 0, stream>>>(n, keys, secret, flag);
    status = cudaGetLastError();
    int invalid = 0;
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(&invalid, flag, sizeof(int), cudaMemcpyDeviceToHost, stream);
    auto completed = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) return status;
    if (completed != cudaSuccess) return completed;
    return invalid ? -1 : 0;
}

extern "C" int latrust_hash(cudaStream_t stream, unsigned n, HashAlgorithm algorithm,
                            const uint8_t* data, const Span* spans, size_t uniform_len,
                            uint8_t* out, size_t out_len) {
    const unsigned blocks = (n + 127) / 128;
    switch (algorithm) {
    case HashAlgorithm::Sha3_256:
        hash_batch<Sha3_256Thread>
            <<<blocks, 128, 0, stream>>>(n, data, spans, uniform_len, out, out_len);
        break;
    case HashAlgorithm::Sha3_512:
        hash_batch<Sha3_512Thread>
            <<<blocks, 128, 0, stream>>>(n, data, spans, uniform_len, out, out_len);
        break;
    case HashAlgorithm::Shake128:
        hash_batch<Shake128><<<blocks, 128, 0, stream>>>(n, data, spans, uniform_len, out, out_len);
        break;
    case HashAlgorithm::Shake256:
        hash_batch<Shake256><<<blocks, 128, 0, stream>>>(n, data, spans, uniform_len, out, out_len);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    auto status = cudaGetLastError();
    auto completed = cudaStreamSynchronize(stream);
    return status != cudaSuccess ? status : completed;
}

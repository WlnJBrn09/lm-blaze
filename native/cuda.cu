#include "grouped.hpp"
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace blaze {
namespace {
using BF16 = __nv_bfloat16;
constexpr int block = 256;
int blocks(int n) {
    return 1 + (n - 1) / block;
}
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(status));
}

__device__ float warp_sum(float x) {
    for (int i = 16; i; i /= 2)
        x += __shfl_down_sync(0xffffffff, x, i);
    return x;
}
// Only thread 0 consumes the result.
__device__ float block_sum(float x, float* warp) {
    const int lane = threadIdx.x % 32, id = threadIdx.x / 32;
    x = warp_sum(x);
    if (!lane)
        warp[id] = x;
    __syncthreads();
    return id == 0 ? warp_sum(lane < block / 32 ? warp[lane] : 0.f) : 0.f;
}

#include "grouped.cuh"
#include "token_loss.cuh"

// The grouped kernels map threads modulo the tile width; block must also hold
// every gate direction on the first tile block.
static_assert(block % grouped::tile == 0, "grouped tile must divide block size");
static_assert(grouped::max_rank <= block, "gate update needs one thread per direction");

template <class T>
__global__ void profile_kernel(int n, int d, int o, const T* x, const T* dy, float* sum) {
    __shared__ float partial[2][block / 32];
    const int row = blockIdx.x;
    float xx = 0, gg = 0;
    for (int i = threadIdx.x; i < d; i += block) {
        float v = float(x[row * d + i]);
        xx += v * v;
    }
    for (int i = threadIdx.x; i < o; i += block) {
        float v = float(dy[row * o + i]);
        gg += v * v;
    }
    xx = block_sum(xx, partial[0]);
    gg = block_sum(gg, partial[1]);
    if (threadIdx.x == 0)
        atomicAdd(sum, (xx / d) * (gg / o) / n);
}

__global__ void cast_kernel(const float* src, BF16* dst, int count) {
    int i = blockIdx.x * block + threadIdx.x;
    if (i < count)
        dst[i] = BF16(src[i]);
}
template <class T>
__global__ void gate_kernel(const T* raw, T* z, const float* e, float scale, int count, int r) {
    int i = blockIdx.x * block + threadIdx.x;
    if (i < count)
        z[i] = T(float(raw[i]) * (scale * e[i % r]));
}

// Each block processes 32 rows and up to 32 columns. Reduce across rows
// before a single atomic per gate, shared across all calls to this site.
template <class T>
__global__ void gate_grad_kernel(const T* raw, T* z, T* u, const float* e, float* de, float scale, int n,
                                 int r) {
    __shared__ float partial[8][32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int col = blockIdx.y * 32 + lane;
    float sum = 0;
    if (col < r) {
        float gate = scale * e[col];
        for (int k = 0; k < 32; k += 8) {
            int row = blockIdx.x * 32 + warp + k;
            if (row >= n)
                break;
            int i = row * r + col;
            float a = float(raw[i]), b = float(u[i]);
            sum += a * b;
            z[i] = T(a * gate);
            u[i] = T(b * gate);
        }
    }
    partial[warp][lane] = sum;
    __syncthreads();
    if (warp == 0 && col < r) {
        for (int w = 1; w < 8; ++w)
            sum += partial[w][lane];
        atomicAdd(de + col, scale * sum);
    }
}
__global__ void diag_kernel(float* x, int r) {
    int j = blockIdx.x * block + threadIdx.x;
    if (j < r)
        x[j * r + j] -= 1;
}
template <class T>
__global__ void update_kernel(float* w, int n, Update u, T* cache, int r, int* status) {
    int i = blockIdx.x * block + threadIdx.x;
    if (i >= n)
        return;
    if (!grouped::adam(w, n, i, u, 0))
        atomicOr(status, 1);
    if constexpr (std::is_same_v<T, BF16>) {
        if (i < n - r)
            cache[i] = BF16(w[i]);
    }
}

__global__ void score_kernel(const float* w, int d, int o, int r, float* scores) {
    __shared__ float partial[block / 32];
    int j = blockIdx.x, n = (d + o + 1) * r;
    const float *s = w + Sensitivity * n, *u = w + Uncertainty * n;
    float sum = 0;
    for (int k = threadIdx.x; k < d; k += block) {
        int i = j * d + k;
        sum += s[i] * u[i] / d;
    }
    for (int k = threadIdx.x; k < o; k += block) {
        int i = r * d + j * o + k;
        sum += s[i] * u[i] / o;
    }
    sum = block_sum(sum, partial);
    if (threadIdx.x == 0) {
        int i = r * (d + o) + j;
        scores[j] = sum + s[i] * u[i];
    }
}

__global__ void pack_kernel(float* dest, const float* src, int d, int o, int r, const int* keep,
                            int count) {
    int i = blockIdx.x * block + threadIdx.x;
    int size = count * (d + o + 1);
    if (i >= Planes * size)
        return;
    int plane = i / size, offset = i % size;
    int start = offset < d * count ? 0 : (offset < (d + o) * count ? d : d + o);
    int width = start == 0 ? d : (start == d ? o : 1);
    offset -= start * count;
    dest[i] = src[plane * r * (d + o + 1) + start * r + keep[offset / width] * width + offset % width];
}

template <class T> struct Gpu {
    using Scalar = T;
    static constexpr bool device_loss = true, group_updates = true;
    grouped::Group batch{};
    float* workspace = nullptr;
    bool fusion = true;
    static int batch_rows(int n, int, int) { return n; }
    cudaStream_t stream;
    cublasHandle_t handle;
    int* indices = nullptr;
    int* invalid = nullptr;
    int capacity = 0;
    explicit Gpu(void* raw) : stream(static_cast<cudaStream_t>(raw)) {
        if (auto f = std::getenv("BLAZE_CUDA_FUSION"))
            fusion = std::string(f) != "0";
        check(cublasCreate(&handle));
        try {
            check(cublasSetStream(handle, stream));
            check(cudaMalloc(&invalid, sizeof(int)));
            check(cudaMemsetAsync(invalid, 0, sizeof(int), stream));
        } catch (...) {
            if (invalid)
                cudaFree(invalid);
            cublasDestroy(handle);
            throw;
        }
    }
    ~Gpu() {
        if (workspace)
            release(workspace);
        cudaFree(invalid);
        if (indices)
            cudaFree(indices);
        cublasDestroy(handle);
    }
    static void* allocate(size_t n) {
        void* ptr;
        check(cudaMalloc(&ptr, n));
        return ptr;
    }
    static void release(void* p) { cudaFree(p); }
    static const T* factors(float* w, T* cache) {
        if constexpr (std::is_same_v<T, float>)
            return w;
        else
            return cache;
    }
    void synchronize() {
        int status = 0;
        check(cudaMemcpyAsync(&status, invalid, sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (status & 2) {
            // Invalid loss inputs do not corrupt adapter state, so report them
            // once and let later calls run. Keep bit 1 sticky: a nonfinite
            // optimizer update requires reloading from a checkpoint.
            int sticky = status & 1;
            check(cudaMemcpyAsync(invalid, &sticky, sizeof(int), cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
            throw std::runtime_error("invalid label, nonfinite loss or policy data");
        }
        if (status & 1)
            throw std::runtime_error("nonfinite optimizer update");
    }
    void zero(float* p, int n) { check(cudaMemsetAsync(p, 0, n * sizeof(float), stream)); }
    void copy(float* dst, const float* src, int n) {
        check(cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    void upload(float* p, const float* host, size_t n) {
        check(cudaMemcpyAsync(p, host, n * sizeof(float), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }
    void download(float* host, const float* p, size_t n) {
        check(cudaMemcpyAsync(host, p, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        synchronize();
    }
    void cast(const float* src, BF16* dst, int n) {
        cast_kernel<<<blocks(n), block, 0, stream>>>(src, dst, n);
        check(cudaGetLastError());
    }
    void token_loss(const BlazeTokens& tokens) {
        zero(tokens.loss, 1);
        loss_kernel<T><<<tokens.rows, block, 0, stream>>>(tokens, invalid);
        check(cudaGetLastError());
    }
    void observe(int n, int d, int o, const T* x, const T* dy, float* sum) {
        profile_kernel<<<n, block, 0, stream>>>(n, d, o, x, dy, sum);
        check(cudaGetLastError());
    }
    // cuBLAS operates on column-major matrices. Compute C^T = op(B)^T op(A)^T.
    template <class X, class Y>
    void gemm(bool ta, bool tb, int m, int n, int k, const X* a, const X* b, Y* c, float alpha = 1,
              float beta = 0) {
        constexpr auto type = std::is_same_v<X, float> ? CUDA_R_32F : CUDA_R_16BF;
        constexpr auto out = std::is_same_v<Y, float> ? CUDA_R_32F : CUDA_R_16BF;
        check(cublasGemmEx(handle, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m,
                           k, &alpha, b, type, tb ? k : n, a, type, ta ? m : k, &beta, c, out, n,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    void gate(const T* raw, T* z, const float* e, float scale, int n, int r) {
        gate_kernel<<<blocks(n * r), block, 0, stream>>>(raw, z, e, scale, n * r, r);
        check(cudaGetLastError());
    }
    void gate_backward(const T* raw, T* z, T* u, const float* e, float* de, float scale, int n, int r) {
        dim3 grid((n + 31) / 32, (r + 31) / 32);
        gate_grad_kernel<<<grid, block, 0, stream>>>(raw, z, u, e, de, scale, n, r);
        check(cudaGetLastError());
    }
    void subtract_identity(float* x, int r) {
        diag_kernel<<<blocks(r), block, 0, stream>>>(x, r);
        check(cudaGetLastError());
    }
    bool enqueue(float* state, T* cache, Update u, int d, int o, int r) {
        if (!fusion || r > grouped::max_rank)
            return false;
        batch.push(state, cache, u, d, o, r);
        if (batch.count == grouped::capacity)
            flush();
        return true;
    }
    void flush() {
        if (!batch.count)
            return;
        if (batch.gram_rank) {
            if (!workspace)
                workspace = static_cast<float*>(
                    allocate(2 * grouped::capacity * grouped::gram_stride * sizeof(float)));
            const dim3 grid(batch.gram_rank * batch.gram_rank, batch.count, 2);
            gram_kernel<<<grid, block, 0, stream>>>(batch, workspace);
            check(cudaGetLastError());
        }
        grouped_kernel<T><<<batch.blocks, block, 0, stream>>>(batch, workspace, invalid);
        check(cudaGetLastError());
        batch.reset();
    }
    void update(float* w, int n, Update u, T* cache, int r) {
        update_kernel<<<blocks(n), block, 0, stream>>>(w, n, u, cache, r, invalid);
        check(cudaGetLastError());
    }
    void score(const float* w, int d, int o, int r, float* scores) {
        score_kernel<<<r, block, 0, stream>>>(w, d, o, r, scores);
        check(cudaGetLastError());
    }
    void mask(float* e, int r, const int* keep, int count) {
        int start = 0;
        for (int j = 0; j <= count; ++j) {
            int end = j < count ? keep[j] : r;
            if (end > start)
                zero(e + start, end - start);
            start = end + 1;
        }
    }
    void pack(float* dest, const float* src, int d, int o, int r, const int* keep, int count) {
        if (count > capacity) {
            int* next = static_cast<int*>(allocate(count * sizeof(int)));
            if (indices)
                release(indices);
            indices = next;
            capacity = count;
        }
        check(cudaMemcpyAsync(indices, keep, count * sizeof(int), cudaMemcpyHostToDevice, stream));
        pack_kernel<<<blocks(Planes * count * (d + o + 1)), block, 0, stream>>>(dest, src, d, o, r,
                                                                                indices, count);
        check(cudaGetLastError());
        synchronize();
    }
};
} // namespace
Backend* gpu(int sites, bool bf16, void* stream) {
    if (bf16)
        return new Model<Gpu<BF16>>(sites, stream);
    return new Model<Gpu<float>>(sites, stream);
}
} // namespace blaze

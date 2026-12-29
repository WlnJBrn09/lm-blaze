#pragma once
#include <algorithm>

namespace blaze::skinny {
// X A^T: share four factor rows and two token rows across eight dot products.
// Use the same kernel for the small Gram matrices.
inline void project(int m, int n, int k, const float* a, const float* b, float* __restrict__ c) {
    int rows = m - m % 2;
    for (int i = 0; i < rows; i += 2) {
        int j = 0;
        for (; j <= n - 4; j += 4) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            const float *x = a + i * k, *w = b + j * k;
#pragma omp simd reduction(+ : s0, s1, s2, s3, t0, t1, t2, t3)
            for (int h = 0; h < k; h++) {
                float u = x[h], v = x[k + h];
                s0 += u * w[h];
                s1 += u * w[k + h];
                s2 += u * w[2 * k + h];
                s3 += u * w[3 * k + h];
                t0 += v * w[h];
                t1 += v * w[k + h];
                t2 += v * w[2 * k + h];
                t3 += v * w[3 * k + h];
            }
            auto out = c + i * n + j;
            out[0] = s0;
            out[1] = s1;
            out[2] = s2;
            out[3] = s3;
            out[n] = t0;
            out[n + 1] = t1;
            out[n + 2] = t2;
            out[n + 3] = t3;
        }
        for (; j < n; ++j) {
            float s = 0, t = 0;
#pragma omp simd reduction(+ : s, t)
            for (int h = 0; h < k; h++) {
                s += a[i * k + h] * b[j * k + h];
                t += a[(i + 1) * k + h] * b[j * k + h];
            }
            c[i * n + j] = s;
            c[(i + 1) * n + j] = t;
        }
    }
    if (rows < m)
        for (int j = 0; j < n; ++j) {
            float s = 0;
#pragma omp simd reduction(+ : s)
            for (int h = 0; h < k; h++)
                s += a[rows * k + h] * b[j * k + h];
            c[rows * n + j] = s;
        }
}

// X B and U^T X: accumulate four partial rows in registers. For the
// transposed case, tile over tokens too, so wide activations remain in L2.
template <bool Transpose, int Rank = 0>
inline void product(int m, int n, int inner, const float* a, const float* b, float* __restrict__ c,
                    float alpha, bool accumulate) {
    const int k = Rank == 0 ? inner : Rank;
    if (k == 0) {
        if (!accumulate)
            for (int i = 0; i < m; ++i)
                std::fill_n(c + i * n, n, 0.f);
        return;
    }
    constexpr int tile = 16;
    int i = 0;
    for (; i <= m - 4; i += 4) {
        int limit = 0;
        for (int start = 0; start < k; start = limit) {
            limit = Transpose ? start + std::min(k - start, 32) : k;
            int j = 0;
            for (; j <= n - tile; j += tile) {
                float r0[tile] = {}, r1[tile] = {}, r2[tile] = {}, r3[tile] = {};
                float* out = c + i * n + j;
                if (accumulate || start) {
                    for (int q = 0; q < tile; q++) {
                        r0[q] = out[q];
                        r1[q] = out[n + q];
                        r2[q] = out[2 * n + q];
                        r3[q] = out[3 * n + q];
                    }
                }
                for (int h = start; h < limit; h++) {
                    const float* w = a + (Transpose ? h * m + i : i * k + h);
                    const int stride = Transpose ? 1 : k;
                    float w0 = w[0] * alpha, w1 = w[stride] * alpha, w2 = w[2 * stride] * alpha,
                          w3 = w[3 * stride] * alpha;
#pragma omp simd
                    for (int q = 0; q < tile; q++) {
                        float x = b[h * n + j + q];
                        r0[q] += w0 * x;
                        r1[q] += w1 * x;
                        r2[q] += w2 * x;
                        r3[q] += w3 * x;
                    }
                }
                for (int q = 0; q < tile; q++) {
                    out[q] = r0[q];
                    out[n + q] = r1[q];
                    out[2 * n + q] = r2[q];
                    out[3 * n + q] = r3[q];
                }
            }
            for (int row = i; row < i + 4; row++)
                for (int col = j; col < n; col++) {
                    float s = (accumulate || start) ? c[row * n + col] : 0;
                    for (int h = start; h < limit; h++)
                        s += alpha * a[Transpose ? h * m + row : row * k + h] * b[h * n + col];
                    c[row * n + col] = s;
                }
        }
    }
    for (; i < m; ++i) {
        if (!accumulate)
            std::fill_n(c + i * n, n, 0.f);
        for (int h = 0; h < k; h++) {
            float scale = alpha * a[Transpose ? h * m + i : i * k + h];
            for (int j = 0; j < n; ++j)
                c[i * n + j] += scale * b[h * n + j];
        }
    }
}
// Propagate common ranks as compile-time constants into the inner loop.
template <bool Transpose>
inline void expand(int m, int n, int k, const float* a, const float* b, float* c, float alpha,
                   bool accumulate) {
    if constexpr (!Transpose) {
        if (alpha != 1 || accumulate)
            return product<false>(m, n, k, a, b, c, alpha, accumulate);
        if (k == 4)
            return product<false, 4>(m, n, k, a, b, c, 1.f, false);
        if (k == 8)
            return product<false, 8>(m, n, k, a, b, c, 1.f, false);
        if (k == 16)
            return product<false, 16>(m, n, k, a, b, c, 1.f, false);
    }
    product<Transpose>(m, n, k, a, b, c, alpha, accumulate);
}
} // namespace blaze::skinny

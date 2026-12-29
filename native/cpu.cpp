#include "model.hpp"
#include "skinny.hpp"

namespace blaze {
namespace {
struct Cpu {
    using Scalar = float;
    static constexpr bool device_loss = false, group_updates = false;
    explicit Cpu(void*) {}
    static int batch_rows(int n, int d, int o) {
        return std::min(n, std::max(8, 262144 / (d + o) / 8 * 8));
    }
    static void* allocate(size_t n) { return ::operator new(n); }
    static void release(void* p) { ::operator delete(p); }
    static const float* factors(float* w, float*) { return w; }
    void synchronize() {}
    void zero(float* p, int n) { std::fill_n(p, n, 0.f); }
    void copy(float* dst, const float* src, int n) { std::copy_n(src, n, dst); }
    void upload(float* p, const float* host, size_t n) { std::copy_n(host, n, p); }
    void download(float* host, const float* p, size_t n) { std::copy_n(p, n, host); }

    void observe(int n, int d, int o, const float* x, const float* dy, float* sum) {
        double value = 0;
        for (int i = 0; i < n; ++i) {
            double xx = 0, gg = 0;
            for (int k = 0; k < d; ++k)
                xx += double(x[k]) * x[k];
            for (int k = 0; k < o; ++k)
                gg += double(dy[k]) * dy[k];
            value += xx * gg;
            x += d;
            dy += o;
        }
        *sum += float(value / (double(d) * o * n));
    }

    // Only skinny products, with at least one dimension equal to rank.
    void gemm(bool ta, bool tb, int m, int n, int k, const float* a, const float* b,
              float* __restrict__ c, float alpha = 1, float beta = 0) {
        if (tb)
            skinny::project(m, n, k, a, b, c);
        else if (ta)
            skinny::expand<true>(m, n, k, a, b, c, alpha, beta != 0);
        else
            skinny::expand<false>(m, n, k, a, b, c, alpha, beta != 0);
    }

    void gate(const float* raw, float* z, const float* e, float scale, int n, int r) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < r; ++j)
                z[i * r + j] = raw[i * r + j] * (e[j] * scale);
    }
    void gate_backward(const float* raw, float* z, float* u, const float* e, float* de, float scale,
                       int n, int r) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < r; ++j) {
                int k = i * r + j;
                de[j] += scale * raw[k] * u[k];
                z[k] = raw[k] * (e[j] * scale);
                u[k] *= e[j] * scale;
            }
    }
    void subtract_identity(float* gram, int r) {
        for (int j = 0; j < r; ++j)
            gram[j * r + j] -= 1;
    }

    void update(float* w, int n, Update u, float*, int) {
        float *m = w + First * n, *v = w + Second * n, *s = w + Sensitivity * n,
              *unc = w + Uncertainty * n, *g = w + Grad * n;
        unsigned invalid = 0;
#pragma omp simd reduction(| : invalid)
        for (int i = 0; i < n; ++i) {
            float grad = g[i], instant = std::abs(w[i] * grad);
            s[i] = .85f * s[i] + .15f * instant;
            unc[i] = .85f * unc[i] + .15f * std::abs(instant - s[i]);
            m[i] = .9f * m[i] + .1f * grad;
            v[i] = .999f * v[i] + .001f * grad * grad;
            w[i] -= u.lr * (m[i] * u.correction1) / (std::sqrt(v[i] * u.correction2) + 1e-8f);
            invalid |= !(std::isfinite(w[i]) & std::isfinite(s[i]) & std::isfinite(v[i]));
            g[i] = 0;
        }
        if (invalid)
            throw std::runtime_error("nonfinite optimizer update");
    }
    void score(const float* w, int d, int o, int r, float* scores) {
        int n = (d + o + 1) * r;
        auto s = [&](int i) { return w[Sensitivity * n + i] * w[Uncertainty * n + i]; };
        for (int j = 0; j < r; ++j) {
            float a = 0, b = 0;
            for (int k = 0; k < d; ++k)
                a += s(j * d + k);
            for (int k = 0; k < o; ++k)
                b += s(r * d + j * o + k);
            scores[j] = a / d + b / o + s((d + o) * r + j);
        }
    }
    void mask(float* e, int r, const int* keep, int count) {
        int k = 0;
        for (int j = 0; j < r; ++j) {
            if (k < count && j == keep[k])
                ++k;
            else
                e[j] = 0;
        }
    }
    void pack(float* dest, const float* src, int d, int o, int r, const int* keep, int count) {
        for (int p = 0; p < Planes; ++p) {
            for (int width : {d, o, 1}) {
                for (int j = 0; j < count; ++j)
                    std::copy_n(src + keep[j] * width, width, dest + j * width);
                dest += count * width;
                src += r * width;
            }
        }
    }
};
} // namespace

Backend* cpu(int sites) {
    return new Model<Cpu>(sites, nullptr);
}
} // namespace blaze

#pragma once
#include "backend.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace blaze {
// Matrices are row-major. A is [r,d], B is [r,o], E is [r].
// Each state plane packs A, B, E consecutively. Gradients are the last plane.
enum Plane { Weight, First, Second, Sensitivity, Uncertainty, Grad, Planes };

inline void orthonormal(float* matrix, int r, int width, std::mt19937_64& rng) {
    if (r < 0 || width < 0 || r > width || (r && !matrix))
        throw std::invalid_argument("invalid orthonormal dimensions");
    std::normal_distribution<float> normal;
    for (int i = 0; i < r; ++i) {
        auto row = matrix + i * width;
        for (int k = 0; k < width; ++k)
            row[k] = normal(rng);
        // Reorthogonalize in double precision. A single float Gram-Schmidt
        // pass loses orthogonality badly when the random rows are nearly
        // dependent (and this initial basis is otherwise left untouched).
        for (int pass = 0; pass < 2; ++pass)
            for (int j = 0; j < i; ++j) {
                auto prev = matrix + j * width;
                double dot = 0;
                for (int k = 0; k < width; ++k)
                    dot += double(row[k]) * double(prev[k]);
                for (int k = 0; k < width; ++k)
                    row[k] = float(double(row[k]) - dot * double(prev[k]));
            }
        double norm = 0;
        for (int k = 0; k < width; ++k)
            norm += double(row[k]) * double(row[k]);
        if (!(norm > 0) || !std::isfinite(norm))
            throw std::runtime_error("degenerate orthonormal initialization");
        float inv = float(1.0 / std::sqrt(norm));
        for (int k = 0; k < width; ++k)
            row[k] *= inv;
    }
}

template <class Ops> class Model final : public Backend {
    using T = typename Ops::Scalar;
    struct Release {
        void operator()(void* p) const { Ops::release(p); }
    };
    template <class U> struct Buffer {
        std::unique_ptr<U, Release> storage;
        size_t capacity = 0;
        U* get() const { return storage.get(); }
        U* reserve(size_t count) {
            if (count > capacity) {
                storage.reset(static_cast<U*>(Ops::allocate(count * sizeof(U))));
                capacity = count;
            }
            return get();
        }
    };
    struct Layer {
        int d = 0, o = 0, r = 0;
        float scale = 0;
        Buffer<float> state;
        Buffer<T> cache;
        int size() const { return (d + o + 1) * r; }
        float* weights() { return state.get(); }
        float* gate() { return weights() + (d + o) * r; }
        float* grad() { return weights() + Grad * size(); }
        const T* factors() { return Ops::factors(weights(), cache.get()); }
    };

    Ops ops;
    std::vector<Layer> layers;
    Buffer<float> probes, ranks, gram;
    Buffer<T> scratch;

    void refresh(Layer& l) {
        if constexpr (!std::is_same_v<T, float>) {
            int count = l.r * (l.d + l.o);
            ops.cast(l.weights(), l.cache.reserve(count), count);
        }
    }

    // Gradient of gamma * ||M M^T - I||_F^2.
    void regularize(float* m, float* g, int r, int width, float gamma) {
        float* temp = gram.reserve(r * r);
        ops.gemm(false, true, r, r, width, m, m, temp);
        ops.subtract_identity(temp, r);
        ops.gemm(false, false, r, width, r, temp, m, g, 4 * gamma, 1);
    }

    static void check_rows(const Layer& l, int rows) {
        if (rows <= 0 || 2LL * rows * l.r > INT_MAX || 1LL * rows * l.d > INT_MAX ||
            1LL * rows * l.o > INT_MAX)
            throw std::invalid_argument("invalid row count");
    }

  public:
    explicit Model(int n, void* stream) : ops(stream), layers(n) {
        ops.zero(probes.reserve(2 * n), 2 * n);
    }

    void init(int id, int d, int o, int r, float scale, uint64_t seed) override {
        if (id < 0 || static_cast<size_t>(id) >= layers.size())
            throw std::out_of_range("invalid site");
        auto& l = layers.at(id);
        const long long total = static_cast<long long>(d) + o + 1;
        if (d <= 0 || o <= 0 || r < 0 || r > std::min(d, o) || total > INT_MAX ||
            total * r > INT_MAX / Planes || !std::isfinite(scale) || scale < 0)
            throw std::invalid_argument("invalid site dimensions");
        l.d = d;
        l.o = o;
        l.r = r;
        l.scale = scale;
        if (!r)
            return;
        const int size = l.size();
        auto p = l.state.reserve(Planes * size);
        ops.zero(p, Planes * size);
        std::vector<float> host((d + o) * r);
        std::mt19937_64 rng(seed);
        orthonormal(host.data(), r, d, rng);
        orthonormal(host.data() + r * d, r, o, rng);
        ops.upload(p, host.data(), host.size());
        refresh(l);
    }

    void token_loss(const BlazeTokens& tokens) override {
        if constexpr (Ops::device_loss)
            ops.token_loss(tokens);
        else
            throw std::logic_error("CPU loss is implemented by the Rust host");
    }

    void observe(int id, int group, int rows, const void* x, const void* dy) override {
        auto& l = layers.at(id);
        if ((group != 0 && group != 1) || !x || !dy)
            throw std::invalid_argument("invalid observation");
        check_rows(l, rows);
        ops.observe(rows, l.d, l.o, static_cast<const T*>(x), static_cast<const T*>(dy),
                    probes.get() + 2 * id + group);
    }

    void profile(float* host) override {
        if (!host && !layers.empty())
            throw std::invalid_argument("null profile buffer");
        ops.download(host, probes.get(), layers.size() * 2);
    }

    void forward(int id, int n, const void* x, void* delta, bool add, void* tape) override {
        auto& l = layers.at(id);
        if (!l.r || !x || !delta)
            throw std::invalid_argument("invalid forward buffers");
        check_rows(l, n);
        int r = l.r;
        const T* a = l.factors();
        T* z = scratch.reserve(2 * n * r);
        auto raw = tape ? static_cast<T*>(tape) : z;
        ops.gemm(false, true, n, r, l.d, static_cast<const T*>(x), a, raw);
        ops.gate(raw, z, l.gate(), l.scale, n, r);
        ops.gemm(false, false, n, l.o, r, z, a + r * l.d, static_cast<T*>(delta), 1, add ? 1 : 0);
    }

    void backward(int id, int n, const void* x, const void* dy, void* dx, const void* tape) override {
        auto& l = layers.at(id);
        if (!l.r || !x || !dy)
            throw std::invalid_argument("invalid backward buffers");
        check_rows(l, n);
        // On CPU keep a tile of X and dY hot through both gradient products.
        // CUDA dispatches one full batch per call to maximize parallelism.
        int tile = Ops::batch_rows(n, l.d, l.o);
        for (int row = 0; row < n; row += std::min(tile, n - row)) {
            backward_tile(l, std::min(tile, n - row), static_cast<const T*>(x) + row * l.d,
                          static_cast<const T*>(dy) + row * l.o,
                          dx ? static_cast<T*>(dx) + row * l.d : nullptr,
                          tape ? static_cast<const T*>(tape) + row * l.r : nullptr);
        }
    }

    void backward_tile(Layer& l, int n, const T* input, const T* upstream, T* dx, const T* tape) {
        int r = l.r;
        const T* a = l.factors();
        const T* b = a + r * l.d;
        // The host can retain X A^T or trade one more GEMM for lower memory.
        T* z = scratch.reserve(2 * n * r);
        T* u = z + n * r;
        if (!tape)
            ops.gemm(false, true, n, r, l.d, input, a, z);
        ops.gemm(false, true, n, r, l.o, upstream, b, u);
        float* da = l.grad();
        float* db = da + r * l.d;
        ops.gate_backward(tape ? tape : z, z, u, l.gate(), db + r * l.o, l.scale, n, r);
        ops.gemm(true, false, r, l.o, n, z, upstream, db, 1, 1);
        ops.gemm(true, false, r, l.d, n, u, input, da, 1, 1);
        if (dx)
            ops.gemm(false, false, n, l.d, r, u, a, static_cast<T*>(dx));
    }

    void gradients(float* packet, const uint8_t* used, bool restore) override {
        if (!packet || (restore && !used))
            throw std::invalid_argument("invalid gradient packet");
        for (size_t i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];
            if (!l.r)
                continue;
            if (!restore)
                ops.copy(packet, l.grad(), l.size());
            else if (used[i])
                ops.copy(l.grad(), packet, l.size());
            packet += l.size();
        }
    }

    void step(const Update* updates, float* scores) override {
        if (!updates)
            throw std::invalid_argument("null update array");
        for (size_t i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];
            const auto& update = updates[i];
            if (!l.r || !update.lr)
                continue;
            if constexpr (Ops::group_updates) {
                if (ops.enqueue(l.weights(), l.cache.get(), update, l.d, l.o, l.r))
                    continue;
            }
            if (update.orthogonal != 0) {
                regularize(l.weights(), l.grad(), l.r, l.d, update.orthogonal);
                regularize(l.weights() + l.r * l.d, l.grad() + l.r * l.d, l.r, l.o, update.orthogonal);
            }
            ops.update(l.weights(), l.size(), update, l.cache.get(), l.r);
        }
        if constexpr (Ops::group_updates)
            ops.flush();
        if (!scores)
            return;
        int total = 0;
        for (const auto& l : layers)
            total += l.r;
        ranks.reserve(total);
        int offset = 0;
        for (auto& l : layers) {
            if (!l.r)
                continue;
            ops.score(l.weights(), l.d, l.o, l.r, ranks.get() + offset);
            offset += l.r;
        }
        ops.download(scores, ranks.get(), total);
    }

    void prune(int id, int count, const int* keep, bool compact) override {
        auto& l = layers.at(id);
        if (count < 0 || count > l.r || (count && !keep))
            throw std::invalid_argument("invalid prune count");
        for (int j = 0; j < count; ++j)
            if (keep[j] < 0 || keep[j] >= l.r || (j && keep[j] <= keep[j - 1]))
                throw std::invalid_argument("invalid prune indices");
        if (count == l.r)
            return;
        if (!compact) {
            ops.mask(l.gate(), l.r, keep, count);
            return;
        }
        if (!count) {
            l.state = {};
            l.cache = {};
            l.r = 0;
            return;
        }
        Buffer<float> next;
        auto p = next.reserve(Planes * count * (l.d + l.o + 1));
        ops.pack(p, l.weights(), l.d, l.o, l.r, keep, count);
        l.state = std::move(next);
        l.r = count;
        l.cache = {};
        refresh(l);
    }

    void snapshot(int id, float* host, bool restore) override {
        auto& l = layers.at(id);
        if (!l.r)
            return;
        if (!host)
            throw std::invalid_argument("null state buffer");
        if (restore) {
            ops.upload(l.weights(), host, Grad * l.size());
            refresh(l);
        } else
            ops.download(host, l.weights(), Grad * l.size());
    }

    void synchronize() override { ops.synchronize(); }
};
} // namespace blaze

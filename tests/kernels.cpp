// Compare the tiled CPU products and pruning state layout to a scalar oracle.
#include "grouped.hpp"
#include "skinny.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

extern "C" {
int kernel_new(blaze::Backend** b, int n, int device, void* stream);
void kernel_free(blaze::Backend* b);
const char* kernel_error();
int kernel_init(blaze::Backend* b, int id, int d, int o, int r, float scale, uint64_t seed);
int kernel_loss(blaze::Backend* b, const BlazeTokens* batch);
int kernel_sync(blaze::Backend* b);
}

using Floats = std::vector<float>;
static std::mt19937 rng(167);
static Floats sample(int count) {
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    Floats out(count);
    for (float& v : out)
        v = dist(rng);
    return out;
}
static void products(int m, int n, int k) {
    const auto a = sample(m * k), b = sample(k * n), start = sample(m * n);
    for (int mode = 0; mode < 4; mode++) {
        auto c = start;
        if (mode == 0)
            blaze::skinny::project(m, n, k, a.data(), b.data(), c.data());
        if (mode == 3)
            blaze::skinny::expand<false>(m, n, k, a.data(), b.data(), c.data(), 1, false);
        if (mode == 1)
            blaze::skinny::expand<false>(m, n, k, a.data(), b.data(), c.data(), 0.7f, false);
        if (mode == 2)
            blaze::skinny::expand<true>(m, n, k, a.data(), b.data(), c.data(), 0.7f, true);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                double expected = mode == 2 ? start[i * n + j] : 0.;
                for (int h = 0; h < k; h++) {
                    expected += (mode == 0 || mode == 3 ? 1. : 0.7) *
                                a[mode == 2 ? h * m + i : i * k + h] *
                                b[mode == 0 ? j * k + h : h * n + j];
                }
                assert(std::abs(c[i * n + j] - expected) < 1.e-5);
            }
    }
}
static void packing() {
    constexpr int d = 31, o = 17, r = 7, keep[] = {0, 3, 6};
    std::unique_ptr<blaze::Backend> b(blaze::cpu(1));
    b->init(0, d, o, r, 1.f, 17);
    auto original = sample(5 * r * (d + o + 1));
    b->snapshot(0, original.data(), true);
    b->prune(0, 3, keep, false);
    Floats masked(original.size());
    b->snapshot(0, masked.data(), false);
    for (int i = 0; i < r; i++) {
        const int gate = (d + o) * r + i;
        assert(masked[gate] == (i % 3 == 0 ? original[gate] : 0.f));
    }
    b->prune(0, 3, keep, true);
    Floats packed(5 * 3 * (d + o + 1));
    b->snapshot(0, packed.data(), false);
    int base = 0, index = 0;
    for (int p = 0; p < 5; p++)
        for (int width : {d, o, 1}) {
            for (int j : keep)
                for (int h = 0; h < width; h++) {
                    assert(packed[index++] == original[base + j * width + h]);
                }
            base += r * width;
        }
    assert(index == int(packed.size()));
    b->prune(0, 0, nullptr, true);
}
// Exercise the same descriptor lookup, tile layout, correction and Adam equations
// as the CUDA grouped update. This CPU oracle cannot check device synchronization.
static void grouped_updates() {
    using namespace blaze;
    using namespace blaze::grouped;
    constexpr int count = capacity;
    std::unique_ptr<Backend> cpu_backend(cpu(count));
    std::vector<Floats> actual(count);
    std::vector<Update> updates(count);
    Group group{};
    for (int id = 0; id < count; ++id) {
        int r = 1 + id % max_rank, d = r + id * 23 % 167, o = r + id * 37 % 145;
        int n = r * (d + o + 1);
        cpu_backend->init(id, d, o, r, 1, 1);
        auto& data = actual[id];
        data = sample(Planes * n);
        std::fill(data.begin() + Second * n, data.begin() + Sensitivity * n, 0.02f);
        std::fill(data.begin() + Grad * n, data.end(), 0.f);
        cpu_backend->snapshot(id, data.data(), true);
        updates[id] = {0.01f, 10.f, 1000.f, id % 5 == 0 ? 0.f : 0.05f};
        group.push(data.data(), nullptr, updates[id], d, o, r);
    }
    assert(group.count == capacity && group.gram_rank == max_rank);
    cpu_backend->step(updates.data(), nullptr);
    int seen = 0;
    for (int id = 0; id < count; ++id) {
        const auto& item = group.items[id];
        int n = item.size(), r = item.rank;
        Floats gram[2] = {Floats(r * r), Floats(r * r)};
        for (int m = 0; m < 2; ++m) {
            int width = m == 0 ? item.d : item.o;
            auto w = item.state + (m == 0 ? 0 : r * item.d);
            for (int a = 0; a < r; ++a)
                for (int b = 0; b < r; ++b) {
                    double v = a == b ? -1. : 0.;
                    for (int k = 0; k < width; ++k)
                        v += double(w[a * width + k]) * w[b * width + k];
                    gram[m][a * r + b] = float(v);
                }
        }
        std::vector<int> visits(n);
        for (int block = 0; block < tiles(item.d) + tiles(item.o); ++block) {
            assert(group.owner(seen) == id);
            Tile part(item, seen++);
            Floats old(tile * r);
            for (int j = 0; j < tile * r; ++j)
                if (part.first + j % tile < part.width)
                    old[j] = item.state[part.index(j / tile, j % tile)];
            for (int j = 0; j < tile * r; ++j) {
                int row = j / tile, col = j % tile;
                if (part.first + col >= part.width)
                    continue;
                float extra = regularization(gram[part.matrix].data(), old.data(), r, row, col,
                                             item.update.orthogonal);
                int i = part.index(row, col);
                assert(adam(item.state, n, i, item.update, extra));
                visits[i]++;
            }
        }
        for (int i = n - r; i < n; ++i) {
            assert(adam(item.state, n, i, item.update, 0));
            visits[i]++;
        }
        for (int v : visits)
            assert(v == 1);
        Floats expected(Grad * n);
        cpu_backend->snapshot(id, expected.data(), false);
        for (int i = 0; i < Grad * n; ++i)
            assert(std::abs(actual[id][i] - expected[i]) < 1e-5f);
    }
    assert(seen == group.blocks);
    group.reset();
    assert(!group.count && !group.blocks && !group.gram_rank);
}

// The initial factors must be genuinely orthonormal even when a random draw is
// nearly dependent. Seed 7619 has two almost parallel 2-D rows, where one
// float Gram-Schmidt pass left ||A A^T - I|| around 0.037.
static void orthogonality() {
    for (auto [width, r, seed] : {std::tuple{2, 2, 7619u}, std::tuple{3, 3, 7u},
                                  std::tuple{16, 16, 42u}}) {
        Floats m(r * width);
        std::mt19937_64 rng(seed);
        blaze::orthonormal(m.data(), r, width, rng);
        double error = 0;
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < r; ++j) {
                double dot = i == j ? 1. : 0.;
                for (int k = 0; k < width; ++k)
                    dot -= double(m[i * width + k]) * m[j * width + k];
                error = std::max(error, std::abs(dot));
            }
        assert(error < 1e-5);
    }
    auto invalid = [](auto&& fn) {
        try {
            fn();
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    Floats tiny(2 * 3);
    std::mt19937_64 rng(1);
    assert(invalid([&] { blaze::orthonormal(tiny.data(), 3, 2, rng); }));
}

static void validation() {
    auto invalid = [](auto&& fn) {
        try {
            fn();
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    std::unique_ptr<blaze::Backend> b(blaze::cpu(1));
    float x[4] = {1, 0, 1, 0}, dy[2] = {1, 0}, prof[2];
    assert(invalid([&] { b->init(0, 2, 2, 3, 1.f, 0); }));
    assert(invalid([&] { b->init(0, 2, 2, 1, NAN, 0); }));
    assert(invalid([&] { b->init(0, 2, 2, 1, -1.f, 0); }));
    b->init(0, 2, 2, 2, 1.f, 0);
    assert(invalid([&] { b->observe(0, 0, 0, x, dy); }));
    assert(invalid([&] { b->observe(0, 2, 1, x, dy); }));
    assert(invalid([&] { b->observe(0, 0, 1, nullptr, dy); }));
    assert(invalid([&] { b->forward(0, 0, x, dy, false, nullptr); }));
    assert(invalid([&] { b->forward(0, 1, nullptr, dy, false, nullptr); }));
    assert(invalid([&] { b->backward(0, 1, x, nullptr, nullptr, nullptr); }));
    int out_of_range[] = {1, 2};
    int duplicate[] = {0, 0};
    int unsorted[] = {1, 0};
    assert(invalid([&] { b->prune(0, 2, out_of_range, true); }));
    assert(invalid([&] { b->prune(0, 2, duplicate, true); }));
    assert(invalid([&] { b->prune(0, 2, unsorted, true); }));
    assert(invalid([&] { b->prune(0, 3, nullptr, true); }));
    assert(invalid([&] { b->snapshot(0, nullptr, false); }));
    assert(invalid([&] { b->gradients(nullptr, nullptr, false); }));
    assert(invalid([&] { b->step(nullptr, nullptr); }));
    b->profile(prof);
    // Masked regrowth keeps the physical rank, then compaction removes it.
    b->prune(0, 0, nullptr, false);
    b->prune(0, 0, nullptr, true);
    assert(invalid([&] { b->forward(0, 1, x, dy, true, nullptr); }));
    assert(invalid([&] { b->backward(0, 1, x, dy, nullptr, nullptr); }));
    // The C ABI kernel wrappers turn invalid handles into an error string.
    blaze::Backend* raw = nullptr;
    assert(kernel_new(nullptr, 1, 0, nullptr) == -1);
    assert(kernel_error()[0] != '\0');
    assert(kernel_new(&raw, 1, 0, nullptr) == 0 && raw);
    assert(kernel_init(nullptr, 0, 2, 2, 1, 1.f, 0) == -1);
    assert(kernel_init(raw, 0, 2, 2, 3, 1.f, 0) == -1);
    assert(kernel_sync(nullptr) == -1);
    assert(kernel_loss(nullptr, nullptr) == -1);
    assert(kernel_loss(raw, nullptr) == -1);
    kernel_free(raw);
    kernel_free(nullptr);
}

int main() {
    for (int m : {1, 2, 3, 4, 5, 8, 15, 16, 17, 33})
        for (int n : {1, 3, 4, 8, 15, 16, 17, 31, 64, 91})
            for (int k : {0, 1, 2, 4, 7, 8, 16, 31, 32, 33, 64, 109})
                products(m, n, k);
    packing();
    orthogonality();
    validation();
    grouped_updates();
    std::cout << "CPU GEMM comparisons including zero inner dimension, orthonormal init, "
                 "validation, state compaction and 48 grouped updates passed\n";
}

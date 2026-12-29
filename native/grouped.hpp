#pragma once
#include "model.hpp"

// The GPU receives a whole batch of descriptors by value. Kernel arguments
// avoid both an extra upload and any host-side lifetime/synchronization issue.
#ifdef __CUDACC__
#define BLAZE_HD __host__ __device__
#else
#define BLAZE_HD
#endif

namespace blaze::grouped {
constexpr int max_rank = 32, tile = 64, capacity = 48, gram_stride = max_rank * max_rank;
BLAZE_HD inline int tiles(int width) {
    return (width + tile - 1) / tile;
}

struct Item {
    float* state;
    void* cache;
    Update update;
    int d, o, rank, begin;
    BLAZE_HD int size() const { return (d + o + 1) * rank; }
};

struct Group {
    Item items[capacity];
    int count, blocks, gram_rank;

    void push(float* state, void* cache, Update u, int d, int o, int r) {
        items[count++] = Item{state, cache, u, d, o, r, blocks};
        blocks += tiles(d) + tiles(o);
        if (u.orthogonal)
            gram_rank = std::max(gram_rank, r);
    }
    void reset() { count = blocks = gram_rank = 0; }
    BLAZE_HD int owner(int block) const {
        // All threads in a CTA follow the same path through the table.
        int lo = 0, hi = count;
        while (lo + 1 < hi) {
            int mid = (lo + hi) / 2;
            if (items[mid].begin <= block)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }
};
static_assert(sizeof(Group) < 4000, "descriptor group must fit kernel arguments");

struct Tile {
    int first, width, offset, matrix;
    BLAZE_HD Tile(const Item& item, int block) {
        int local = block - item.begin;
        const int down = tiles(item.d);
        matrix = local >= down;
        first = (matrix ? local - down : local) * tile;
        width = matrix ? item.o : item.d;
        offset = matrix ? item.d * item.rank : 0;
    }
    BLAZE_HD int index(int row, int col) const { return offset + row * width + first + col; }
};

// A CTA owns all rank entries for its columns. Read their old values first,
// then apply the Gram correction without racing another CTA's Adam writes.
BLAZE_HD inline float regularization(const float* gram, const float* old, int rank, int row, int col,
                                     float gamma) {
    float dot = 0;
    for (int k = 0; k < rank; ++k)
        dot += gram[row * rank + k] * old[k * tile + col];
    return (4 * gamma) * dot;
}

BLAZE_HD inline bool adam(float* w, int n, int i, Update u, float extra) {
    float grad = w[Grad * n + i] + extra, weight = w[i];
    float instant = fabsf(weight * grad);
    float s = .85f * w[Sensitivity * n + i] + .15f * instant;
    float unc = .85f * w[Uncertainty * n + i] + .15f * fabsf(instant - s);
    float m = .9f * w[First * n + i] + .1f * grad;
    float v = .999f * w[Second * n + i] + .001f * grad * grad;
    w[i] = weight - u.lr * (m * u.correction1) / (sqrtf(v * u.correction2) + 1e-8f);
    w[First * n + i] = m;
    w[Second * n + i] = v;
    w[Sensitivity * n + i] = s;
    w[Uncertainty * n + i] = unc;
    w[Grad * n + i] = 0;
#ifdef __CUDA_ARCH__
    return isfinite(w[i]) && isfinite(s) && isfinite(v);
#else
    return std::isfinite(w[i]) && std::isfinite(s) && std::isfinite(v);
#endif
}
} // namespace blaze::grouped
#undef BLAZE_HD

#pragma once
#include "../include/lm_blaze.h"
#include <cstdint>
#include <memory>

namespace blaze {
// One update per site. Zero lr skips a site that received no backward calls.
struct Update {
    float lr, correction1, correction2, orthogonal;
};

struct Backend {
    virtual ~Backend() = default;
    virtual void token_loss(const BlazeTokens& tokens) = 0;
    virtual void observe(int id, int group, int rows, const void* x, const void* dy) = 0;
    virtual void profile(float* host) = 0;
    virtual void init(int id, int d, int o, int rank, float scale, uint64_t seed) = 0;
    virtual void forward(int id, int rows, const void* x, void* delta, bool add, void* tape) = 0;
    virtual void backward(int id, int rows, const void* x, const void* dy, void* dx,
                          const void* tape) = 0;
    virtual void gradients(float* packet, const uint8_t* used, bool restore) = 0;
    virtual void step(const Update* updates, float* scores) = 0;
    virtual void prune(int id, int count, const int* keep, bool compact) = 0;
    virtual void snapshot(int id, float* host, bool restore) = 0;
    virtual void synchronize() = 0;
};
Backend* cpu(int sites);
#ifdef BLAZE_CUDA
Backend* gpu(int sites, bool bf16, void* stream);
#endif
} // namespace blaze

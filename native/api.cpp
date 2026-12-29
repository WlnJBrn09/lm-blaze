#include "backend.hpp"
#include <cstdio>
#include <exception>
#include <stdexcept>

using blaze::Backend;
namespace {
thread_local char error[1024];
template <class F> int checked(F f) noexcept {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "unknown native exception");
    }
    return -1;
}
} // namespace

extern "C" {
const char* kernel_error() {
    return error;
}
int kernel_new(Backend** b, int n, int device, void* stream) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend output");
        if (!device) {
            *b = blaze::cpu(n);
            return;
        }
#ifdef BLAZE_CUDA
        *b = blaze::gpu(n, device == 2, stream);
#else
        (void)stream;
        throw std::runtime_error("CUDA unavailable in this build. Rebuild with --features cuda");
#endif
    });
}
void kernel_free(Backend* b) {
    delete b;
}
int kernel_init(Backend* b, int id, int d, int o, int r, float scale, uint64_t seed) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->init(id, d, o, r, scale, seed);
    });
}
int kernel_loss(Backend* b, const BlazeTokens* batch) {
    return checked([&] {
        if (!b || !batch)
            throw std::invalid_argument("null backend or token batch");
        b->token_loss(*batch);
    });
}
int kernel_observe(Backend* b, int id, int group, int n, const void* x, const void* dy) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->observe(id, group, n, x, dy);
    });
}
int kernel_profile(Backend* b, float* host) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->profile(host);
    });
}
int kernel_forward(Backend* b, int id, int n, const void* x, void* delta, bool add, void* tape) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->forward(id, n, x, delta, add, tape);
    });
}
int kernel_backward(Backend* b, int id, int n, const void* x, const void* dy, void* dx,
                    const void* tape) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->backward(id, n, x, dy, dx, tape);
    });
}
int kernel_gradients(Backend* b, float* packet, const uint8_t* used, bool restore) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->gradients(packet, used, restore);
    });
}
int kernel_step(Backend* b, const blaze::Update* u, float* scores) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->step(u, scores);
    });
}
int kernel_prune(Backend* b, int id, int n, const int* keep, bool compact) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->prune(id, n, keep, compact);
    });
}
int kernel_snapshot(Backend* b, int id, float* host, bool restore) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->snapshot(id, host, restore);
    });
}
int kernel_sync(Backend* b) {
    return checked([&] {
        if (!b)
            throw std::invalid_argument("null backend");
        b->synchronize();
    });
}
}

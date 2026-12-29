// An architecture-neutral C++ host. Two frozen projections contribute to the same
// next-token logits. Replace the toy features with your graph's activation rows.
#include "lm_blaze.h"
#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>

using Features = std::array<float, 4>;
using Logits = std::array<float, 3>;

int check(int rc) {
    if (rc < 0)
        throw std::runtime_error(blaze_error());
    return rc;
}

// One supervised next token. Write dL/dlogits and return the loss.
float sft(Blaze* engine, const Logits& y, int64_t label, Logits& dy) {
    float loss;
    BlazeTokens batch{1, y.size(), y.data(), &label, nullptr, nullptr, 0, 1, &loss, dy.data()};
    check(blaze_token_loss(engine, &batch));
    return loss;
}

int main() try {
    const char* config = R"({
        "task":"SFT for C++ programming",
        "sites":[{"name":"left","input":4,"output":3},
                 {"name":"right","input":4,"output":3}],
        "max_sites":1, "initial_rank":3, "budget":2, "alpha":3,
        "steps":40, "warmup":8, "final_steps":8, "interval":4, "lr":0.05
    })";
    std::unique_ptr<Blaze, decltype(&blaze_free)> engine(blaze_new(config, nullptr), blaze_free);
    if (!engine)
        throw std::runtime_error(blaze_error());
    auto* b = engine.get();
    const Features signal{1, 0, 0, 1}, weak{0, 0.1f, 0, 0};
    const Logits frozen{0, 0.3f, -0.1f};
    Logits dy{};
    sft(b, frozen, 2, dy);
    for (const char* domain : {"cpp", "reference"}) {
        bool reference = !check(blaze_is_target(b, domain));
        check(blaze_observe(b, 0, reference, 1, (reference ? weak : signal).data(), dy.data()));
        check(blaze_observe(b, 1, reference, 1, (reference ? signal : weak).data(), dy.data()));
    }
    check(blaze_select(b));
    if (check(blaze_rank(b, 0)) != 3 || check(blaze_rank(b, 1)) != 0)
        throw std::runtime_error("unexpected selection");
    float loss = 0;
    for (int step = 1; step <= 40; ++step) {
        Logits y = frozen;
        std::array<float, 3> tape;
        check(blaze_forward_add(b, 0, 1, signal.data(), y.data(), tape.data()));
        loss = sft(b, y, 2, dy);
        check(blaze_backward(b, 0, 1, signal.data(), dy.data(), nullptr, tape.data()));
        check(blaze_step(b));
        if (step == 1 || step % 10 == 0)
            std::printf("step=%d loss=%.8f rank=%d\n", step, loss, check(blaze_rank(b, 0)));
    }
    check(blaze_sync(b));
    if (!(loss < 0.1f) || check(blaze_rank(b, 0)) != 2)
        throw std::runtime_error("training failed");
    return 0;
} catch (const std::exception& err) {
    std::fprintf(stderr, "%s\n", err.what());
    return 1;
}

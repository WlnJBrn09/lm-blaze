// Standalone on-device check for deployments without a Python environment.
#include "lm_blaze.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

void check_cuda(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
void check(int64_t rc) {
    if (rc < 0)
        throw std::runtime_error(blaze_error());
}

struct Stream {
    cudaStream_t value;
    Stream() { check_cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

template <class T> struct Buffer {
    T* data;
    size_t size;
    explicit Buffer(size_t n) : size(n) { check_cuda(cudaMalloc(&data, size * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
    void load(const std::vector<T>& input, cudaStream_t stream) {
        if (input.size() != size)
            throw std::runtime_error("upload shape mismatch");
        check_cuda(
            cudaMemcpyAsync(data, input.data(), size * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    std::vector<T> read(cudaStream_t stream) {
        std::vector<T> result(size);
        check_cuda(
            cudaMemcpyAsync(result.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
        return result;
    }
};

template <class T>
void compare(const char* label, const std::vector<float>& want, const std::vector<T>& got, float tol) {
    if (want.size() != got.size())
        throw std::runtime_error("comparison shape mismatch");
    double err = 0, norm = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        double diff = double(want[i]) - float(got[i]);
        err += diff * diff;
        norm += double(want[i]) * want[i];
    }
    double rel = std::sqrt(err / std::max(1.e-12, norm));
    if (!std::isfinite(rel) || rel > tol)
        throw std::runtime_error(std::string(label) + " relative L2 error " + std::to_string(rel));
}

template <class T> std::vector<float> to_float(const std::vector<T>& v) {
    return std::vector<float>(v.begin(), v.end());
}

using Engine = std::unique_ptr<Blaze, decltype(&blaze_free)>;
Engine open_engine(const std::string& config, cudaStream_t stream) {
    Engine result(blaze_new(config.c_str(), stream), blaze_free);
    if (!result)
        throw std::runtime_error(blaze_error());
    return result;
}
Engine make(const std::string& backend, cudaStream_t stream) {
    std::string config = R"({"task":"C++","initial_rank":9,"budget":9,"lr":0.003,
        "sites":[{"name":"a","input":35,"output":53}],"device":")" +
                         backend + "\"}";
    return open_engine(config, stream);
}

template <class T> void verify(const char* device, float tol) {
    constexpr size_t n = 71, d = 35, o = 53, r = 9;
    Stream stream;
    const auto s = stream.value;
    auto cpu = make("cpu", nullptr), gpu = make(device, s);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> value_dist(-1.f, 1.f);
    std::vector<T> x(n * d), g(n * o);
    std::vector<int64_t> ids(n);
    for (auto& v : x)
        v = T(value_dist(gen));
    for (auto& v : g)
        v = T(value_dist(gen) / n);
    for (size_t i = 0; i < n; ++i)
        ids[i] = int64_t(i % o);
    std::vector<float> input(x.begin(), x.end()), dy(g.begin(), g.end()), dx(n * d), y(n * o);
    Buffer<T> gx(n * d), gg(n * o), gy(n * o), gdx(n * d), tape(n * r);
    Buffer<float> value(1), packet((d + o + 1) * r);
    Buffer<int64_t> labels(n);
    gx.load(x, s);
    gg.load(g, s);
    labels.load(ids, s);
    float reference = 0;
    BlazeTokens host{n, o, dy.data(), ids.data(), nullptr, nullptr, 0, 1.f / n, &reference, y.data()};
    BlazeTokens dev{n, o, gg.data, labels.data, nullptr, nullptr, 0, 1.f / n, value.data, gy.data};
    check(blaze_token_loss(cpu.get(), &host));
    check(blaze_token_loss(gpu.get(), &dev));
    check(blaze_sync(gpu.get()));
    compare("loss", std::vector<float>{reference}, value.read(s), 1.e-5f);
    compare("loss derivative", y, gy.read(s), tol);

    check(blaze_observe(cpu.get(), 0, 0, n, input.data(), dy.data()));
    check(blaze_observe(gpu.get(), 0, 0, n, gx.data, gg.data));
    check(blaze_select(cpu.get()));
    check(blaze_select(gpu.get()));
    for (int step = 0; step < 5; ++step) {
        check(blaze_forward(cpu.get(), 0, n, input.data(), y.data(), nullptr));
        // Exercise cached tapes and recomputation on alternating steps.
        void* tape_arg = step % 2 == 0 ? static_cast<void*>(tape.data) : nullptr;
        check(blaze_forward(gpu.get(), 0, n, gx.data, gy.data, tape_arg));
        check(blaze_backward(cpu.get(), 0, n, input.data(), dy.data(), dx.data(), nullptr));
        check(blaze_backward(gpu.get(), 0, n, gx.data, gg.data, gdx.data, tape_arg));
        check(blaze_sync(gpu.get()));
        compare("forward", y, gy.read(s), tol);
        compare("input gradient", dx, gdx.read(s), tol);
        uint8_t used = 0;
        if (blaze_gradient_len(gpu.get()) != int64_t(packet.size))
            throw std::runtime_error("wrong gradient count");
        check(blaze_pack_gradients(gpu.get(), packet.data, packet.size, &used, 1));
        check(blaze_replace_gradients(gpu.get(), packet.data, packet.size, &used, 1));
        check(blaze_step(cpu.get()));
        check(blaze_step(gpu.get()));
    }
    check(blaze_sync(gpu.get()));

    // Check forward_add's beta=1 accumulation into an existing output.
    std::vector<T> pre_t(n * o);
    for (auto& v : pre_t)
        v = T(value_dist(gen));
    std::vector<float> pre = to_float(pre_t);
    std::vector<float> added_cpu = pre;
    Buffer<T> added_gpu(n * o);
    added_gpu.load(pre_t, s);
    check(blaze_forward_add(cpu.get(), 0, n, input.data(), added_cpu.data(), nullptr));
    check(blaze_forward_add(gpu.get(), 0, n, gx.data, added_gpu.data, nullptr));
    check(blaze_sync(gpu.get()));
    compare("forward_add", added_cpu, added_gpu.read(s), tol);
    std::printf("%s passed loss, forward, backward, forward_add, gradient transfer and optimizer checks\n",
                device);
}

void expect_sync_error(Blaze* engine, const char* needle) {
    if (blaze_sync(engine) != -1)
        throw std::runtime_error("expected an asynchronous CUDA data error");
    std::string message = blaze_error();
    if (message.find(needle) == std::string::npos)
        throw std::runtime_error("unexpected CUDA error: " + message);
}

template <class T> void verify_policy(const char* device, float tol) {
    constexpr size_t n = 31, vocab = 67;
    Stream stream;
    const auto s = stream.value;
    std::string base = R"({"task":"C++","objective":"rl","initial_rank":9,"budget":9,
        "lr":0.003,"sites":[{"name":"a","input":35,"output":53}],"device":")";
    auto cpu = open_engine(base + "cpu\"}", nullptr);
    auto gpu = open_engine(base + device + "\"}", s);
    std::mt19937 gen(77);
    std::uniform_real_distribution<float> value_dist(-1.f, 1.f);
    std::vector<T> logits_t(n * vocab);
    for (auto& v : logits_t)
        v = T(2.f * value_dist(gen));
    std::vector<float> logits = to_float(logits_t);
    std::vector<int64_t> labels(n);
    for (size_t i = 0; i < n; ++i)
        labels[i] = int64_t((i * 11 + 3) % vocab);
    const float offsets[] = {0.4f, -0.5f, 1.0f, -1.5f, 0.f};
    const float advantages[] = {1.f, -1.f, 0.f, 1.5f, -0.5f};
    std::vector<float> old_logp(n), adv(n);
    for (size_t i = 0; i < n; ++i) {
        old_logp[i] = -std::log(float(vocab)) + offsets[i % 5];
        adv[i] = advantages[i % 5];
    }
    float loss_cpu = 0;
    std::vector<float> grad_cpu(n * vocab);
    BlazeTokens host{n, vocab, logits.data(), labels.data(), old_logp.data(), adv.data(), 0.2f,
                     1.f / n, &loss_cpu, grad_cpu.data()};
    check(blaze_token_loss(cpu.get(), &host));

    Buffer<T> logits_dev(n * vocab), grad_dev(n * vocab);
    Buffer<int64_t> labels_dev(n);
    Buffer<float> old_dev(n), adv_dev(n), loss_dev(1);
    logits_dev.load(logits_t, s);
    labels_dev.load(labels, s);
    old_dev.load(old_logp, s);
    adv_dev.load(adv, s);
    BlazeTokens dev{n, vocab, logits_dev.data, labels_dev.data, old_dev.data, adv_dev.data, 0.2f,
                    1.f / n, loss_dev.data, grad_dev.data};

    // Invalid labels, nonfinite logits and policy overflow must surface via
    // blaze_sync without permanently poisoning the handle.
    std::vector<int64_t> bad_labels = labels;
    bad_labels[0] = -1;
    labels_dev.load(bad_labels, s);
    check(blaze_token_loss(gpu.get(), &dev));
    expect_sync_error(gpu.get(), "invalid label");
    labels_dev.load(labels, s);

    std::vector<T> bad_logits = logits_t;
    bad_logits[5] = T(std::numeric_limits<float>::quiet_NaN());
    logits_dev.load(bad_logits, s);
    check(blaze_token_loss(gpu.get(), &dev));
    expect_sync_error(gpu.get(), "invalid label");
    logits_dev.load(logits_t, s);

    std::vector<float> bad_old(n, -1000.f);
    old_dev.load(bad_old, s);
    check(blaze_token_loss(gpu.get(), &dev));
    expect_sync_error(gpu.get(), "invalid label");
    old_dev.load(old_logp, s);

    check(blaze_token_loss(gpu.get(), &dev));
    check(blaze_sync(gpu.get()));
    compare("policy loss", std::vector<float>{loss_cpu}, loss_dev.read(s), 1.e-5f);
    compare("policy derivative", grad_cpu, grad_dev.read(s), tol);
    std::printf("%s passed clipped policy loss, validation and recovery checks\n", device);
}

template <class T> void verify_ranks(const char* device, float tol) {
    struct Shape {
        int d, o, r;
    };
    const Shape shapes[] = {{1, 7, 1}, {7, 1, 1}, {32, 35, 32}, {33, 34, 33}};
    constexpr size_t sites = sizeof(shapes) / sizeof(shapes[0]), n = 5;
    Stream stream;
    const auto s = stream.value;
    std::string base = R"({"task":"C++","initial_rank":33,"max_sites":4,"budget":67,"lr":0.01,
        "sites":[{"name":"r1a","input":1,"output":7},{"name":"r1b","input":7,"output":1},
        {"name":"r32","input":32,"output":35},{"name":"r33","input":33,"output":34}],"device":")";
    auto cpu = open_engine(base + "cpu\"}", nullptr);
    auto gpu = open_engine(base + device + "\"}", s);
    std::mt19937 gen(1234);
    std::uniform_real_distribution<float> value_dist(-1.f, 1.f);
    std::vector<std::vector<float>> input_f(sites), dy_f(sites), y_cpu(sites), dx_cpu(sites);
    std::vector<std::vector<T>> x_host(sites), g_host(sites);
    std::vector<std::unique_ptr<Buffer<T>>> gx, gdy, gy, gdx;
    for (size_t i = 0; i < sites; ++i) {
        const int d = shapes[i].d, o = shapes[i].o;
        auto& x_t = x_host[i];
        auto& g_t = g_host[i];
        x_t.resize(n * d);
        g_t.resize(n * o);
        for (auto& v : x_t)
            v = T(value_dist(gen));
        for (auto& v : g_t)
            v = T(value_dist(gen) / float(n));
        input_f[i] = to_float(x_t);
        dy_f[i] = to_float(g_t);
        y_cpu[i].assign(n * o, 0.f);
        dx_cpu[i].assign(n * d, 0.f);
        gx.push_back(std::make_unique<Buffer<T>>(n * d));
        gdy.push_back(std::make_unique<Buffer<T>>(n * o));
        gy.push_back(std::make_unique<Buffer<T>>(n * o));
        gdx.push_back(std::make_unique<Buffer<T>>(n * d));
        gx.back()->load(x_t, s);
        gdy.back()->load(g_t, s);
    }
    for (size_t i = 0; i < sites; ++i) {
        check(blaze_observe(cpu.get(), i, 0, n, input_f[i].data(), dy_f[i].data()));
        check(blaze_observe(gpu.get(), i, 0, n, gx[i]->data, gdy[i]->data));
    }
    check(blaze_select(cpu.get()));
    check(blaze_select(gpu.get()));
    for (size_t i = 0; i < sites; ++i) {
        if (blaze_rank(gpu.get(), i) != shapes[i].r)
            throw std::runtime_error("wrong initial rank on GPU");
        if (blaze_rank(cpu.get(), i) != shapes[i].r)
            throw std::runtime_error("wrong initial rank on CPU");
    }
    for (int step = 0; step < 3; ++step) {
        for (size_t i = 0; i < sites; ++i) {
            check(blaze_forward(cpu.get(), i, n, input_f[i].data(), y_cpu[i].data(), nullptr));
            check(blaze_forward(gpu.get(), i, n, gx[i]->data, gy[i]->data, nullptr));
            check(blaze_backward(cpu.get(), i, n, input_f[i].data(), dy_f[i].data(), dx_cpu[i].data(),
                                 nullptr));
            check(blaze_backward(gpu.get(), i, n, gx[i]->data, gdy[i]->data, gdx[i]->data, nullptr));
        }
        check(blaze_sync(gpu.get()));
        for (size_t i = 0; i < sites; ++i) {
            compare("ranked forward", y_cpu[i], gy[i]->read(s), tol);
            compare("ranked input gradient", dx_cpu[i], gdx[i]->read(s), tol);
        }
        check(blaze_step(cpu.get()));
        check(blaze_step(gpu.get()));
        check(blaze_sync(gpu.get()));
    }
    std::printf("%s passed rank 1, 32, 33 boundary checks\n", device);
}

template <class T> void verify_prune(const char* device, float tol) {
    Stream stream;
    const auto s = stream.value;
    for (bool regrow : {false, true}) {
        std::string config =
            std::string(R"({"task":"C++","device":")") + device +
            R"(","initial_rank":9,"max_sites":2,"budget":5,"lr":0.004,"steps":5,"warmup":1,
            "interval":1,"final_steps":1,"orthogonal":0.01,"regrow":)" +
            (regrow ? "true" : "false") +
            R"(,"sites":[
            {"name":"m0","input":13,"output":17,"slice":{"module":"m","start":0,"total":34}},
            {"name":"m1","input":13,"output":17,"slice":{"module":"m","start":17,"total":34}}]})";
        auto gpu = open_engine(config, s);
        constexpr size_t n = 7, sites = 2, d = 13, o = 17;
        std::mt19937 gen(404 + int(regrow));
        std::uniform_real_distribution<float> value_dist(-1.f, 1.f);
        std::vector<std::vector<T>> x_host(sites), g_host(sites);
        std::vector<std::unique_ptr<Buffer<T>>> gx, gdy, gy, gdx;
        for (size_t i = 0; i < sites; ++i) {
            auto& x_t = x_host[i];
            auto& g_t = g_host[i];
            x_t.resize(n * d);
            g_t.resize(n * o);
            for (auto& v : x_t)
                v = T(value_dist(gen));
            for (auto& v : g_t)
                v = T(value_dist(gen) / float(n));
            gx.push_back(std::make_unique<Buffer<T>>(n * d));
            gdy.push_back(std::make_unique<Buffer<T>>(n * o));
            gy.push_back(std::make_unique<Buffer<T>>(n * o));
            gdx.push_back(std::make_unique<Buffer<T>>(n * d));
            gx.back()->load(x_t, s);
            gdy.back()->load(g_t, s);
            check(blaze_observe(gpu.get(), i, 0, n, gx[i]->data, gdy[i]->data));
        }
        check(blaze_select(gpu.get()));
        for (size_t i = 0; i < sites; ++i)
            if (blaze_rank(gpu.get(), i) != 9)
                throw std::runtime_error("wrong pre-prune rank");
        for (int step = 0; step < 5; ++step) {
            for (size_t i = 0; i < sites; ++i) {
                if (blaze_rank(gpu.get(), i) <= 0)
                    continue;
                check(blaze_forward(gpu.get(), i, n, gx[i]->data, gy[i]->data, nullptr));
                check(blaze_backward(gpu.get(), i, n, gx[i]->data, gdy[i]->data, gdx[i]->data,
                                     nullptr));
            }
            check(blaze_sync(gpu.get()));
            for (size_t i = 0; i < sites; ++i) {
                if (blaze_rank(gpu.get(), i) <= 0)
                    continue;
                for (float v : to_float(gy[i]->read(s)))
                    if (!std::isfinite(v))
                        throw std::runtime_error("nonfinite forward after pruning");
                (void)gdx[i]->read(s);
            }
            int64_t length = blaze_gradient_len(gpu.get());
            if (length < 0)
                throw std::runtime_error(blaze_error());
            Buffer<float> packet(static_cast<size_t>(length));
            std::vector<uint8_t> used(sites, 0);
            check(blaze_pack_gradients(gpu.get(), packet.data, static_cast<size_t>(length),
                                       used.data(), sites));
            check(blaze_replace_gradients(gpu.get(), packet.data, static_cast<size_t>(length),
                                          used.data(), sites));
            check(blaze_step(gpu.get()));
            check(blaze_sync(gpu.get()));
        }
        int r0 = blaze_rank(gpu.get(), 0), r1 = blaze_rank(gpu.get(), 1);
        if (r0 < 0 || r1 < 0 || r0 + r1 != 5)
            throw std::runtime_error("wrong final rank after pruning");
        std::vector<std::vector<T>> before(sites);
        for (size_t i = 0; i < sites; ++i) {
            if (blaze_rank(gpu.get(), i) <= 0)
                continue;
            check(blaze_forward(gpu.get(), i, n, gx[i]->data, gy[i]->data, nullptr));
        }
        check(blaze_sync(gpu.get()));
        for (size_t i = 0; i < sites; ++i) {
            if (blaze_rank(gpu.get(), i) > 0)
                before[i] = gy[i]->read(s);
        }

        char path_template[] = "/tmp/blaze-cuda-host-XXXXXX";
        int fd = mkstemp(path_template);
        if (fd < 0)
            throw std::runtime_error("mkstemp failed");
        close(fd);
        std::string path(path_template);
        std::remove(path.c_str());
        check(blaze_save(gpu.get(), path.c_str()));
        Engine loaded(blaze_load(path.c_str(), std::is_same_v<T, float> ? 1 : 2, s), blaze_free);
        if (!loaded)
            throw std::runtime_error(blaze_error());
        for (size_t i = 0; i < sites; ++i) {
            if (blaze_rank(loaded.get(), i) <= 0)
                continue;
            check(blaze_forward(loaded.get(), i, n, gx[i]->data, gy[i]->data, nullptr));
        }
        check(blaze_sync(loaded.get()));
        for (size_t i = 0; i < sites; ++i) {
            if (blaze_rank(loaded.get(), i) > 0)
                compare("pruned checkpoint reload", to_float(before[i]), gy[i]->read(s), tol);
        }
        std::remove(path.c_str());
    }
    std::printf("%s passed mask, compaction and checkpoint checks\n", device);
}

int main() try {
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, 0));
    std::printf("%s SM %d.%d\n", properties.name, properties.major, properties.minor);
    verify<float>("cuda-f32", 5.e-4f);
    verify<__nv_bfloat16>("cuda-bf16", 0.05f);
    verify_policy<float>("cuda-f32", 5.e-4f);
    verify_policy<__nv_bfloat16>("cuda-bf16", 0.05f);
    verify_ranks<float>("cuda-f32", 5.e-4f);
    verify_ranks<__nv_bfloat16>("cuda-bf16", 0.05f);
    verify_prune<float>("cuda-f32", 5.e-4f);
    verify_prune<__nv_bfloat16>("cuda-bf16", 0.05f);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

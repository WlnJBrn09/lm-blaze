// Included after the shared warp and block reductions in cuda.cu.
// Each CTA computes one row without materializing log-softmax probabilities.
// The only dense output is the logit gradient, in the model's activation dtype.
__device__ float warp_max(float x) {
    for (int i = 16; i; i /= 2)
        x = fmaxf(x, __shfl_down_sync(0xffffffff, x, i));
    return x;
}

template <class T> __global__ void loss_kernel(BlazeTokens batch, int* invalid) {
    __shared__ float partial[block / 32], maximum, inverse, factor;
    const int row = blockIdx.x;
    const size_t offset = size_t(row) * batch.vocab;
    const auto* logits = static_cast<const T*>(batch.logits) + offset;
    auto* grad = static_cast<T*>(batch.grad) + offset;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float local = -CUDART_INF_F;
    for (size_t i = threadIdx.x; i < batch.vocab; i += block)
        local = fmaxf(local, float(logits[i]));
    local = warp_max(local);
    if (lane == 0)
        partial[warp] = local;
    __syncthreads();
    if (warp == 0) {
        float v = warp_max(lane < block / 32 ? partial[lane] : -CUDART_INF_F);
        if (lane == 0)
            maximum = v;
    }
    __syncthreads();
    float sum = 0;
    for (size_t i = threadIdx.x; i < batch.vocab; i += block) {
        float v = float(logits[i]);
        sum += isfinite(v) ? expf(v - maximum) : CUDART_NAN_F;
    }
    sum = block_sum(sum, partial);
    const auto label = batch.labels[row];
    if (threadIdx.x == 0) {
        bool ok = label >= 0 && size_t(label) < batch.vocab && isfinite(sum) && sum > 0;
        float logp = ok ? float(logits[label]) - maximum - logf(sum) : 0;
        float loss = -logp, multiplier = 1;
        if (batch.old_logp) {
            float old = batch.old_logp[row], adv = batch.advantages[row];
            float ratio = expf(logp - old);
            float upper = 1 + batch.clip, lower = 1 - batch.clip;
            bool valid = isfinite(old) && old <= 0 && isfinite(adv);
            loss = 0;
            multiplier = 0;
            if (valid && adv > 0) {
                if (ratio > upper) {
                    loss = -upper * adv;
                } else {
                    float raw = ratio * adv;
                    valid = isfinite(raw);
                    loss = -raw;
                    multiplier = raw;
                }
            } else if (valid && adv < 0) {
                if (ratio < lower) {
                    loss = -lower * adv;
                } else {
                    float raw = ratio * adv;
                    valid = isfinite(raw);
                    loss = -raw;
                    multiplier = raw;
                }
            }
            ok = ok && valid;
        }
        ok = ok && isfinite(loss * batch.weight) && isfinite(multiplier * batch.weight);
        if (!ok)
            atomicOr(invalid, 2);
        inverse = ok ? 1.f / sum : 0.f;
        factor = ok ? batch.weight * multiplier : 0.f;
        atomicAdd(batch.loss, ok ? loss * batch.weight : CUDART_NAN_F);
    }
    __syncthreads();
    for (size_t i = threadIdx.x; i < batch.vocab; i += block) {
        float prob = expf(float(logits[i]) - maximum) * inverse;
        grad[i] = T(factor == 0 ? 0.f : (prob - float(size_t(label) == i)) * factor);
    }
}

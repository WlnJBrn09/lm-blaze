#ifndef LM_BLAZE_H
#define LM_BLAZE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct Blaze Blaze;
enum BlazeDevice { BLAZE_CPU = 0, BLAZE_CUDA_F32 = 1, BLAZE_CUDA_BF16 = 2 };

// Thread-confined, non-reentrant. Strings are NUL-terminated UTF-8.
// Constructors return NULL on failure. The caller owns each returned handle.
// Use the current CUDA device and the same live stream throughout (NULL = default).
Blaze* blaze_new(const char* config_json, void* stream);
Blaze* blaze_load(const char* path, int32_t device, void* stream);
void blaze_free(Blaze* b);
// Error remains valid until the next failure on this thread.
const char* blaze_error(void);
// Returns {"config":..., "report":...} or NULL. Valid until next blaze_info, blaze_calibration or free.
const char* blaze_info(Blaze* b);
// Nonnegative query result, -1 on error.
int32_t blaze_is_target(Blaze* b, const char* label);
int32_t blaze_rank(Blaze* b, size_t site);

// All functions below return 0 on success, -1 on failure.
// Row-major contiguous, non-overlapping buffers. X and dX have [rows,input],
// dY and delta [rows,output]. Device and scalar type follow the configuration.
// CUDA buffers must stay live until the submitted stream work completes.
int32_t blaze_observe(Blaze* b, size_t site, int32_t reference, size_t rows, const void* x,
                      const void* dy);
// Snapshot JSON before selection. Same lifetime as blaze_info.
const char* blaze_calibration(Blaze* b);
// Select from live probes, or reuse saved probes on a fresh engine.
int32_t blaze_select(Blaze* b);
int32_t blaze_select_from(Blaze* b, const char* profile_json);
// Finish live calibration using pooled counts and sums including this worker.
int32_t blaze_select_pooled(Blaze* b, const char* profile_json);

// Data parallelism. Query the number of device FP32 values after each compaction.
// Flags are one host uint8_t per candidate site in config order. Average the
// packet across workers and take max of the flags, then replace before step.
// Packet order is site order, each active site stores dA, dB, dE contiguously.
int64_t blaze_gradient_len(Blaze* b);
int32_t blaze_pack_gradients(Blaze* b, float* data, size_t length, uint8_t* flags, size_t count);
int32_t blaze_replace_gradients(Blaze* b, const float* data, size_t length, const uint8_t* flags,
                                size_t count);

// For shifted supervised tokens or sampled actions. All buffers are contiguous
// on the configured device. The loss is sum(row losses) * weight. Set weight
// to 1/rows for a mean. grad has the same shape and dtype as logits.
// In RL mode old_logp and advantages each contain rows FP32 values, otherwise
// both must be NULL. CUDA reports invalid data asynchronously via blaze_sync.
typedef struct BlazeTokens {
    size_t rows, vocab;
    const void* logits;
    const int64_t* labels;
    const float* old_logp;
    const float* advantages;
    float clip, weight;
    float* loss;
    void* grad;
} BlazeTokens;
int32_t blaze_token_loss(Blaze* b, const BlazeTokens* tokens);

// Optional tape saves one backward GEMM. Allocate [rows,blaze_rank(b,site)]
// elements in the activation dtype per live call. Pass the same unchanged
// buffer to backward before stepping, or pass NULL for recomputation.
int32_t blaze_forward(Blaze* b, size_t site, size_t rows, const void* x, void* delta, void* tape);
// Accumulate into an existing frozen output in the second GEMM.
int32_t blaze_forward_add(Blaze* b, size_t site, size_t rows, const void* x, void* output, void* tape);
// dx is optional. Adds to parameter gradients. Caller adds dx to base gradient.
int32_t blaze_backward(Blaze* b, size_t site, size_t rows, const void* x, const void* dy, void* dx,
                       const void* tape);
int32_t blaze_step(Blaze* b);
int32_t blaze_sync(Blaze* b);
int32_t blaze_save(Blaze* b, const char* path);
int32_t blaze_export(Blaze* b, const char* new_directory, const char* base_model);
#ifdef __cplusplus
}
#endif
#endif

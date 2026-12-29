# Verification and benchmarks

## What ran

The test system used Linux x86-64 on an Intel Core Ultra 9 285H. Software included GCC 16.2, Rust 1.100.1, PyTorch 2.16.0+cpu, Transformers 4.57.6 and PEFT 0.22.0. CPU code was built in release mode with `native-cpu`. Timing results are local measurements, sensitive to CPU scheduling, thermal state and allocator behavior.

- 18 Rust tests cover routing, input validation, no-signal behavior, cubic schedules, masking, compaction, gradient accumulation, finite differences, nonfinite updates, direct output accumulation, objectives, profile validation and pooling, expert participation, gradient exchange and exact CPU continuation.
- The native C++ test compares 4,400 matrix products against scalar calculations and verifies that all saved state planes retain the correct components. It also checks 48 grouped updates at irregular shapes against the per-site optimizer. AddressSanitizer and UndefinedBehaviorSanitizer passed.
- 28 host tests cover numerical agreement with independent autograd and Adam calculations, cached and recomputed projections, checkpoint errors, variable ranks, shared, packed and routed experts, fused projection slices, replay grouping, vocabulary-size token losses, clipped policy gradients and PEFT round trips. Tiny randomly initialized GPT-2, Llama, T5 and Mamba models exercised different graph layouts. Mamba used its sequential implementation. PEFT warns about the Transformers version and adjusts Conv1D weight orientation for GPT-2.
- A Rust finite-difference test checks sliding-window grouped-query attention with rotary positions. Six cross-runtime tests compare the standalone Rust host with Transformers for Llama, Mistral and Qwen2, each with SFT and policy loss. They compare per-site observations, ranks and complete state through pruning, covering FP16, BF16, FP32, tied weights and sharded inputs.
- Two CPU processes using Gloo matched the combined-batch reference on routed experts, including regrowth and monotone pruning. On SmolLM2, one versus two workers with two records per optimizer step gave the same final ranks. The largest absolute difference across the saved weights, Adam moments and importance estimates was 0.0000183.
- CUDA Toolkit 13.5 compiled the C++/CUDA backend on x86-64 and cross-compiled it for Arm64. `cuobjdump` confirmed SM 90, 100, 103, 120 and 121 code objects plus PTX. Both libraries loaded and ran CPU training on their respective hosts, with QEMU emulating Arm64. The GPU diagnostic reported the absent driver. Device kernels, NCCL and physical Grace hardware remain unverified.

## Small language model checks

Both examples used [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) in FP32. Each started with 210 candidate sites excluding the output head, selected eight and reduced total physical rank from 64 to 24.

| Check | Base | Adapted |
|---|---:|---:|
| Mean completion loss, four C++ training records | 0.66637 | 0.55368 |
| Mean correct-action probability, six browser training menus | 35.27% | 48.94% |
| Mean correct-action probability, four control menus | 33.30% | 33.20% |

These are training and calibration checks. The browser demo uses a simulated menu, four action samples per menu and four records per update. It does not measure browser automation or held-out performance. The C++ example does not test compilation or benchmark coding ability.

For example, layer 2's value projection retained rank 3 in the C++ run and was omitted in the browser run. Layer 23's key projection retained rank 4 for browser actions and was omitted for C++. Layer 11's MLP down projection received ranks 7 and 1 respectively. After PEFT reload, maximum absolute logit differences from the native checkpoint on the first target example were 0.000034 for C++ and 0.000105 for the browser example.

The standalone Rust host independently selected the same eight C++ projections. Its final step had a loss of 0.77739 versus 0.77737 using the Python trainer. These step losses are for the last record. The table averages all four after training. Reusing the browser calibration profile from the Python run gave the same rounded training-menu probabilities after Rust training and PEFT reload.

## Held-out targeting experiment

We reserved 16 C++ prompts and eight unrelated prompts. For the browser task, we held out 12 new menus and six controls and tested all six action orderings per menu. No held-out prompt enters calibration or an optimizer step. The browser metric is the probability of choosing the correct answer when sampling among three actions. Chance is 33.33%. C++ loss is the mean of the per-record completion cross entropies in nats.

| Site selection | C++ loss ↓ | Control loss ↓ | Browser probability ↑ | Control probability ↑ |
|---|---:|---:|---:|---:|
| Frozen base | 0.61809 | 1.70753 | 33.45% | 33.03% |
| Matched random | 0.59139 | 1.70305 | 33.52% | 33.04% |
| Target gradient only | 0.53845 | 1.69162 | 33.79% | 32.95% |
| Target and reference gradients | 0.53754 | 1.68620 | 33.64% | 33.02% |

The default selector reduced held-out C++ loss by **9.1% relative to matched random sites** in this small test. Target-only selection was almost as effective. Browser results stayed near chance. The training-menu gains did not transfer clearly to new menus. These checks cannot establish general coding or computer-use ability.

[Per-seed measurements and rank assignments](heldout.json) cover 18 training runs. Each strategy uses seeds 7, 42 and 91, eight selected sites, initial rank sum 64 and final sum 24. The random baseline samples eligible projections without replacement while matching the ordered input and output widths of the default selection. Initial factors use the same seed and position in this ordered subset. This differs from initializing by index in the full model in the normal CLI. Final parameter counts vary when the retained ranks land on different widths. The controls test sensitivity to location, with no claim of significance from three seeds.

## Timing

Both paths use identical initial factors, input shapes and a fixed rank of eight, including an orthogonality penalty, importance updates, backpropagation and Adam. The comparison is against eager PyTorch with fused Adam. It excludes selection, pruning, checkpoint I/O, data loading and tokenization. It does not compare against torch.compile, graph capture, or every optimized training stack. Numbers below are medians of per-trial mean step times. Speedup is PyTorch time divided by Blaze time.

**Full-model step.** SmolLM2-135M, four CPU threads, one synthetic sequence of 64 tokens with next-token loss, three warmup steps, five alternating trials of ten steps. Both paths share the same frozen PyTorch model and selected projections.

| Adapted sites | Blaze (ms) | PyTorch (ms) | Speedup |
|---:|---:|---:|---:|
| 8 | 125.90 | 130.07 | 1.03× |
| 64 | 138.67 | 142.14 | 1.03× |

The differences are small relative to run-to-run variation. A [later repetition](cpu-repeat.json) on the same machine under substantial background load gave 298.61 vs 188.89 ms (0.63×) at eight sites and 174.13 vs 201.57 ms (1.16×) at 64. Individual trials took 155–513 ms. There is no demonstrated consistent end-to-end speedup. Most work remains in the frozen backbone.

**Replayed actions.** One browser prompt generated four one-token actions with different advantages. With four records per step, the [first replay benchmark](replay.json) measured 300.28 ms for sequential Blaze and 69.81 ms when sharing identical causal inputs. Eager PyTorch went from 291.84 to 68.91 ms with the same grouping. The repeat measured 274.65 to 64.96 ms for Blaze and 285.48 to 66.09 ms for PyTorch. Reusing a model pass accounts for the roughly fourfold gain in both hosts. This benefit requires repeated inputs. Each measurement used five trials of six steps after three warmups. The token count flag only applies to synthetic SFT, and the accumulation flag only to replay.

**Isolated adapter.** One pinned CPU thread, ten warmup steps per path and seven alternating trials of 40 steps. Shape is token count × input width, with equal output width. The largest case varied especially strongly by core and run.

| Logical CPU | Shape | Blaze (µs) | PyTorch (µs) | Speedup |
|---|---|---:|---:|---:|
| 3 (performance) | 16 × 512 | 37.18 | 161.01 | 4.33× |
| 3 | 128 × 1024 | 171.20 | 312.77 | 1.83× |
| 3 | 512 × 4096 | 6195.74 | 4742.99 | 0.77× |
| 9 (efficiency) | 16 × 512 | 61.87 | 237.17 | 3.83× |
| 9 | 128 × 1024 | 248.97 | 442.57 | 1.78× |
| 9 | 512 × 4096 | 4325.09 | 7274.43 | 1.68× |

[Original measurements](cpu.json) record the timing parameters and full-model samples. The [repeat](cpu-repeat.json) includes all isolated samples, with ratios from 1.53× to 4.04×. Retain the original 0.77× result when assessing risk for the largest shape. These timings use the Python host with the same frozen graph for both paths. They do not benchmark the standalone Rust decoder.

## Reproduce

Use an activated host environment as described in the README. Substitute available CPU indices and the desired model path.

```sh
make test test-host test-llama test-workers sanitize
for core in 3 9; do
  for shape in "16 512" "128 1024" "512 4096"; do
    set -- $shape
    taskset -c "$core" python python/benchmark.py --tokens "$1" --width "$2" --trials 7 --steps 40
  done
done
for sites in 8 64; do
  python python/benchmark_model.py --model "$MODEL" --sites "$sites"
done
python python/benchmark_model.py --model "$MODEL" --rollouts examples/smollm2/browser.jsonl --steps 6
python python/compare_targeting.py --model "$MODEL" --rollouts examples/smollm2/browser.jsonl --output results.json
```

Use the exact SmolLM2 base and tokenizer for the packaged token IDs. For a separate dataset use `--config TASK.json --data train.jsonl --eval heldout.jsonl` in place of `--rollouts` in the comparison script. The custom RL metric is the offline clipped policy loss, which does not measure live environment return.

The comparison script also runs a fixed-rank LoRA baseline on the default-selected sites with uniform per-site rank matched to the final rank budget (no pruning, with alpha rescaled to preserve the adaptive run's scale) and records its exact parameter count. The held-out JSON above predates this baseline and is left unchanged. The benchmark scripts report tokens per second and CUDA peak allocator memory when available. `python/cpp_eval.py` can compile and run records that provide optional `preamble` and `tests` fields with time and memory limits; the bundled C++ fixtures contain only completion strings without reference tests, so no compilation or correctness benchmark result is claimed.

On Hopper or Blackwell, set CUDA_HOME and the library path as in the README and use a matching PyTorch CUDA build. These commands require an actual GPU. The GPU tests exercise FP32 and BF16, including irregular dimensions, cached activations, regrowth and compaction. Both benchmark scripts synchronize the device around timed regions.

```sh
make test-gpu-native test-cuda
# If two devices are available
make test-workers-cuda
cuobjdump -lelf target/release/liblm_blaze.so
cuobjdump -lptx target/release/liblm_blaze.so
python python/benchmark.py --device cuda-bf16 --tokens 2048 --width 4096 --rank 16
python python/benchmark_model.py --device cuda-bf16 --model "$MODEL" --tokens 512 --sites 64
```

# LM Blaze

LM Blaze trains task-calibrated AdaLoRA adapters. Rust chooses projections, schedules the global rank budget, and saves checkpoints. C++17 and CUDA implement the adapter, backpropagation and optimizer. The engine has no dependency on PyTorch or llama.cpp.

A task such as *SFT for C++ programming* selects C++ examples. *RL for computer use* selects browser actions. Blaze measures activations and loss gradients on those examples and on background data. It ranks projections by task sensitivity, allocates adapters, then redistributes rank during training. **The prompt chooses data. The gradients choose parameters.** You need representative examples for the task.

[Integration and math](docs/engine.md) · [Benchmarks and limitations](docs/results.md) · [C API](include/lm_blaze.h) · [Rust API](src/lib.rs) · [Linux binaries](docs/binaries.md)

## Choose a host

| Goal | Entry point |
|---|---|
| Integrate with an existing C++ or Rust runtime | [C++ SFT](examples/host.cpp), [Rust policy](examples/policy.rs) |
| Train a local Llama-style model on CPU without Python | [Standalone Rust trainer](src/bin/blaze-llama/main.rs) |
| Train Transformers causal LMs on CPU or NVIDIA GPUs | [Training CLI](python/train.py) |
| Use a custom architecture or objective | [Projection interface](docs/engine.md#lifecycle), [optional PyTorch bridge](python/lm_blaze.py) |
| Compare a new rank budget with saved measurements | [Rust planner](src/bin/blaze-plan.rs) |

The engine accepts arbitrary named projections with observable input activations and output gradients. It supports separate ranges of a fused matrix, repeated calls, tied modules and routed experts. Operators hidden inside an opaque kernel need an integration point in the host. There is no universal loader for every model graph.

**Verification.** Native CPU code ran on x86-64 and emulated Arm64. CUDA builds for both host architectures contain SM 90, 100, 103, 120 and 121 code objects and compute 90 PTX. No NVIDIA device was available for runtime or speed testing. Full-model CPU measurements varied from 0.63× to 1.16× eager PyTorch throughput. See the [results and raw samples](docs/results.md) before extrapolating.

## Build and run on CPU

Use recent stable Rust, Cargo, a C++17 compiler and GNU Make on 64-bit Linux. These examples run offline once Cargo dependencies are cached.

```sh
make test
cargo run --locked --release --example policy
```

`make cpu` tunes C++ kernels for the build machine. Use `cargo build --locked --release` for a portable CPU library. The shared library is `target/release/liblm_blaze.so`. Rebuilding with different features replaces that file.

### Train a real model with Rust

The optional Rust CPU host reads a local safetensors checkpoint, runs the frozen decoder forward and backward, and writes trainable state and a PEFT adapter. The tokenized fixtures use [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2). In the prepared workspace that model is in `target/smollm`. For a fresh checkout, point `MODEL` at a local copy with its config and weights.

```sh
make llama
export MODEL=target/smollm
target/release/blaze-llama --model "$MODEL" --config examples/cpp.json \
  --data examples/smollm2/cpp.jsonl --output runs/rust-cpp
target/release/blaze-llama --model "$MODEL" --config examples/browser.json \
  --data examples/smollm2/browser.jsonl --accumulate 4 --group-replays \
  --output runs/rust-browser
```

This host accepts token IDs. Use the tokenizer and behavior policy matching your checkpoint. It supports compatible Llama, Mistral and Qwen2 decoders with SiLU, split-half rotary positions and uniform full or sliding-window attention. It reads FP32, FP16 and BF16 safetensors, including shards, into FP32 memory. It keeps token records in RAM. It rejects unsupported layouts such as scaled RoPE. Training runs one sequence at a time. `--group-replays` shares the computation for consecutive records with identical causal inputs and action sets. Add `--eval heldout.jsonl` to score disjoint prompts before and after training; `--eval` expects token-ID JSONL records like the training data, while the bundled `examples/eval/cpp.jsonl` is tokenizer text for the Python host. Calibration probes the first `--probe-count` rows of each group in file order; the Python CLI samples them with its configured seed, so the two hosts can choose different sites when a group has more rows than `--probe-count`.

For optimized dense products with an installed LP64 OpenBLAS library, build with `cargo build --release --locked --features native-cpu,openblas --bin blaze-llama`. The default build uses portable Rust matrix multiplication.

## Build for NVIDIA GPUs

Use a CUDA Toolkit with nvcc, cuBLAS and the requested targets. CUDA 13.5 compiled the complete target set. Build on the target host or use the Arm64 package for Grace.

```sh
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
make cuda
make test-gpu-native
```

| GPU family | Native code |
|---|---|
| H100, H200, GH200 | SM 90 |
| B200, GB200 | SM 100 |
| B300, GB300 | SM 103 |
| RTX Blackwell | SM 120 |
| GB10 | SM 121 |

The defaults follow [NVIDIA's compute capability table](https://developer.nvidia.com/cuda/gpus). Every CUDA build includes compute 90 PTX for [forward compatibility](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html). To limit compilation, use e.g. `BLAZE_CUDA_ARCHS=90,100 make cuda`. Choose `cuda-bf16` for BF16 activations and factors with FP32 accumulation and optimizer state, or `cuda-f32` for FP32. The CUDA library also supports CPU execution.

## Train with the optional Python host

PyTorch runs the frozen graph and propagates gradients between adapter sites. Blaze owns all adapter state. Use `--loss native` for the Rust or CUDA token loss and gradient. The default `--loss torch` uses PyTorch cross entropy.

In the prepared workspace, use `source .venv/bin/activate`, `make cpu` and `export MODEL=target/smollm DEVICE=cpu OMP_NUM_THREADS=4`. For a new environment, build the appropriate native library first, then use the following commands.

```sh
# Start with the PyTorch build matching the host and GPU.
python -m pip install -r python/requirements.txt
python -m pip install 'peft>=0.14,<1' pytest
export MODEL=HuggingFaceTB/SmolLM2-135M
export DEVICE=cuda-bf16    # Use cpu for a CPU build.
```

### C++ supervised fine-tuning

```sh
python python/train.py --model "$MODEL" --device "$DEVICE" \
  --config examples/cpp.json --data examples/cpp.jsonl --output runs/cpp-demo
```

Each JSONL record needs a `domain`, `prompt` and `completion`. Supply nonempty strings or token ID arrays. The CLI tokenizes the two strings separately without adding special tokens. Include boundary whitespace explicitly. Supervision starts at the first completion token. Use explicit IDs for exact tokenization. For another task set `"domain": "translation"`, for example, and label corresponding records `translation`. Nonmatching records are calibration controls.

### Browser policy training

```sh
python examples/browser_rollout.py --model "$MODEL" > browser.jsonl
python python/train.py --model "$MODEL" --device "$DEVICE" \
  --config examples/browser.json --data browser.jsonl --accumulate 4 \
  --group-size 4 --output runs/browser-demo
python examples/browser_rollout.py --model "$MODEL" --evaluate runs/browser-demo/adapter
```

The example samples a three-action toy menu and measures expected reward on those menus. It does not control a browser. For real offline rollouts, supply one `old_logp` per action token from the behavior policy and a scalar or per-token `advantage`. Optional `allowed_ids` restricts all action tokens in one record to the same set of vocabulary IDs. The behavior probabilities must use that exact action space. Training uses the clipped policy term with clip 0.2. Environment interaction, reward collection, advantage estimation and any critic stay in the rollout system.

`--accumulate` sets records per optimizer update. `--group-size` batches equal-length records and shares identical causal inputs in a deterministic model. The bridge evaluates each sampled action's probability and advantage separately. Keep both flags at 1 for ordinary sequential training.

### Inspect targeting before training

```sh
python python/train.py --model "$MODEL" --device "$DEVICE" --config examples/cpp.json \
  --data examples/cpp.jsonl --calibrate-only --output runs/probes
target/release/blaze-plan examples/cpp.json runs/probes/calibration.json
python python/train.py --model "$MODEL" --device "$DEVICE" --config examples/cpp.json \
  --data examples/cpp.jsonl --profile runs/probes/calibration.json --output runs/from-profile
```

Change `max_sites`, `initial_rank`, `budget` or `reference_weight` to re-plan without another model pass. Pool disjoint probes with `blaze-plan --write-profile pooled.json CONFIG PROFILE_A PROFILE_B`. Use a fresh destination. Both trainers accept `--model-key` to identify a checkpoint consistently when the path changes. This string is a caller-supplied identity. Use an immutable revision identifier if different checkpoints share a name.

### Data parallelism

```sh
torchrun --standalone --nproc-per-node=2 python/train.py --distributed \
  --model "$MODEL" --device "$DEVICE" --config examples/cpp.json \
  --data examples/cpp.jsonl --accumulate 4 --output runs/two-workers
```

Use one full replica per process. CUDA uses NCCL, CPU uses Gloo. Workers split probe examples and pool their measurements. Each training step averages only adapter gradients and shares expert participation flags. `--accumulate` is global and must divide evenly across workers. `--group-size` must fit the local share. Only rank zero writes outputs. See [worker requirements](docs/engine.md#data-parallel-workers).

## Outputs

- `calibration.json` contains aggregate probe statistics for a live calibration run. It excludes prompts and token sequences.
- `report.json` pairs sites and allocations by index and includes the final scores, rank distribution and optimizer counts, plus a `rank_history` trace recorded at every rank change (starting from the loaded step after `--resume`) and a `signal` summary of target versus background sensitivity.
- `state.safetensors` holds native trainable weights, Adam moments, importance estimates and schedule position. Set `--save-every 50` for periodic saves. Replace `--config ...` with `--resume path/to/state.safetensors` to continue. Keep the base weights, data order, grouping and accumulation settings fixed. Use a fresh output directory.
- `adapter/` is a PEFT LoRA configuration and safetensors file. Use `PeftModel.from_pretrained(base_model, "runs/cpp-demo/adapter")` for supported site types.

During calibration the CLI prints the target and background measurements behind the selected projections and warns when the two groups are indistinguishable (no useful task-specific signal). Final rank changes are printed after training and recorded in `report.json`.

For custom objectives, encoder-decoder models, multimodal inputs, fused ranges and host integration details, see the [engine guide](docs/engine.md). The [verification page](docs/results.md) includes reproduction commands and the held-out comparison with matched random targets.

## License

MIT — see [LICENSE](LICENSE).

# Integration and math

## Task calibration

A site is one callable projection with an input width, an output width and a stable identifier. Several invocations can share the same site. Pick candidates using the host's model structure. Use the same objective for probes and training, with representative examples, matched masking and comparable loss scaling across domains.

For one row, input `x` and upstream gradient `g` give a per-token weight gradient `g xᵀ`. Its squared Frobenius norm is `||x||² ||g||²`. Blaze computes the mean of this quantity over rows, divides by input and output widths, averages equally over probe calls and takes the square root for each group. This takes linear work in the two widths and never forms the full weight gradient.

For target RMS `t`, reference RMS `b` and nonnegative reference weight `w`, score = `t² / (t + w b)`. Zero-target sites are ineligible. With no reference, or with `reference_weight=0`, score = `t`. This is a heuristic for sensitivity to the task. A high score does not demonstrate that a layer stores a particular concept. Inactive experts have no observations. Use enough probes to see the experts of interest. Use [compare_targeting.py](../python/compare_targeting.py) to compare held-out behavior against random sites of matching shapes and selection by target sensitivity alone.

Task labels are resolved locally in [config.rs](../src/config.rs). C++, CPP, CXX and C++ version names map to `cpp`. Computer use, browser, browsing and web navigation map to `browser`. For any other domain, set `"domain": "my-domain"` explicitly and label the records accordingly. The label `target` is always accepted. Without a recognized phrase or an override the engine looks for `target`. Other labels form the background group. No model is called to interpret prose.

Profiles contain per-site call counts and sums of normalized squared observations. `Engine::calibration` takes a snapshot before selection. `Calibration::merge` pools disjoint shards. `Calibration::plan` reruns selection without allocating any adapter. `Engine::select_from` consumes a compatible profile on a fresh engine. `select_pooled` handles a collective that includes local probes. Reuse checks the schema, ordered site descriptors, objective, resolved domain and model key. For generic `target` tasks the normalized task string is also checked. Match the tokenizer, masking, objective scaling and base revision across all shards. Aggregates cannot detect duplicated examples.

## Lifecycle

1. Describe sites in order. Create the engine with a [Rust Config](../src/config.rs) or the same JSON for [blaze_new](../include/lm_blaze.h). The Python bridge fills `sites` from the model.
2. During frozen backwards, pass each input and upstream gradient to `observe`. In C, use `reference = !blaze_is_target(handle, label)` after checking the return value. Call `select` once. Zero signal is an error.
3. For each active site, add the output of `forward` to the base output. `forward_add` can accumulate into an existing buffer. For a projection followed by a nonlinearity, apply the update **before** that nonlinearity.
4. Pass the input and total upstream gradient to `backward`. Add the adapter's input gradient to the frozen operation's input gradient. A null destination skips the input-gradient product. Backward accumulates parameter gradients. Divide the loss by the desired accumulation count in the host.
5. Call `step` once per optimizer step. This consumes all accumulated gradients. Sites without a backward call keep their weights, moments and sensitivity estimates. Their Adam bias correction advances only on participation. The rank schedule still runs globally and can prune dormant directions. At least one site must participate per step across all workers. Refresh active ranks after each compaction. Do not use a pre-step graph after updating. Checkpoint only between completed steps.
6. Synchronize CUDA before reading device results on the CPU. Check return codes and read `blaze_error()` on failure. Use `blaze_free` on every handle. Reload from a checkpoint if a backend update fails.

An example descriptor for an arbitrary fused projection follows.

```json
{
  "task": "Computer Use",
  "objective": "rl",
  "device": "cuda-bf16",
  "sites": [{"name": "blocks.0.mix", "input": 4096, "output": 6144}],
  "initial_rank": 16, "budget": 8, "alpha": 16,
  "steps": 1000, "warmup": 100, "interval": 20, "final_steps": 100
}
```

All buffers use contiguous row-major layout. Flatten leading dimensions into rows. Row counts can differ by site. CPU slices use FP32. Raw pointers are on the configured device and use the configured dtype. Output buffers must be disjoint. The host owns their lifetimes until all stream work has completed. Passing invalid shapes or pointers through C can violate memory safety. Keep the same current CUDA device and live stream throughout. Handles are non-reentrant. No implicit device migration occurs.

## Token losses

The host can supply any differentiable loss. For the built-in objective, pass already shifted logits for supervised or sampled action tokens only. A row is a vocabulary or an allowed action set. In the latter case labels index that smaller set. Leave padding and prompt positions out. For logits from user text, the final prompt position predicts the first completion token.

- SFT uses negative log probability of the label.
- RL uses `-min(ratio * advantage, clamp(ratio, 1-clip, 1+clip) * advantage)` where `ratio = exp(logp - old_logp)`. This is a token-level clipped surrogate. The CLI uses a clip of 0.2.

`loss::tokens` takes CPU slices and computes a mean. The C ABI uses [BlazeTokens](../include/lm_blaze.h) and scales the sum and its gradient by `weight`. Labels are int64, optional policy inputs are FP32 and the loss is one FP32 scalar. The gradient and logits use the activation dtype. CUDA uses one thread block per row. It recomputes probabilities without allocating an additional FP32 log-softmax tensor. Check `blaze_sync` to catch invalid input on CUDA.

```python
loss, gradient = engine.token_loss(logits, labels)
logits.backward(gradient)
engine.step()
```

## Rank allocation

The update follows [AdaLoRA, Zhang et al., ICLR 2023](https://arxiv.org/abs/2303.10512), with an added calibration stage and orthonormal initialization. Internally A and B store one direction per row.

```text
A[r,d]     B[r,o]     E[r]     scale = alpha / initial_site_rank
Z = X Aᵀ
delta = (Z ⊙ (scale E)) B
U = dY Bᵀ
dE = scale sum_rows(Z ⊙ U)
dA = (U ⊙ (scale E))ᵀ X
dB = (Z ⊙ (scale E))ᵀ dY
dX = (U ⊙ (scale E)) A
```

E starts at zero. The first forward exactly preserves the base output for finite inputs. The penalty is `orthogonal * (||AAᵀ − I||²_F + ||BBᵀ − I||²_F)`. The first step skips roundoff in the initially zero penalty. Adam uses β₁ = 0.9, β₂ = 0.999 and ε = 1e−8.

Before each update, compute `I = |weight * gradient|`, `S = 0.85 S + 0.15 I`, then `U = 0.85 U + 0.15 |I − S|` for every parameter. A direction scores the sum of its gate's `S U` and the means over each of its A and B rows. Choose the global top directions. Equal scores break ties by component index and then site index.

| Setting | Default | Meaning |
|---|---:|---|
| `reference_weight` | 1 | Reference sensitivity multiplier during selection |
| `max_sites` | ceil(eligible / 4) | Maximum projections selected by probes |
| `initial_rank` | 8 | Maximum per site, capped by both widths |
| `budget` | ceil(initial rank sum / 2) | Global final rank, **not** a parameter or byte count |
| `alpha` | 8 | Fixed scale numerator |
| `lr` | 0.001 | Adam learning rate |
| `orthogonal` | 0.001 | Penalty coefficient, zero disables |
| `steps` | 100 | Total optimizer updates |
| `warmup` | 10 | Full-capacity steps |
| `interval` | 5 | Steps between cuts, measured from warmup |
| `final_steps` | 10 | Fixed allocation steps after final compaction |
| `regrow` | true | Temporarily zero gates at intermediate cuts |
| `seed` | 42 | Direction initialization and CLI calibration sampling |

Let `end = steps − final_steps`. At a cut on step `s`, keep `budget + round((initial − budget) * ((end − s)/(end − warmup))³)`. Always perform the final cut at `end` if pruning is needed. With regrowth, masked gates can reopen between cuts. The report distinguishes physical `rank` from `kept_at_last_cut`. Setting `regrow=false` physically removes directions after every cut. Compaction copies the same component indices across weights, moments and statistics. Scale stays fixed through every cut. Export transposes B and folds the gate and scale into it, using equal per-module PEFT rank and alpha.

## Runtime costs

A selected site with physical rank r has `r(d + o + 1)` parameters. The six live FP32 planes hold weights, two Adam moments, two importance estimates and gradients. BF16 adds a cached copy of A and B. The optimizer updates that cache in the same CUDA kernel as the FP32 update. Shared workspace covers two token-by-rank matrices and one rank-square Gram matrix. Saving, restoring and compacting require additional transient space. The host is responsible for the frozen graph and activations.

With a forward tape, Blaze saves `Z` in one row-by-rank buffer per live call to skip one backward GEMM. Pass null for recomputation. The Python bridge uses the tape by default. Use `Blaze(..., cache=False)` to trade compute for memory. Rank scores move to the host only at scheduled cuts. CUDA can report asynchronous errors at synchronization, profiling, checkpointing or pruning.

For physical ranks up to 32 the CUDA optimizer groups up to 48 participating sites. One launch computes both symmetric Gram residuals for the group. A second launch stages full columns of the old factors in shared memory, adds the orthogonality gradient, updates Adam and importance statistics, refreshes the BF16 cache, and clears the gradients. The Gram launch is skipped when the penalty is zero. The temporary Gram workspace is 384 KiB per engine on first use. Larger ranks use per-site cuBLAS products. Set `BLAZE_CUDA_FUSION=0` before creating a handle to force that path at all ranks. GPU results can differ slightly across runs due to parallel reductions.

## Python host

```python
from lm_blaze import Blaze

with Blaze(model, task="SFT for C++", objective="sft", max_sites=8) as b:
    for label, batch in calibration:
        with b.probe(label):
            task_loss(model, batch).backward()
    report = b.select()
    for batch in training:
        task_loss(model, batch).backward()
        b.step()
    b.save("state.safetensors")
    b.export("adapter", base_model_id)
```

Put `python/` on PYTHONPATH. Define the batch and loss functions in the host. Use a single-device model and ordinary first-order autograd. Avoid gradient checkpointing during probes, mixed-device dispatch and CUDA graph capture across allocation changes. The bridge freezes base parameters and restores their gradient flags at context exit. It accepts custom `sites={"path": (input_width, output_width)}` for modules with a tensor input (first positional, `input`, or `hidden_states`) and tensor output with matching leading dimensions. The CLI excludes the model's output head by default. Use `--include-head` to include it. Individual modules bypassed by fused execution cannot be observed. PEFT may impose extra module restrictions, including Mamba output projections. A native checkpoint can still serve a custom host.

The native v2 checkpoint validates shapes and schedule, including per-site optimizer counts. v1 checkpoints restore the original global Adam step for all selected sites. It does not store frozen weights, tokenizer, dataset cursor, sampler state or a base-model fingerprint. The CLI checks `model_key` when present and reconstructs its cyclic data position from step and accumulation. Keep those inputs fixed when resuming. Calibration samples up to `--probe-count` examples per group (default 16). Only target examples enter optimizer steps. Losses are averaged per record, then over accumulation, with no automatic padding or truncation.

## Fused projections and custom graphs

For a fused output of width 6144 partitioned into query, key and value ranges of widths 4096, 1024 and 1024, pass a JSON file to the Python CLI with `--splits ranges.json`. Use real module names from the model.

```json
{"blocks.0.mix": [4096, 1024, 1024]}
```

The same mapping works as `Blaze(model, splits=...)`. Widths must be positive and cover the entire output. Blaze probes each slice independently and only computes the selected adapters in training. On export, it stacks the selected A matrices and places the B columns in the corresponding output ranges, filling all other rows of those columns with zero. This preserves the effective update in a PEFT-compatible projection at the cost of a potentially larger exported B matrix.

Native hosts can register nonoverlapping portions with `Site::new("value", 4096, 1024).within("blocks.0.mix", 5120, 6144)`. In C configuration JSON, use the following descriptor.

```json
{"name":"value","input":4096,"output":1024,
 "slice":{"module":"blocks.0.mix","start":5120,"total":6144}}
```

Use full-width X and packed slice-width output and gradient buffers. The native host scatters each delta into its indicated columns and sums the input gradients. A strided view into the full output must be packed before calling the C ABI.

For functional projections with no callable submodule, pass `manual=True` and stable names. Insert `adapt` immediately after the frozen projection in the host. For example, a packed expert bank can call the following function for the rows routed to each expert.

```python
def expert(engine, packed, expert_id, x):
    base = torch.nn.functional.linear(x, packed[expert_id])
    return engine.adapt(f"bank.{expert_id}", x, base)

sites = {f"bank.{i}": (input_width, output_width) for i in range(count)}
with Blaze(model, task="C++", sites=sites, manual=True) as engine:
    # Run the ordinary probe, selection and training loop through expert().
    ...
```

Manual names can identify any affine junction. Reload the native checkpoint for a host whose names have no matching PEFT modules. For an opaque fused operator, expose a tensor boundary or add an implementation inside the host's operator. No automatic parameter surgery occurs inside compiled kernels.

## Data-parallel workers

Use identical base weights, site order, engine build, dtype, task configuration, dataset ordering and checkpoint on every worker. Each worker must fit the full frozen graph. Workers need compatible numerical behavior so that global rank decisions remain consistent. Tensor-parallel and pipeline-parallel partitioning require host integration.

The [Python worker helper](../python/workers.py) exchanges a configuration digest, sums calibration counts and measurements, and checks rank vectors before transferring gradients after compaction. It uses ordinary distributed collectives with one model per process. Only the adapter state is trainable. The frozen model is neither wrapped in DistributedDataParallel nor transmitted each step.

To integrate another transport using C or Rust, first select from the same pooled profile and initialize identical replicas. On every optimizer step, perform these operations.

1. Accumulate local backward calls using equally sized batches with local mean loss. An empty local expert set is allowed.
2. Call `blaze_gradient_len` after any rank change. Allocate that many FP32 elements on the engine device. Allocate one CPU byte per configured site.
3. Call `blaze_pack_gradients`. The packet concatenates dA, dB and dE in site order, skipping zero-rank sites. A participation flag is 1 if any backward call touched that site. Unvisited active sites contribute zeros.
4. Average FP32 packets and take the elementwise maximum of flags across replicas. With unequal local batch sizes weight gradients by the number of examples. Preserve ordering between CUDA copies, the collective and the engine's stream.
5. Call `blaze_replace_gradients`, then `blaze_step` on every replica. All ranks need at least one participating site globally. Checkpoint on a single worker.

Rank compaction changes packet size. Reusing a stale packet or dropping a locally active flag is an error. The CPU implementation exposes the equivalent checked Rust slice methods in [collective.rs](../src/collective.rs).

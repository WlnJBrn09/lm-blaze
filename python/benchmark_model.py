"""Time a causal LM including its frozen backbone with identical fixed-rank adapters.

Timing regions synchronize CUDA before and after the loop and alternate path
order across trials. Peak CUDA allocator memory and tokens per second are
reported. Selection, pruning, calibration, checkpoint I/O, data loading and
tokenization are excluded; time to a held-out quality threshold is not measured.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch
from benchmark_metrics import (
    median,
    peak_memory_bytes,
    reset_peak_memory,
    speedup,
    sync_device,
    tokens_per_second,
)
from lm_blaze import Blaze, discover
from safetensors.torch import load_file
from train import backward_batch, backward_group, encode
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda-bf16", "cuda-f32"], default="cpu")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--sites", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rollouts", help="instead of synthetic SFT, benchmark browser JSONL")
    parser.add_argument("--accumulate", type=int, default=4)
    args = parser.parse_args()
    if args.accumulate < 1:
        parser.error("accumulate must be positive")
    if (
        min(args.rank, args.sites, args.tokens, args.steps, args.warmup, args.trials, args.threads)
        < 1
    ):
        parser.error("all counts must be positive")
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA device requested but torch.cuda is not available")
    torch.set_num_threads(args.threads)
    torch.manual_seed(123)
    device = torch.device("cpu" if args.device == "cpu" else "cuda")
    dtype = torch.bfloat16 if args.device == "cuda-bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_safetensors=True)
    model.to(device).eval().requires_grad_(False)
    ids = torch.randint(0, model.config.vocab_size, (1, args.tokens + 1), device=device)
    head = model.get_output_embeddings()
    sites = {
        k: v
        for k, v in discover(model).items()
        if min(v) >= args.rank and model.get_submodule(k) is not head
    }
    if not sites:
        parser.error("no eligible projection sites at the requested rank")
    cfg = {
        "task": "throughput",
        "device": args.device,
        "initial_rank": args.rank,
        "alpha": args.rank,
        "max_sites": args.sites,
        "budget": args.rank * args.sites,
        "steps": args.warmup + args.steps * args.trials,
        "warmup": 0,
        "final_steps": 0,
    }

    rows = []
    if args.rollouts:
        cfg.update(task="computer use", objective="rl")
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        rows = [
            encode(raw, tokenizer, True)
            for line in Path(args.rollouts).read_text().splitlines()
            if line.strip() and (raw := json.loads(line))["domain"] == "browser"
        ]
        if not rows:
            parser.error("expected browser records")

    def loss():
        logits = model(ids[:, :-1], use_cache=False).logits
        return torch.nn.functional.cross_entropy(logits[0].float(), ids[0, 1:])

    def measure(fn):
        sync_device(device)
        reset_peak_memory(device)
        start = time.perf_counter()
        for _ in range(args.steps):
            fn()
        sync_device(device)
        elapsed = 1e3 * (time.perf_counter() - start) / args.steps
        return elapsed, peak_memory_bytes(device)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "initial"
        with Blaze(model, sites=sites, **cfg) as b:
            with b.probe("target"):
                if rows:
                    for row in rows[:16]:
                        backward_batch(model, row, device, probe=True)
                else:
                    loss().backward()
            report = b.select()
            b.save(path)
            spec = b.config
            selected = [(i, k) for i, k in enumerate(b.names) if report["allocations"][i]["rank"]]
        initial = load_file(path)
        weights = {
            name: initial[f"site.{i}"][0].to(device).clone().requires_grad_(True)
            for i, name in selected
        }
        opt = torch.optim.Adam(list(weights.values()), lr=spec["lr"], fused=True)
        sensitivity = {k: torch.zeros_like(w) for k, w in weights.items()}
        deviation = {k: torch.zeros_like(w) for k, w in weights.items()}
        r = args.rank
        eye = torch.eye(r, device=device)

        def factors(name):
            d, o = sites[name]
            a, up, e = weights[name].split([r * d, r * o, r])
            return a.view(r, d), up.view(r, o), e

        def hook(name):
            def apply(module, inputs, y):
                a, up, e = factors(name)
                z = inputs[0].to(dtype) @ a.to(dtype).T
                return y + ((z.float() * e).to(dtype) @ up.to(dtype)).to(y.dtype)

            return apply

        def replay(step, together):
            group = [rows[(step * args.accumulate + k) % len(rows)] for k in range(args.accumulate)]
            if together:
                backward_group(model, group, device, accumulate=args.accumulate)
            else:
                for row in group:
                    backward_batch(model, row, device, accumulate=args.accumulate)

        def eager():
            opt.zero_grad(set_to_none=True)
            if rows:
                replay(eager_step[0], grouped)
                eager_step[0] += 1
                value = None
            else:
                value = loss()
            if opt.state:
                penalty = sum(
                    (m @ m.T - eye).square().sum() for k in weights for m in factors(k)[:2]
                )
                penalty = spec["orthogonal"] * penalty
                value = penalty if value is None else value + penalty
            if value is not None:
                value.backward()
            with torch.no_grad():
                for name, w in weights.items():
                    instant = (w * w.grad).abs_()
                    sensitivity[name].lerp_(instant, 0.15)
                    deviation[name].lerp_(instant.sub_(sensitivity[name]).abs_(), 0.15)
            opt.step()

        # Alternate on one frozen model to avoid requiring two models in VRAM.
        # Only time training. The initial selection, hook changes and I/O are untimed.
        samples = {}
        peaks = {}
        # Reset both optimizers to the same initial state for each comparison.
        original = path
        for grouped in [False, True] if rows else [False]:
            suffix = "_grouped" if grouped else ""
            for key in ("torch" + suffix, "blaze" + suffix):
                samples[key], peaks[key] = [], []
            if grouped:
                with torch.no_grad():
                    for i, name in selected:
                        weights[name].copy_(initial[f"site.{i}"][0])
                        sensitivity[name].zero_()
                        deviation[name].zero_()
                opt = torch.optim.Adam(list(weights.values()), lr=spec["lr"], fused=True)
            path = Path(tmp) / ("grouped" if grouped else "regular")
            path.write_bytes(original.read_bytes())
            eager_step = [0]
            for trial in range(args.trials):
                for key in ["blaze", "torch"] if trial % 2 == 0 else ["torch", "blaze"]:
                    if key == "blaze":
                        with Blaze(
                            model, sites=sites, checkpoint=path, device=args.device
                        ) as engine:

                            def native(grouped=grouped):
                                if rows:
                                    replay(engine.version, grouped)
                                else:
                                    loss().backward()
                                engine.step()

                            if trial == 0:
                                for _ in range(args.warmup):
                                    native()
                            elapsed, peak = measure(native)
                            samples[key + suffix].append(elapsed)
                            peaks[key + suffix].append(peak)
                            engine.save(path)
                    else:
                        hooks = [
                            model.get_submodule(k).register_forward_hook(hook(k)) for k in weights
                        ]
                        try:
                            if trial == 0:
                                for _ in range(args.warmup):
                                    eager()
                            elapsed, peak = measure(eager)
                            samples[key + suffix].append(elapsed)
                            peaks[key + suffix].append(peak)
                        finally:
                            for h in hooks:
                                h.remove()
    medians = {k: median(v) for k, v in samples.items()}
    if rows:
        tokens_per_step = sum(len(rows[k % len(rows)]["ids"]) - 1 for k in range(args.accumulate))
    else:
        tokens_per_step = args.tokens
    peak_report = None
    peak_medians = None
    if device.type == "cuda":
        peak_report = peaks
        peak_medians = {key: median(values) for key, values in peaks.items()}
    throughput = {
        key: round(tokens_per_second(tokens_per_step, value / 1e3), 2)
        for key, value in medians.items()
    }
    print(
        json.dumps(
            {
                **vars(args),
                "torch_version": torch.__version__,
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "tokens_per_step": tokens_per_step,
                "samples_ms": samples,
                "medians_ms": medians,
                "speedup": speedup(medians["torch"], medians["blaze"]),
                "tokens_per_second": throughput,
                "peak_memory_bytes": peak_report,
                "peak_memory_median_bytes": peak_medians,
                **(
                    {
                        "grouped_speedup": speedup(
                            medians["torch_grouped"], medians["blaze_grouped"]
                        ),
                        "blaze_grouping_gain": speedup(
                            medians["blaze"], medians["blaze_grouped"]
                        ),
                        "torch_grouping_gain": speedup(
                            medians["torch"], medians["torch_grouped"]
                        ),
                    }
                    if rows
                    else {}
                ),
            }
        )
    )


if __name__ == "__main__":
    main()

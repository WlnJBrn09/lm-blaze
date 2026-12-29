"""Adapter-only train step. Identical FP32 start, gradients, and fixed rank.
Excludes the host model, domain calibration, I/O, and global pruning.

Timing regions synchronize CUDA before and after the loop and alternate path
order across trials. Peak CUDA allocator memory and tokens per second are
reported in addition to per-step timings; calibration and time-to-quality are
not included in this microbenchmark.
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
from lm_blaze import Blaze, _Delta
from safetensors.torch import load_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--output", type=int)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda-bf16", "cuda-f32"], default="cpu")
    p.add_argument("--orthogonal", type=float, default=0.001)
    args = p.parse_args()
    args.output = args.output or args.width
    n, d, o, r = args.tokens, args.width, args.output, args.rank
    if min(n, d, o, r, args.steps, args.trials, args.warmup) < 1 or r > min(d, o):
        p.error("invalid shapes or trial counts")
    if args.orthogonal < 0:
        p.error("orthogonal penalty must be nonnegative")
    if args.device != "cpu" and not torch.cuda.is_available():
        p.error("CUDA device requested but torch.cuda is not available")
    torch.manual_seed(123)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu" if args.device == "cpu" else "cuda")
    dtype = torch.bfloat16 if args.device == "cuda-bf16" else torch.float32
    x = torch.randn(n, d, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(n, o, device=device, dtype=dtype) / n
    # Provide a site descriptor without allocating any dense base matrix.
    host = torch.nn.Sequential(torch.nn.Identity())
    host.register_parameter("stub", torch.nn.Parameter(torch.empty(0, device=device)))
    total = args.warmup + args.steps * args.trials
    config = {
        "task": "microbenchmark",
        "device": args.device,
        "initial_rank": r,
        "budget": r,
        "alpha": r,
        "steps": total,
        "warmup": 0,
        "final_steps": 0,
        "orthogonal": args.orthogonal,
    }
    with Blaze(host, sites={"0": (d, o)}, **config) as b:
        # Direct C ABI to isolate adapter work from any host model.
        from lm_blaze import _check, _lib

        _check(_lib.blaze_observe(b.handle, 0, 0, n, x.data_ptr(), g.data_ptr()))
        b.select()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            b.save(path)
            w = load_file(path)["site.0"][0].to(device).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=b.config["lr"], fused=True)
        s, u = torch.zeros_like(w), torch.zeros_like(w)
        eye = torch.eye(r, device=device)

        def blaze():
            x.grad = None
            _Delta.apply(x, b.anchor, b, 0).backward(g)
            b.step()

        def eager():
            x.grad = w.grad = None
            a, up, e = w.split([r * d, r * o, r])
            a, up = a.view(r, d), up.view(r, o)
            z = x @ a.to(dtype).T
            y = (z.float() * e).to(dtype) @ up.to(dtype)
            if args.orthogonal and opt.state:
                penalty = sum((m @ m.T - eye).square().sum() for m in [a, up])
                torch.autograd.backward((y, args.orthogonal * penalty), (g, None))
            else:
                y.backward(g)
            with torch.no_grad():
                instant = (w * w.grad).abs_()
                s.lerp_(instant, 0.15)
                u.lerp_(instant.sub_(s).abs_(), 0.15)
            opt.step()

        def measure(fn, count, record_peak=False):
            sync_device(device)
            if record_peak:
                reset_peak_memory(device)
            start = time.perf_counter()
            for _ in range(count):
                fn()
            sync_device(device)
            elapsed = 1e6 * (time.perf_counter() - start) / count
            peak = peak_memory_bytes(device) if record_peak else None
            return elapsed, peak

        samples = {fn: [] for fn in (blaze, eager)}
        peaks = {fn: [] for fn in (blaze, eager)}
        for fn in samples:
            measure(fn, args.warmup)
        for trial in range(args.trials):
            for fn in [eager, blaze] if trial % 2 else [blaze, eager]:
                elapsed, peak = measure(fn, args.steps, record_peak=True)
                samples[fn].append(elapsed)
                peaks[fn].append(peak)
        native_us, torch_us = (median(v) for v in samples.values())
        peak_report = None
        peak_medians = None
        if device.type == "cuda":
            peak_report = {"blaze": peaks[blaze], "torch": peaks[eager]}
            peak_medians = {
                "blaze": median(peaks[blaze]),
                "torch": median(peaks[eager]),
            }
        print(
            json.dumps(
                dict(
                    **vars(args),
                    torch_version=torch.__version__,
                    gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                    blaze_us=round(native_us, 2),
                    torch_us=round(torch_us, 2),
                    speedup=round(speedup(torch_us, native_us), 3),
                    samples_us={"blaze": samples[blaze], "torch": samples[eager]},
                    tokens_per_second={
                        "blaze": round(tokens_per_second(n, native_us / 1e6), 2),
                        "torch": round(tokens_per_second(n, torch_us / 1e6), 2),
                    },
                    peak_memory_bytes=peak_report,
                    peak_memory_median_bytes=peak_medians,
                )
            )
        )


if __name__ == "__main__":
    main()

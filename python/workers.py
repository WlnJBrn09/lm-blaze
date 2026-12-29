"""One data-parallel replica per process. The host chooses the transport."""

import hashlib
import json
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist


class Workers:
    def __init__(self, enabled, device):
        self.device = device
        self.rank = dist.get_rank() if enabled else 0
        self.count = dist.get_world_size() if enabled else 1
        self.primary = self.rank == 0
        self.signature = None

    def agree(self, settings):
        """Fail before tensor collectives if worker layouts or plans differ."""
        if self.count < 2:
            return
        encoded = json.dumps(settings, sort_keys=True, allow_nan=False).encode()
        digest = torch.tensor(
            list(hashlib.sha256(encoded).digest()), device=self.device, dtype=torch.uint8
        )
        copies = [torch.empty_like(digest) for _ in range(self.count)]
        dist.all_gather(copies, digest)
        if any(not torch.equal(digest, x) for x in copies):
            raise RuntimeError("workers disagree on model, training settings or rank allocation")

    def calibration(self, engine):
        """Pool sums and counts over disjoint probe shards, including unused sites."""
        profile = engine.calibration()
        if self.count > 1:
            self.agree(engine.config)
            keys = ("target_calls", "reference_calls", "target_sum", "reference_sum")
            values = profile["measurements"]
            stats = torch.tensor(
                [[v[k] for k in keys] for v in values], device=self.device, dtype=torch.float64
            )
            dist.all_reduce(stats)
            for v, (t, r, ts, rs) in zip(values, stats.tolist(), strict=True):
                v.update(
                    target_calls=int(t), reference_calls=int(r), target_sum=ts, reference_sum=rs
                )
        return profile

    def step(self, engine):
        if self.count < 2:
            engine.step()
            return
        # Check on *every scheduled cut*, even if this worker kept its old
        # ranks. Conditional local checks could leave another worker waiting.
        cfg = engine.config
        end = cfg["steps"] - cfg["final_steps"]
        step = engine.version
        if (
            self.signature is None
            or step == end
            or (
                not cfg["regrow"]
                and cfg["warmup"] < step < end
                and (step - cfg["warmup"]) % cfg["interval"] == 0
            )
        ):
            self.agree((step, engine.ranks))
            self.signature = engine.ranks
        grads, flags = engine.gradient_packet()
        masks = flags.to(self.device)
        dist.all_reduce(masks, op=dist.ReduceOp.MAX)
        dist.all_reduce(grads)
        grads.div_(self.count)
        engine.replace_gradients(grads, masks.cpu())
        engine.step()

    def mean(self, value):
        if self.count > 1:
            dist.all_reduce(value)
            value.div_(self.count)
        return value


@contextmanager
def workers(enabled, device):
    if enabled:
        if device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        yield Workers(enabled, device)
    finally:
        if enabled:
            dist.destroy_process_group()

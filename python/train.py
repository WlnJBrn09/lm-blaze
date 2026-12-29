"""Causal-LM host with selectable native or PyTorch token losses."""

import argparse
import hashlib
import inspect
import json
import math
import random
import statistics
import sys
from array import array
from functools import lru_cache
from pathlib import Path

import torch
from lm_blaze import Blaze, discover
from transformers import AutoModelForCausalLM, AutoTokenizer
from workers import workers


def validate(row, rl, limit):
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    label = row.get("domain")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("expected a nonempty domain")
    for key in ("prompt", "completion"):
        value = row.get(key)
        if isinstance(value, str):
            if not value:
                raise ValueError(f"{key} must be nonempty text or a list of valid token IDs")
        elif isinstance(value, list):
            if not value or not all(
                type(v) is int and (limit is None or 0 <= v < limit) for v in value
            ):
                raise ValueError(f"{key} must be nonempty text or a list of valid token IDs")
        else:
            raise ValueError(f"{key} must be nonempty text or a list of valid token IDs")
    if rl:
        if row.get("old_logp") is None:
            raise ValueError("expected one nonpositive finite old_logp per action token")
        if row.get("advantage") is None:
            raise ValueError("advantage must be a finite scalar or match old_logp")
        allowed = row.get("allowed_ids")
        if allowed is not None:
            if (
                not isinstance(allowed, list)
                or not allowed
                or not all(
                    type(v) is int and (limit is None or 0 <= v < limit) for v in allowed
                )
                or len(set(allowed)) != len(allowed)
            ):
                raise ValueError(
                    "invalid allowed_ids: expected unique allowed IDs including every action"
                )
            completion = row["completion"]
            if isinstance(completion, list) and not set(completion).issubset(allowed):
                raise ValueError(
                    "invalid allowed_ids: expected unique allowed IDs including every action"
                )
    elif any(row.get(k) is not None for k in ("old_logp", "advantage", "allowed_ids")):
        raise ValueError("unexpected policy fields for SFT")


def encode(row, tokenizer, rl):
    validate(row, rl, len(tokenizer))

    def ids(key):
        value = row[key]
        if isinstance(value, str):
            value = tokenizer.encode(value, add_special_tokens=False)
        if (
            not isinstance(value, list)
            or not value
            or not all(type(v) is int and 0 <= v < len(tokenizer) for v in value)
        ):
            raise ValueError(f"{key} must be nonempty text or a list of valid token IDs")
        return value

    prompt, completion = ids("prompt"), ids("completion")
    item = {"domain": row["domain"], "ids": torch.tensor(prompt + completion), "start": len(prompt)}
    if rl:
        # These must come from the sampling policy, with the same tokenization.
        try:
            old = torch.tensor(row["old_logp"], dtype=torch.float32)
        except (TypeError, ValueError) as e:
            raise ValueError("expected one nonpositive finite old_logp per action token") from e
        try:
            adv = torch.tensor(row["advantage"], dtype=torch.float32)
        except (TypeError, ValueError) as e:
            raise ValueError("advantage must be a finite scalar or match old_logp") from e
        if old.shape != (len(completion),) or not torch.isfinite(old).all() or (old > 0).any():
            raise ValueError("expected one nonpositive finite old_logp per action token")
        if adv.shape not in [(), old.shape] or not torch.isfinite(adv).all():
            raise ValueError("advantage must be a finite scalar or match old_logp")
        item.update(old=old, advantage=adv)
        if row.get("allowed_ids") is not None:
            choices = row["allowed_ids"]
            if len(set(choices)) != len(choices) or not set(completion).issubset(choices):
                raise ValueError(
                    "invalid allowed_ids: expected unique allowed IDs including every action"
                )
            item.update(
                choices=torch.tensor(choices),
                actions=torch.tensor([choices.index(a) for a in completion]),
            )
    return item


@lru_cache(maxsize=64)
def _supports_suffix(model_type):
    return "logits_to_keep" in inspect.signature(model_type.forward).parameters


def _forward(model, inputs, count):
    # Skip projecting prompt positions when supported by the host.
    kwargs = {"logits_to_keep": count} if _supports_suffix(type(model)) else {}
    logits = model(input_ids=inputs, use_cache=False, **kwargs).logits
    return logits[:, -count:]


def predictions(model, row, device):
    ids = row["ids"].to(device)
    start = row["start"]
    actions = ids[start:]
    logits = _forward(model, ids[:-1].unsqueeze(0), actions.numel())[0]
    if "choices" in row:
        logits = logits.index_select(-1, row["choices"].to(device))
        actions = row["actions"].to(device)
    return logits, actions


def _losses(logits, actions, old, advantage):
    neg_logp = torch.nn.functional.cross_entropy(logits.float(), actions, reduction="none")
    if old is None:
        return neg_logp
    ratio = (-neg_logp - old.to(logits.device)).exp()
    advantage = advantage.to(logits.device)
    return -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)


def objective(model, row, device, *, probe=False):
    logits, actions = predictions(model, row, device)
    losses = _losses(logits, actions, row.get("old"), row.get("advantage"))
    # Avoid weighting a short completion's gradient by the inverse token count during probes.
    return losses.sum() if probe else losses.mean()


def _backward(logits, actions, old, advantage, native, weight):
    if native is None:
        loss = _losses(logits, actions, old, advantage).sum() * weight
        if loss.requires_grad:
            loss.backward()
        return loss.detach()
    logits = logits.to(native.dtype)
    loss, grad = native.token_loss(
        logits, actions, old_logp=old, advantages=advantage, weight=weight
    )
    if logits.requires_grad:
        logits.backward(grad)
    return loss


def backward_batch(model, row, device, *, native=None, probe=False, accumulate=1):
    logits, actions = predictions(model, row, device)
    weight = 1.0 if probe else 1.0 / (actions.numel() * accumulate)
    return _backward(logits, actions, row.get("old"), row.get("advantage"), native, weight)


def _shape(row):
    return (len(row["ids"]), row["start"], len(row.get("choices", ())), "old" in row)


def _batches(rows, group_size):
    """Group equal-shape records within one window, at most group_size per batch."""
    buckets = {}
    for row in rows:
        key = _shape(row)
        bucket = buckets.setdefault(key, [])
        bucket.append(row)
        if len(bucket) == group_size:
            yield bucket
            buckets[key] = []
    for bucket in buckets.values():
        if bucket:
            yield bucket


def backward_group(model, rows, device, *, native=None, accumulate):
    """Batch equal shapes and share identical causal inputs within this window.

    Only the forward inputs are deduplicated. Each action keeps its own
    denominator, old probability and advantage, including repeated samples.
    """
    if model.training:
        raise ValueError("shared forwards require a deterministic model in eval mode")
    groups = {}
    for row in rows:
        groups.setdefault(_shape(row), []).append(row)
    total = torch.zeros((), device=device)
    for (length, start, choices, rl), group in groups.items():
        if len(group) == 1:
            total += backward_batch(model, group[0], device, native=native, accumulate=accumulate)
            continue
        count = length - start
        unique = {}
        indices = []
        for row in group:
            prefix = tuple(row["ids"][:-1].tolist())
            indices.append(unique.setdefault(prefix, len(unique)))
        inputs = torch.tensor(list(unique), device=device)
        logits = _forward(model, inputs, count)
        if choices:
            # Advanced indexing gathers only permitted actions. Never copy
            # the full vocabulary for each draw from the same menu.
            index = torch.tensor(indices, device=device)[:, None, None]
            time = torch.arange(count, device=device)[None, :, None]
            allowed = torch.stack([r["choices"] for r in group]).to(device)[:, None, :]
            logits = logits[index, time, allowed]
            actions = torch.cat([r["actions"] for r in group])
        else:
            if len(unique) < len(group):
                logits = logits.index_select(0, torch.tensor(indices, device=device))
            actions = torch.cat([r["ids"][start:] for r in group])
        old = torch.cat([r["old"] for r in group]) if rl else None
        advantage = torch.cat([r["advantage"].expand(count) for r in group]) if rl else None
        total += _backward(
            logits.flatten(0, 1),
            actions.to(device),
            old,
            advantage,
            native,
            1.0 / (count * accumulate),
        )
    return total


def signal_summary(report):
    """Summarize whether target sensitivity differs from background sensitivity."""
    allocations = report["allocations"]
    targets = [
        a for a in allocations if a.get("target_calls", 0) > 0
    ]
    nonzero = [a for a in targets if a.get("target_rms", 0.0) > 0]
    paired = [
        a
        for a in targets
        if a.get("reference_calls", 0) > 0
        and (a.get("target_rms", 0.0) > 0 or a.get("reference_rms", 0.0) > 0)
    ]
    ratios = []
    for a in paired:
        target, reference = a.get("target_rms", 0.0), a.get("reference_rms", 0.0)
        if reference > 0:
            ratios.append(target / reference)
        elif target > 0:
            ratios.append(math.inf)
    above = sum(
        a.get("target_rms", 0.0) > a.get("reference_rms", 0.0) for a in paired
    )
    identical = bool(paired) and all(
        math.isclose(
            a.get("target_rms", 0.0),
            a.get("reference_rms", 0.0),
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
        for a in paired
    )
    if identical:
        warning = (
            "calibration found no useful task-specific signal: target and background "
            f"measurements are identical on all {len(paired)} probed sites; selection "
            "reflects sensitivity shared with background examples"
        )
    elif paired and above == 0:
        warning = (
            "calibration found no positive task-specific contrast: target RMS does not "
            f"exceed background RMS on any of {len(paired)} probed sites"
        )
    else:
        warning = None
    ratio = statistics.median(ratios) if ratios else None
    return {
        "target_sites": len(targets),
        "nonzero_target_sites": len(nonzero),
        "reference_sites": len(paired),
        "sites_target_above_reference": above,
        "median_target_reference_ratio": (
            ratio if ratio is not None and math.isfinite(ratio) else None
        ),
        "no_task_specific_contrast": bool(paired) and warning is not None,
        "warning": warning,
    }


def signal_summary_from_profile(profile):
    allocations = []
    for m in profile["measurements"]:
        target_calls = m["target_calls"]
        reference_calls = m["reference_calls"]
        allocations.append(
            {
                "target_calls": target_calls,
                "reference_calls": reference_calls,
                "target_rms": math.sqrt(m["target_sum"] / max(target_calls, 1)),
                "reference_rms": math.sqrt(m["reference_sum"] / max(reference_calls, 1)),
            }
        )
    return signal_summary({"allocations": allocations})


def print_signal(summary):
    if summary["target_sites"]:
        nonzero, total = summary["nonzero_target_sites"], summary["target_sites"]
        print(
            "calibration measurements: "
            f"{nonzero}/{total} target-probed sites nonzero, "
            f"{summary['reference_sites']} sites also background-probed"
        )
    if summary["reference_sites"]:
        ratio = summary["median_target_reference_ratio"]
        ratio_text = "n/a" if ratio is None else f"{ratio:.3g}"
        above, total = summary["sites_target_above_reference"], summary["reference_sites"]
        print(
            "task-specific contrast: "
            f"{above}/{total} sites target RMS > background RMS, "
            f"median ratio {ratio_text}"
        )
    else:
        print(
            "task-specific contrast: no background probes; selection uses target sensitivity alone"
        )
    if summary["warning"]:
        print("warning:", summary["warning"], file=sys.stderr)


def select_or_exit(select, primary):
    try:
        return select()
    except RuntimeError as error:
        message = str(error)
        if "no nonzero target gradients" in message:
            message = f"calibration found no useful task-specific signal: {message}"
        if primary:
            print(f"error: {message}", file=sys.stderr)
        raise SystemExit(1) from None


def rank_snapshot(engine):
    info = engine.info()
    names = [site["name"] for site in info["config"]["sites"]]
    return {
        name: (a["rank"], a["kept_at_last_cut"])
        for name, a in zip(names, info["report"]["allocations"])
        if a["initial"] > 0 or a["rank"] > 0
    }


def rank_trace_entry(step, snapshot):
    return {
        "step": step,
        "ranks": {name: rank for name, (rank, _) in snapshot.items()},
        "kept_at_last_cut": {name: kept for name, (_, kept) in snapshot.items()},
    }


def index_rows(source, engine, tokenizer=None, lines=None, digest=None):
    # A fixed-size byte offset per record avoids retaining tokenized copies
    # of the whole dataset, especially large browser traces.
    groups = (array("Q"), array("Q"))
    domains = {}
    rl = getattr(engine, "config", {}).get("objective") == "rl"
    limit = len(tokenizer) if tokenizer is not None else None
    for number, line in enumerate(source, 1):
        if digest is not None:
            digest.update(line)
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            validate(row, rl, limit)
            label = row["domain"]
            if label not in domains:
                domains[label] = engine.is_target(label)
            offset = source.tell() - len(line)
            groups[0 if domains[label] else 1].append(offset)
            if lines is not None:
                lines[offset] = number
        except Exception as e:
            raise ValueError(f"{source.name} line {number}: {e}") from e
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="local model directory or Hugging Face ID")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path)
    group.add_argument("--resume", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda-f32", "cuda-bf16"], default="cpu")
    p.add_argument("--probe-count", type=int, default=16, help="max examples per group")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--accumulate", type=int, default=1, help="global records per update")
    p.add_argument(
        "--distributed", action="store_true", help="run under torchrun with one replica per worker"
    )
    p.add_argument(
        "--group-size",
        type=int,
        default=1,
        help="batch up to this many records within --accumulate, sharing repeated prefixes",
    )
    p.add_argument("--include-head", action="store_true")
    p.add_argument("--splits", type=Path, help="JSON mapping fused module paths to output widths")
    p.add_argument("--profile", type=Path, help="reuse a calibration JSON file instead of probing")
    p.add_argument(
        "--calibrate-only",
        action="store_true",
        help="save measurements without allocating adapters",
    )
    p.add_argument("--model-key", help="stable base model identifier for calibration and resume")
    p.add_argument("--seed", type=int, help="override config seed for fresh runs")

    p.add_argument(
        "--loss",
        choices=["torch", "native"],
        default="torch",
        help="native computes token loss and gradients without a log-softmax tensor",
    )
    args = p.parse_args()
    if args.seed is not None and not 0 <= args.seed < 1 << 64:
        p.error("seed must be an unsigned 64-bit integer")
    if args.seed is not None and args.resume:
        p.error("seed is restored from the checkpoint on resume")
    if not 1 <= args.group_size <= args.accumulate:
        p.error("group-size must be between 1 and accumulate")
    if min(args.accumulate, args.probe_count) < 1 or args.save_every < 0:
        p.error("invalid counts")
    config = json.loads(args.config.read_text()) if args.config else {}
    if args.resume and (args.profile or args.calibrate_only):
        p.error("resume already contains a selected adapter")
    if args.calibrate_only and args.profile:
        p.error("choose live calibration or a saved profile")
    if args.config:
        config["model_key"] = args.model_key or config.get("model_key") or args.model
        if args.seed is not None:
            config["seed"] = args.seed
    if args.splits:
        config["splits"] = json.loads(args.splits.read_text())
    config["device"] = args.device
    device = "cpu" if args.device == "cpu" else "cuda"
    with workers(args.distributed, device) as team:
        if not args.calibrate_only and (
            args.accumulate % team.count or args.group_size > args.accumulate // team.count
        ):
            p.error(
                "accumulate must be divisible by worker count and group-size must fit each worker"
            )
        run(args, config, device, team, p)


def run(args, config, device, team, p):
    local = args.accumulate // team.count
    dtype = torch.bfloat16 if args.device == "cuda-bf16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_safetensors=True)
    model.to(device).eval()
    sites = discover(model)
    if not args.include_head and not args.resume:
        head = model.get_output_embeddings()
        sites = {k: v for k, v in sites.items() if model.get_submodule(k) is not head}
    out = args.output
    if team.primary:
        out.mkdir(parents=True, exist_ok=True)
    if (out / "adapter").exists():
        p.error("output already contains an adapter, use a new directory")
    with (
        Blaze(model, sites=sites, checkpoint=args.resume, **config) as engine,
        args.data.open("rb") as source,
    ):
        cfg = engine.config
        torch.manual_seed(cfg["seed"])
        if args.resume and cfg["model_key"] not in (None, args.model_key or args.model):
            p.error("checkpoint model_key differs from the supplied model identifier")
        native = engine if args.loss == "native" else None
        lines, digest = {}, hashlib.sha256()
        targets, refs = index_rows(source, engine, tokenizer, lines, digest)

        team.agree(
            (
                cfg,
                len(targets),
                len(refs),
                digest.hexdigest(),
                str(args.model),
                str(args.resume) if args.resume else None,
                engine.version,
                args.accumulate,
                args.group_size,
                args.loss,
                args.probe_count,
                bool(args.resume),
                bool(args.profile),
                args.calibrate_only,
            )
        )

        @lru_cache(maxsize=64)
        def read(offset):
            source.seek(offset)
            try:
                row = json.loads(source.readline())
                return encode(row, tokenizer, cfg["objective"] == "rl")
            except Exception as e:
                raise ValueError(f"{args.data} line {lines[offset]}: {e}") from e

        if not targets and not args.calibrate_only:
            p.error(f"no examples match {engine.info()['report']['domain']}")
        if not targets and not refs:
            p.error(f"no records in {args.data}")
        if not args.resume and not args.profile:
            rng = random.Random(cfg["seed"])
            for group in (targets, refs):
                offsets = rng.sample(group, min(args.probe_count, len(group)))
                for offset in offsets[team.rank :: team.count]:
                    row = read(offset)
                    with engine.probe(row["domain"]):
                        backward_batch(model, row, device, probe=True, native=native)
            profile = team.calibration(engine)
            if team.primary:
                (out / "calibration.json").write_text(json.dumps(profile, indent=2) + "\n")
                print_signal(signal_summary_from_profile(profile))
            if args.calibrate_only:
                if team.primary:
                    print("saved", out / "calibration.json")
                return
            report = select_or_exit(
                lambda: engine.select(profile, pooled=True)
                if team.count > 1
                else engine.select(),
                team.primary,
            )
        elif args.profile:
            profile = json.loads(args.profile.read_text())
            team.agree(profile)
            if team.primary:
                print_signal(signal_summary_from_profile(profile))
            report = select_or_exit(lambda: engine.select(profile), team.primary)
            if team.primary:
                (out / "calibration.json").write_text(json.dumps(profile, indent=2) + "\n")
        if not args.resume and team.primary:
            print("domain", report["domain"], "training examples", len(targets))
            for name, a in zip(engine.names, report["allocations"]):
                if a["rank"]:
                    print(
                        f"  {name}  score={a['score']:.5g}  "
                        f"target_rms={a['target_rms']:.4g}  "
                        f"reference_rms={a['reference_rms']:.4g}  initial rank={a['rank']}"
                    )
        trace = []
        last_ranks = None
        if team.primary:
            last_ranks = rank_snapshot(engine)
            trace.append(rank_trace_entry(engine.version, last_ranks))
        for step in range(engine.version, cfg["steps"]):
            total = torch.zeros((), device=device)
            start = step * args.accumulate + team.rank * local
            rows = (read(targets[(start + j) % len(targets)]) for j in range(local))
            for batch in _batches(rows, args.group_size):
                total += backward_group(model, batch, device, native=native, accumulate=local)
            value = team.mean(total).item()
            if not math.isfinite(value):
                raise FloatingPointError("nonfinite training objective")
            team.step(engine)
            if not team.primary:
                continue
            print(f"step={step + 1} loss={value:.6f}")
            ranks = rank_snapshot(engine)
            if ranks != last_ranks:
                trace.append(rank_trace_entry(step + 1, ranks))
                last_ranks = ranks
            if args.save_every and (step + 1) % args.save_every == 0:
                engine.save(out / "state.safetensors")
        if not team.primary:
            return
        engine.save(out / "state.safetensors")
        engine.export(out / "adapter", args.model)
        info = engine.info()
        info["signal"] = signal_summary(info["report"])
        info["rank_history"] = trace
        (out / "report.json").write_text(json.dumps(info, indent=2) + "\n")
        print("final ranks:")
        names = [site["name"] for site in info["config"]["sites"]]
        for name, a in zip(names, info["report"]["allocations"]):
            if a["initial"]:
                print(
                    f"  {name}  rank {a['initial']} -> {a['rank']}  "
                    f"kept_at_last_cut={a['kept_at_last_cut']}  "
                    f"optimizer_steps={a['optimizer_steps']}"
                )


if __name__ == "__main__":
    main()

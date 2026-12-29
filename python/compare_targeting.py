"""Matched-rank site selection experiments on the two bundled examples.

Calibrate only on training data. An ordered subset fixes the correspondence
between starting factors across locations of identical shape. Evaluate each
trained policy once on the reserved prompts. The test prompts never enter a
probe, a gradient step, or a stopping criterion.

Methods include the default contrastive selector, matched-shape random sites,
target-gradient-only site selection, and a fixed-rank LoRA baseline. The
fixed-rank baseline uses the same default-selected sites and total rank budget
with uniform per-site rank and no pruning or rank reallocation; exact parameter
counts are recorded for every run. Held-out prompts are unseen examples of the
same task, not unseen task families.
"""

import argparse
import itertools
import json
import random
import statistics
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch
from lm_blaze import Blaze, discover
from train import _supports_suffix, encode, objective
from transformers import AutoModelForCausalLM, AutoTokenizer

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def records(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


METHODS = ("contrastive", "matched_random", "target_only", "fixed_rank_lora")


def matched(names, sites, seed):
    """Sample without replacement within width pairs, preserving the order of shapes."""
    pools = defaultdict(list)
    for name, shape in sites.items():
        pools[shape].append(name)
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    return [pools[sites[name]].pop() for name in names]


def fixed_rank_plan(cfg, names, sites):
    """Build a no-pruning uniform-rank LoRA config matched to the rank budget.

    The rank per site is floor(target rank budget / number of selected sites).
    Every selected site receives that rank, so total rank is r * len(names),
    which equals the requested budget when it divides evenly. If the budget is
    smaller than the selected site count, only the first `budget` selected sites
    are kept at rank one. Ranks are also capped by each site's smaller width.
    The final Blaze budget is set to the initial rank sum, which disables all
    cuts (Blaze skips pruning whenever initial == target). Alpha is rescaled so
    the effective per-site scale alpha / initial_rank matches the adaptive run.
    """
    names = list(names)
    if not names:
        raise ValueError("fixed-rank LoRA needs at least one selected site")
    if cfg.get("budget") is None:
        raise ValueError("fixed-rank LoRA requires an explicit target rank budget")
    budget = int(cfg["budget"])
    if budget < 1:
        raise ValueError("fixed-rank LoRA needs a positive rank budget")
    if budget < len(names):
        names = names[:budget]
    rank = budget // len(names)
    rank = min(rank, min(min(sites[name]) for name in names))
    fixed = dict(cfg)
    original_rank = int(cfg.get("initial_rank", 8))
    original_alpha = float(cfg.get("alpha", 8.0))
    fixed["initial_rank"] = rank
    fixed["alpha"] = original_alpha * rank / original_rank
    fixed["budget"] = rank * len(names)
    return fixed, rank, names


def parameter_summary(runs):
    """Summarize actual adapted parameter counts by method across seeds."""
    summary = {}
    for method in METHODS:
        values = [run["parameters"] for run in runs if run["method"] == method]
        if not values:
            continue
        summary[method] = {
            "mean": statistics.mean(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
            "runs": len(values),
        }
    return summary


def browser_cases(tokenizer):
    keys = ["A", "B", "C"]
    tokens = [tokenizer.encode(" " + key, add_special_tokens=False) for key in keys]
    if any(len(token) != 1 for token in tokens):
        raise ValueError("action labels must be single tokens")
    cases = defaultdict(list)
    for domain, goal, options in json.loads((EXAMPLES / "eval/browser.json").read_text()):
        for perm in itertools.permutations(range(3)):
            menu = "".join(f"{key}. {options[i]}\n" for key, i in zip(keys, perm))
            prompt = f"{goal}.\n{menu}Answer:"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            cases[len(ids)].append((domain, ids, perm.index(0)))
    return [tok[0] for tok in tokens], cases


@torch.no_grad()
def evaluate(model, device, test, menu):
    results = defaultdict(list)
    if menu:
        tokens, groups = test
        kwargs = {"logits_to_keep": 1} if _supports_suffix(type(model)) else {}
        for group in groups.values():
            for start in range(0, len(group), 12):
                batch = group[start : start + 12]
                ids = torch.tensor([row[1] for row in batch], device=device)
                logits = model(ids, use_cache=False, **kwargs).logits[:, -1, tokens]
                probabilities = logits.float().softmax(-1).tolist()
                for (domain, _, correct), prob in zip(batch, probabilities):
                    results[domain].append(prob[correct])
    else:
        for row in test:
            results[row["domain"]].append(objective(model, row, device).item())
    return {key: statistics.mean(values) for key, values in results.items()}


@contextmanager
def train_site_set(model, cfg, sites, names, rows, device, accumulation, seed, calibration):
    layout = {name: sites[name] for name in names}
    profile = calibration.copy()
    by_name = {s["name"]: (s, m) for s, m in zip(profile["sites"], profile["measurements"])}
    profile["sites"], profile["measurements"] = zip(*(by_name[name] for name in names))
    with Blaze(model, sites=layout, **dict(cfg, seed=seed, max_sites=len(names))) as engine:
        report = engine.select(profile)
        if any(not a["rank"] for a in report["allocations"]):
            raise ValueError("unreachable projection in control experiment")
        for step in range(cfg["steps"]):
            for j in range(accumulation):
                row = rows[(step * accumulation + j) % len(rows)]
                (objective(model, row, device) / accumulation).backward()
            engine.step()
        yield engine


def compare(model, tokenizer, args, task):
    menu = task == "browser"
    methods = METHODS
    cfg = json.loads((args.config or EXAMPLES / f"{task}.json").read_text())
    rl = cfg.get("objective") == "rl"
    accumulation = args.accumulate or (4 if menu else 1)
    cfg["device"] = args.device
    cfg.setdefault("model_key", args.model)
    device = next(model.parameters()).device
    source = args.data or (args.rollouts if menu else EXAMPLES / "cpp.jsonl")
    data = [encode(row, tokenizer, rl) for row in records(source)]
    sites = {
        name: shape
        for name, shape in discover(model).items()
        if model.get_submodule(name) is not model.get_output_embeddings()
    }
    with Blaze(model, sites=sites, **cfg) as probe:
        target = [row for row in data if probe.is_target(row["domain"])]
        reference = [row for row in data if not probe.is_target(row["domain"])]
        if not target:
            raise ValueError("no matching training examples")
        cfg["steps"] = probe.config["steps"]
        rng = random.Random(probe.config["seed"])
        for group in (target, reference):
            for row in rng.sample(group, min(16, len(group))):
                with probe.probe(row["domain"]):
                    objective(model, row, device, probe=True).backward()
        profile = probe.calibration()
        report = probe.select()
        cfg["budget"] = report["target_rank_sum"]
        scores = report["allocations"]
        selected = [name for name, a in zip(sites, scores) if a["rank"]]
        observed = {name: sites[name] for name, a in zip(sites, scores) if a["target_rms"] > 0}
    with Blaze(model, sites=sites, **dict(cfg, reference_weight=0.0)) as unweighted:
        strongest = unweighted.select(profile)["allocations"]
        sensitivity = [name for name, a in zip(sites, strongest) if a["rank"]]
    prompts = {tuple(row["ids"][: row["start"]].tolist()) for row in data}
    if menu:
        test = browser_cases(tokenizer)
        heldout = [
            (domain, tuple(prompt)) for group in test[1].values() for domain, prompt, _ in group
        ]
        metric = "probability_of_correct_action"
    else:
        test = [
            encode(row, tokenizer, rl) for row in records(args.eval or EXAMPLES / "eval/cpp.jsonl")
        ]
        if not test:
            raise ValueError("empty evaluation file")
        heldout = [(row["domain"], tuple(row["ids"][: row["start"]].tolist())) for row in test]
        metric = "clipped_policy_loss" if rl else "completion_loss"
    if any(prompt in prompts for _, prompt in heldout):
        raise ValueError("a held-out prompt also appears in calibration or training")
    fixed_cfg, fixed_rank, fixed_names = fixed_rank_plan(cfg, selected, sites)
    result = {
        "base": evaluate(model, device, test, menu),
        "metric": metric,
        "evaluation_rows": dict(Counter(domain for domain, _ in heldout)),
        "training_rows": len(target),
        "background_rows": len(reference),
        "steps": cfg["steps"],
        "accumulation": accumulation,
        "eligible_sites": len(observed),
        "initial_rank_sum": report["initial_rank_sum"],
        "target_rank_sum": cfg["budget"],
        "budget_matching": {
            "fixed_rank_lora": {
                "sites": len(fixed_names),
                "rank_per_site": fixed_rank,
                "rank_sum": fixed_cfg["budget"],
                "requested_rank_sum": cfg["budget"],
                "pruning": False,
                "alpha": fixed_cfg["alpha"],
                "scale": fixed_cfg["alpha"] / fixed_rank,
            }
        },
        "runs": [],
    }
    for seed in args.seeds:
        plans = {
            "contrastive": (selected, cfg),
            "matched_random": (matched(selected, observed, seed), cfg),
            "target_only": (sensitivity, cfg),
            "fixed_rank_lora": (fixed_names, fixed_cfg),
        }
        assert tuple(plans) == methods
        for method, (names, method_cfg) in plans.items():
            with train_site_set(
                model, method_cfg, sites, names, target, device, accumulation, seed, profile
            ) as b:
                metrics = evaluate(model, device, test, menu)
                alloc = b.info()["report"]["allocations"]
                ranks = [a["rank"] for a in alloc]
                params = sum((sum(sites[name]) + 1) * r for name, r in zip(names, ranks))
                assert sum(ranks) == method_cfg["budget"]
                print(task, seed, method, metrics, flush=True)
                result["runs"].append(
                    {
                        "seed": seed,
                        "method": method,
                        "metrics": metrics,
                        "parameters": params,
                        "ranks": dict(zip(names, ranks)),
                    }
                )
    result["means"] = {
        method: {
            key: statistics.mean(
                run["metrics"][key] for run in result["runs"] if run["method"] == method
            )
            for key in result["base"]
        }
        for method in methods
    }
    result["stds"] = {
        method: {
            key: statistics.stdev(
                [run["metrics"][key] for run in result["runs"] if run["method"] == method]
            )
            if sum(run["method"] == method for run in result["runs"]) > 1
            else 0.0
            for key in result["base"]
        }
        for method in methods
    }
    result["parameter_summary"] = parameter_summary(result["runs"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--device", choices=["cpu", "cuda-f32", "cuda-bf16"], default="cpu")
    p.add_argument("--rollouts", type=Path, help="browser rollout JSONL for the bundled tasks")
    p.add_argument("--config", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--eval", type=Path, help="held-out JSONL for a custom training task")
    p.add_argument("--accumulate", type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 91])
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or args.threads < 1:
        p.error("use distinct seeds and a positive thread count")
    if args.accumulate is not None and args.accumulate < 1:
        p.error("accumulate must be positive")
    custom = (args.config, args.data, args.eval)
    if not (all(custom) and not args.rollouts or not any(custom) and args.rollouts):
        p.error("use --rollouts for the demos or --config, --data and --eval together")
    torch.set_num_threads(args.threads)
    dtype = torch.bfloat16 if args.device == "cuda-bf16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_safetensors=True)
    model.to("cpu" if args.device == "cpu" else "cuda").eval()
    output = {
        "model": args.model,
        "device": args.device,
        "torch": torch.__version__,
        "threads": args.threads,
    }
    for task in ["custom"] if args.config else ["cpp", "browser"]:
        output[task] = compare(model, tokenizer, args, task)
        args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""End-to-end CLI journeys on a tiny local Llama model.

Run with PYTHONPATH=python python -m pytest -q tests/test_e2e_cli.py.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "python" / "train.py"
ROLLOUT = ROOT / "examples" / "browser_rollout.py"
PLAN = ROOT / "target/release/blaze-plan"
LLAMA = ROOT / "target/release/blaze-llama"
MODEL = ROOT / "target/smollm"
DATA = ROOT / "examples/cpp.jsonl"

torch.set_num_threads(2)


def env():
    values = dict(os.environ)
    values.update(
        {
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return values


def run(*args, cwd=ROOT):
    return subprocess.run(
        [str(a) for a in args],
        cwd=cwd,
        env=env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    if not (MODEL / "tokenizer.json").exists():
        pytest.skip("requires the prepared target/smollm tokenizer")
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    target = tmp_path_factory.mktemp("tiny-model")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        if (MODEL / name).exists():
            shutil.copy(MODEL / name, target / name)
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    LlamaForCausalLM(config).eval().save_pretrained(target, safe_serialization=True)
    return target


def config_file(tmp_path, name="config.json", **overrides):
    cfg = {
        "task": "This SFT task is for C++ programming.",
        "objective": "sft",
        "max_sites": 4,
        "initial_rank": 4,
        "budget": 8,
        "alpha": 8,
        "steps": 8,
        "warmup": 2,
        "interval": 1,
        "final_steps": 2,
        "lr": 0.01,
    }
    cfg.update(overrides)
    path = tmp_path / name
    path.write_text(json.dumps(cfg))
    return path


def first_token_row():
    with (ROOT / "examples/smollm2/cpp.jsonl").open() as handle:
        row = json.loads(handle.readline())
    return row["prompt"], row["completion"]


def test_cpp_artifacts_explain_ranks_and_peft_reload(tmp_path, tiny):
    cfg = config_file(tmp_path)
    out = tmp_path / "run"
    result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                 "--config", cfg, "--data", DATA, "--output", out)
    assert result.returncode == 0, result.stderr
    for name in ["calibration.json", "report.json", "state.safetensors",
                 "adapter/adapter_config.json", "adapter/adapter_model.safetensors"]:
        assert (out / name).is_file(), name

    assert "calibration measurements:" in result.stdout
    assert "task-specific contrast:" in result.stdout
    assert "score=" in result.stdout and "target_rms=" in result.stdout
    assert "reference_rms=" in result.stdout
    assert "final ranks:" in result.stdout

    report = json.loads((out / "report.json").read_text())
    assert {"config", "report", "signal", "rank_history"} <= report.keys()
    allocations = report["report"]["allocations"]
    assert len(allocations) == len(report["config"]["sites"])
    assert report["report"]["initial_rank_sum"] == 16
    assert report["report"]["target_rank_sum"] == 8
    assert sum(a["initial"] for a in allocations) == 16
    assert sum(a["rank"] for a in allocations) == 8
    assert report["signal"]["target_sites"] == 14
    assert report["signal"]["reference_sites"] == 14
    assert report["signal"]["no_task_specific_contrast"] in (True, False)

    history = report["rank_history"]
    assert history[0]["step"] == 0
    assert sum(history[0]["ranks"].values()) == 16
    assert sum(history[0]["kept_at_last_cut"].values()) == 16
    assert history[-1]["step"] == 6
    assert sum(history[-1]["ranks"].values()) == 8
    assert sum(history[-1]["kept_at_last_cut"].values()) == 8
    kept_sums = [sum(entry["kept_at_last_cut"].values()) for entry in history]
    assert kept_sums == sorted(kept_sums, reverse=True)
    assert len(history) >= 4

    from lm_blaze import Blaze, discover
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    prompt, completion = first_token_row()
    ids = torch.tensor(prompt + completion[:-1]).unsqueeze(0)
    base = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32).eval()
    peft = PeftModel.from_pretrained(base, out / "adapter").eval()
    with torch.no_grad():
        peft_logits = peft(ids, use_cache=False).logits[0]
    fresh = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32).eval()
    head = fresh.get_output_embeddings()
    sites = {k: v for k, v in discover(fresh).items() if fresh.get_submodule(k) is not head}
    with Blaze(fresh, sites=sites, checkpoint=out / "state.safetensors") as engine:
        assert engine.version == 8
        with torch.no_grad():
            native_logits = fresh(ids, use_cache=False).logits[0]
    assert (native_logits - peft_logits).abs().max().item() < 1e-4
    adapter = load_file(out / "adapter/adapter_model.safetensors")
    assert len(adapter) == 2 * sum(1 for a in allocations if a["rank"])
    del peft, base


def test_profile_plan_reuse_and_pooling(tmp_path, tiny):
    if not PLAN.exists():
        pytest.skip("blaze-plan has not been built")
    cfg = config_file(tmp_path)
    lines = DATA.read_text().splitlines()
    sub_a = tmp_path / "subA.jsonl"
    sub_b = tmp_path / "subB.jsonl"
    sub_a.write_text("\n".join(lines[i] for i in [0, 1, 4, 5]) + "\n")
    sub_b.write_text("\n".join(lines[i] for i in [2, 3, 6, 7]) + "\n")
    for name, path in [("a", sub_a), ("b", sub_b)]:
        result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                     "--config", cfg, "--data", path, "--calibrate-only",
                     "--output", tmp_path / f"probe-{name}")
        assert result.returncode == 0, result.stderr
        assert "saved" in result.stdout
        assert "calibration measurements:" in result.stdout
    pooled = tmp_path / "pooled.json"
    result = run(PLAN, "--write-profile", pooled, cfg,
                 tmp_path / "probe-a/calibration.json",
                 tmp_path / "probe-b/calibration.json")
    assert result.returncode == 0, result.stderr
    profile = json.loads(pooled.read_text())
    assert all(m["target_calls"] == 4 and m["reference_calls"] == 4
               for m in profile["measurements"])
    again = run(PLAN, "--write-profile", pooled, cfg,
                tmp_path / "probe-a/calibration.json")
    assert again.returncode != 0
    assert "File exists" in again.stderr
    plan = run(PLAN, cfg, pooled)
    assert plan.returncode == 0, plan.stderr
    plan_json = json.loads(plan.stdout)
    assert plan_json["initial_rank_sum"] == 16
    assert plan_json["target_rank_sum"] == 8
    assert len(plan_json["selected"]) == 4

    live = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
               "--config", cfg, "--data", DATA, "--output", tmp_path / "live")
    assert live.returncode == 0, live.stderr
    reused = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                 "--config", cfg, "--data", DATA,
                 "--profile", tmp_path / "live/calibration.json",
                 "--output", tmp_path / "reused")
    assert reused.returncode == 0, reused.stderr
    assert (tmp_path / "live/report.json").read_bytes() == (
        tmp_path / "reused/report.json"
    ).read_bytes()
    assert (tmp_path / "live/state.safetensors").read_bytes() == (
        tmp_path / "reused/state.safetensors"
    ).read_bytes()


def test_identical_target_and_background_warns_no_signal(tmp_path, tiny):
    cfg = config_file(tmp_path)
    prompt, completion = first_token_row()
    data = tmp_path / "identical.jsonl"
    data.write_text(
        json.dumps({"domain": "cpp", "prompt": prompt, "completion": completion}) + "\n"
        + json.dumps({"domain": "reference", "prompt": prompt, "completion": completion})
        + "\n"
    )
    out = tmp_path / "run"
    result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                 "--config", cfg, "--data", data, "--output", out)
    assert result.returncode == 0, result.stderr
    assert "warning:" in result.stderr
    assert "no useful task-specific signal" in result.stderr
    assert "identical" in result.stderr
    assert "0/14 sites target RMS > background RMS" in result.stdout
    report = json.loads((out / "report.json").read_text())
    assert report["signal"]["no_task_specific_contrast"] is True
    assert "no useful task-specific signal" in report["signal"]["warning"]
    measured = [a for a in report["report"]["allocations"]
                if a["target_calls"] and a["reference_calls"]]
    assert measured
    assert all(a["target_rms"] == a["reference_rms"] for a in measured)

    probe = tmp_path / "probe"
    result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                 "--config", cfg, "--data", data, "--calibrate-only",
                 "--output", probe)
    assert result.returncode == 0, result.stderr
    assert "warning:" in result.stderr
    if PLAN.exists():
        plan = run(PLAN, cfg, probe / "calibration.json")
        assert plan.returncode == 0, plan.stderr
        assert "no useful task-specific signal" in plan.stderr
        assert json.loads(plan.stdout)["target_rank_sum"] == 8


def test_zero_target_gradient_reports_no_signal_cleanly(tmp_path, tiny):
    cfg = config_file(
        tmp_path, task="RL task for browser use", objective="rl", lr=0.008
    )
    data = tmp_path / "zero.jsonl"
    data.write_text(
        json.dumps({"domain": "browser", "prompt": [1, 2, 3], "completion": [10],
                    "allowed_ids": [10, 11, 12], "old_logp": [-0.5],
                    "advantage": 0.0}) + "\n"
        + json.dumps({"domain": "reference", "prompt": [4, 5, 6], "completion": [10],
                      "allowed_ids": [10, 11, 12], "old_logp": [-0.5],
                      "advantage": 1.0}) + "\n"
    )
    out = tmp_path / "run"
    result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                 "--config", cfg, "--data", data, "--probe-count", "1",
                 "--output", out)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "calibration found no useful task-specific signal" in result.stderr
    assert "no nonzero target gradients" in result.stderr
    assert (out / "calibration.json").is_file()
    assert not (out / "report.json").exists()

    probe = tmp_path / "probe"
    result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                 "--config", cfg, "--data", data, "--probe-count", "1",
                 "--calibrate-only", "--output", probe)
    assert result.returncode == 0, result.stderr
    assert "0/14 target-probed sites nonzero" in result.stdout
    assert "no positive task-specific contrast" in result.stderr
    if PLAN.exists():
        plan = run(PLAN, cfg, probe / "calibration.json")
        assert plan.returncode != 0
        assert "no nonzero target gradients" in plan.stderr


def test_deterministic_runs_and_documented_resume(tmp_path, tiny):
    cfg = config_file(tmp_path, steps=6, warmup=1, final_steps=1, interval=1)
    first = tmp_path / "first"
    second = tmp_path / "second"
    for out in [first, second]:
        result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                     "--config", cfg, "--data", DATA, "--output", out)
        assert result.returncode == 0, result.stderr
    for name in ["report.json", "state.safetensors",
                 "adapter/adapter_model.safetensors", "adapter/adapter_config.json"]:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name

    resumed = tmp_path / "resumed"
    result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                 "--resume", first / "state.safetensors", "--data", DATA,
                 "--output", resumed)
    assert result.returncode == 0, result.stderr
    assert "final ranks:" in result.stdout
    assert (resumed / "state.safetensors").read_bytes() == (
        first / "state.safetensors"
    ).read_bytes()
    assert (resumed / "adapter/adapter_model.safetensors").read_bytes() == (
        first / "adapter/adapter_model.safetensors"
    ).read_bytes()
    original = json.loads((first / "report.json").read_text())
    restored = json.loads((resumed / "report.json").read_text())
    assert restored["report"] == original["report"]
    assert restored["signal"] == original["signal"]

    again = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                "--resume", first / "state.safetensors", "--data", DATA,
                "--output", resumed)
    assert again.returncode == 2
    assert "output already contains an adapter" in again.stderr


def test_browser_rollout_train_and_evaluate(tmp_path, tiny):
    rollout = tmp_path / "browser.jsonl"
    result = run(sys.executable, ROLLOUT, "--model", tiny)
    assert result.returncode == 0, result.stderr
    rollout.write_text(result.stdout)
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(records) == 40
    assert {row["domain"] for row in records} == {"browser", "reference"}
    assert all(len(row["old_logp"]) == len(row["completion"]) for row in records)
    assert all(row["allowed_ids"] for row in records)

    cfg = config_file(
        tmp_path,
        name="browser.json",
        task="This RL task is related to Computer Use, focus on browser use tasks.",
        objective="rl",
        max_sites=8,
        initial_rank=8,
        budget=24,
        steps=8,
        warmup=2,
        interval=1,
        final_steps=2,
        lr=0.008,
    )
    out = tmp_path / "browser-run"
    result = run(sys.executable, TRAIN, "--model", tiny, "--device", "cpu",
                 "--config", cfg, "--data", rollout, "--accumulate", "4",
                 "--group-size", "4", "--output", out)
    assert result.returncode == 0, result.stderr
    assert "step=8 loss=" in result.stdout
    assert "final ranks:" in result.stdout
    report = json.loads((out / "report.json").read_text())
    assert report["config"]["objective"] == "rl"
    assert report["report"]["target_rank_sum"] == 24
    assert sum(a["rank"] for a in report["report"]["allocations"]) == 24
    assert report["rank_history"]

    evaluated = run(sys.executable, ROLLOUT, "--model", tiny,
                    "--evaluate", out / "adapter")
    assert evaluated.returncode == 0, evaluated.stderr
    assert "browser mean probability of correct choice" in evaluated.stdout
    assert "reference mean probability of correct choice" in evaluated.stdout
    assert "->" in evaluated.stdout


def test_rust_llama_rank_history_and_no_signal(tmp_path, tiny):
    if not LLAMA.exists():
        pytest.skip("blaze-llama has not been built")
    cfg = config_file(tmp_path, steps=6, warmup=1, final_steps=1, interval=1)
    out = tmp_path / "rust"
    result = run(LLAMA, "--model", tiny, "--config", cfg,
                 "--data", ROOT / "examples/smollm2/cpp.jsonl", "--output", out)
    assert result.returncode == 0, result.stderr
    assert "final ranks:" in result.stdout
    report = json.loads((out / "report.json").read_text())
    assert {"config", "report", "rank_history"} <= report.keys()
    history = report["rank_history"]
    assert history[0]["step"] == 0
    assert sum(history[0]["ranks"].values()) == 16
    assert sum(history[-1]["ranks"].values()) == 8
    assert all("kept_at_last_cut" in entry for entry in history)

    data = tmp_path / "zero.jsonl"
    data.write_text(
        json.dumps({"domain": "browser", "prompt": [1, 2, 3], "completion": [10],
                    "allowed_ids": [10, 11, 12], "old_logp": [-0.5],
                    "advantage": 0.0}) + "\n"
        + json.dumps({"domain": "reference", "prompt": [4, 5, 6], "completion": [10],
                      "allowed_ids": [10, 11, 12], "old_logp": [-0.5],
                      "advantage": 1.0}) + "\n"
    )
    rl_cfg = config_file(tmp_path, name="rl.json", task="browser use",
                         objective="rl", lr=0.008)
    failed = run(LLAMA, "--model", tiny, "--config", rl_cfg, "--data", data,
                 "--probe-count", "1", "--output", tmp_path / "rust-zero")
    assert failed.returncode == 1
    assert "Traceback" not in failed.stderr
    assert "calibration found no useful task-specific signal" in failed.stderr
    assert "no nonzero target gradients" in failed.stderr

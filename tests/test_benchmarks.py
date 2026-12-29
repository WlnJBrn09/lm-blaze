"""Regression tests for benchmarking, targeting comparisons and C++ evaluation."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from benchmark_metrics import (
    median,
    peak_memory_bytes,
    reset_peak_memory,
    speedup,
    sync_device,
    time_to_threshold,
    tokens_per_second,
)

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "python"
HAS_COMPILER = shutil.which("c++") is not None


def run_script(name, *arguments, timeout=120):
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    environment["PYTHONPATH"] = str(PYTHON)
    return subprocess.run(
        [sys.executable, str(PYTHON / name), *arguments],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def tiny_llama(path=None):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config)
    if path is not None:
        model.save_pretrained(path)
    return model


def test_benchmark_metrics_helpers():
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 3, 2]) == 2.5
    with pytest.raises(ValueError):
        median([])
    assert speedup(4.0, 2.0) == 2.0
    with pytest.raises(ValueError):
        speedup(1.0, 0.0)
    assert tokens_per_second(100, 2.0) == 50.0
    with pytest.raises(ValueError):
        tokens_per_second(100, 0.0)
    times = [0.0, 1.0, 2.0, 3.0]
    losses = [1.0, 0.8, 0.5, 0.3]
    assert time_to_threshold(times, losses, 0.65) == pytest.approx(1.5)
    assert time_to_threshold(times, losses, 1.0) == 0.0
    assert time_to_threshold(times, losses, 0.5) == pytest.approx(2.0)
    assert time_to_threshold(times, losses, 0.1) is None
    with pytest.raises(ValueError):
        time_to_threshold([0.0, 2.0, 1.0], [1.0, 0.5, 0.2], 0.3)
    with pytest.raises(ValueError):
        time_to_threshold([0.0], [1.0, 2.0], 0.5)
    cpu = torch.device("cpu")
    sync_device(cpu)
    reset_peak_memory(cpu)
    assert peak_memory_bytes(cpu) is None


def test_benchmark_cli_cpu_smoke_and_peak_memory_fields():
    result = run_script(
        "benchmark.py",
        "--tokens",
        "8",
        "--width",
        "16",
        "--rank",
        "2",
        "--steps",
        "2",
        "--trials",
        "2",
        "--warmup",
        "1",
        "--threads",
        "1",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["tokens"] == 8
    assert len(data["samples_us"]["blaze"]) == 2
    assert len(data["samples_us"]["torch"]) == 2
    assert data["blaze_us"] > 0 and data["torch_us"] > 0
    assert data["speedup"] == pytest.approx(data["torch_us"] / data["blaze_us"], rel=1e-2)
    assert data["tokens_per_second"]["blaze"] == pytest.approx(8 * 1e6 / data["blaze_us"], rel=1e-2)
    assert "peak_memory_bytes" in data and data["peak_memory_bytes"] is None
    assert data["peak_memory_median_bytes"] is None


def test_benchmark_model_cli_cpu_smoke(tmp_path):
    model_path = tmp_path / "tiny"
    tiny_llama(model_path)
    result = run_script(
        "benchmark_model.py",
        "--model",
        str(model_path),
        "--sites",
        "2",
        "--rank",
        "4",
        "--tokens",
        "8",
        "--steps",
        "1",
        "--warmup",
        "1",
        "--trials",
        "2",
        "--threads",
        "1",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["sites"] == 2
    assert len(data["samples_ms"]["blaze"]) == 2
    assert len(data["samples_ms"]["torch"]) == 2
    assert data["speedup"] == pytest.approx(
        data["medians_ms"]["torch"] / data["medians_ms"]["blaze"], rel=1e-3
    )
    assert data["tokens_per_step"] == 8
    assert data["tokens_per_second"]["blaze"] == pytest.approx(
        8 * 1e3 / data["medians_ms"]["blaze"], rel=1e-2
    )
    assert "peak_memory_bytes" in data and data["peak_memory_bytes"] is None
    assert data["peak_memory_median_bytes"] is None


def test_benchmark_model_replay_smoke(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    model_path = tmp_path / "tiny"
    tiny_llama(model_path)
    vocabulary = {"<unk>": 0, **{f"t{index}": index + 1 for index in range(31)}}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocabulary, unk_token="<unk>")),
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(model_path)
    rows = [
        {
            "domain": "browser",
            "prompt": [1, 2, 3, 4, 5, 6],
            "completion": [7],
            "allowed_ids": [7, 8, 9],
            "old_logp": [-0.5],
            "advantage": -0.2,
        },
        {
            "domain": "browser",
            "prompt": [1, 2, 3, 4, 5, 6],
            "completion": [8],
            "allowed_ids": [7, 8, 9],
            "old_logp": [-0.7],
            "advantage": 0.1,
        },
    ]
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    result = run_script(
        "benchmark_model.py",
        "--model",
        str(model_path),
        "--rollouts",
        str(rollouts),
        "--sites",
        "2",
        "--rank",
        "4",
        "--steps",
        "1",
        "--warmup",
        "1",
        "--trials",
        "1",
        "--accumulate",
        "1",
        "--threads",
        "1",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["tokens_per_step"] == 6
    assert set(data["medians_ms"]) == {"torch", "blaze", "torch_grouped", "blaze_grouped"}
    for key in data["medians_ms"]:
        assert len(data["samples_ms"][key]) == 1
        assert data["tokens_per_second"][key] == pytest.approx(
            6 * 1e3 / data["medians_ms"][key], rel=1e-2
        )
    assert data["grouped_speedup"] == pytest.approx(
        data["medians_ms"]["torch_grouped"] / data["medians_ms"]["blaze_grouped"], rel=1e-3
    )
    assert data["blaze_grouping_gain"] == pytest.approx(
        data["medians_ms"]["blaze"] / data["medians_ms"]["blaze_grouped"], rel=1e-3
    )
    assert data["peak_memory_bytes"] is None


def test_benchmark_scripts_reject_cuda_without_cuda():
    first = run_script(
        "benchmark.py",
        "--device",
        "cuda-bf16",
        "--tokens",
        "8",
        "--width",
        "16",
        "--steps",
        "1",
        "--trials",
        "1",
        "--warmup",
        "1",
    )
    assert first.returncode == 2
    assert "CUDA" in first.stderr
    second = run_script(
        "benchmark_model.py",
        "--model",
        "/nonexistent-model",
        "--device",
        "cuda-bf16",
        "--sites",
        "1",
        "--steps",
        "1",
        "--trials",
        "1",
        "--warmup",
        "1",
    )
    assert second.returncode == 2
    assert "CUDA" in second.stderr


def test_compare_targeting_includes_fixed_rank_lora_tiny(tmp_path):
    import compare_targeting

    model = tiny_llama()
    config = {
        "task": "toy task",
        "objective": "sft",
        "max_sites": 4,
        "initial_rank": 2,
        "budget": 4,
        "alpha": 2,
        "steps": 2,
        "warmup": 1,
        "final_steps": 0,
        "interval": 1,
        "lr": 0.01,
    }
    config_path = tmp_path / "task.json"
    config_path.write_text(json.dumps(config))

    def row(domain, prompt, completion):
        return {"domain": domain, "prompt": prompt, "completion": completion}

    training = [
        row("target", [1, 2, 3, 4], [5, 6]),
        row("target", [4, 3, 2, 1], [7, 8, 9]),
        row("target", [1, 5, 2, 6], [10, 11]),
        row("reference", [2, 4, 6, 8], [12, 13]),
        row("reference", [3, 5, 7, 9], [14, 15]),
    ]
    evaluation = [
        row("target", [10, 11, 12, 13], [0, 1]),
        row("target", [14, 15, 16, 17], [2, 3]),
        row("reference", [18, 19, 20, 21], [4, 5]),
    ]
    data_path, eval_path = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    data_path.write_text("\n".join(json.dumps(item) for item in training) + "\n")
    eval_path.write_text("\n".join(json.dumps(item) for item in evaluation) + "\n")

    class Tokenizer:
        def __len__(self):
            return 32

    args = SimpleNamespace(
        config=config_path,
        data=data_path,
        eval=eval_path,
        device="cpu",
        accumulate=1,
        model="toy",
        seeds=[7],
        rollouts=None,
    )
    result = compare_targeting.compare(model, Tokenizer(), args, "custom")
    assert tuple(result["means"]) == compare_targeting.METHODS
    assert result["target_rank_sum"] == 4
    assert set(result["stds"]) == set(compare_targeting.METHODS)
    assert set(result["parameter_summary"]) == set(compare_targeting.METHODS)
    assert result["budget_matching"]["fixed_rank_lora"] == {
        "sites": 4,
        "rank_per_site": 1,
        "rank_sum": 4,
        "requested_rank_sum": 4,
        "pruning": False,
        "alpha": 1.0,
        "scale": 1.0,
    }
    runs = {run["method"]: run for run in result["runs"]}
    assert set(runs) == set(compare_targeting.METHODS)
    contrastive = runs["contrastive"]
    fixed = runs["fixed_rank_lora"]
    assert list(fixed["ranks"]) == list(contrastive["ranks"])
    assert set(fixed["ranks"].values()) == {1}
    assert sum(fixed["ranks"].values()) == 4
    for method, run in runs.items():
        assert sum(run["ranks"].values()) == 4
        assert run["parameters"] > 0
        for metric in result["base"]:
            assert result["stds"][method][metric] == 0.0
        assert result["parameter_summary"][method]["runs"] == 1
    for metric in result["base"]:
        for method in compare_targeting.METHODS:
            assert result["means"][method][metric] == runs[method]["metrics"][metric]


def test_fixed_rank_plan_validation():
    import compare_targeting

    sites = {"a": (8, 16), "b": (16, 8)}
    cfg = {"budget": 3}
    fixed, rank, names = compare_targeting.fixed_rank_plan(cfg, ["a", "b"], sites)
    assert rank == 1
    assert names == ["a", "b"]
    assert fixed["initial_rank"] == 1
    assert fixed["alpha"] == 1.0
    assert fixed["budget"] == 2
    assert fixed["budget"] < cfg["budget"]
    fixed, rank, names = compare_targeting.fixed_rank_plan({"budget": 1}, ["a", "b"], sites)
    assert (rank, names, fixed["budget"]) == (1, ["a"], 1)
    narrow = {"a": (2, 8)}
    fixed, rank, names = compare_targeting.fixed_rank_plan({"budget": 5}, ["a"], narrow)
    assert rank == 2 and fixed["budget"] == 2
    with pytest.raises(ValueError, match="at least one"):
        compare_targeting.fixed_rank_plan({"budget": 1}, [], sites)
    with pytest.raises(ValueError, match="explicit"):
        compare_targeting.fixed_rank_plan({}, ["a"], sites)
    with pytest.raises(ValueError, match="positive"):
        compare_targeting.fixed_rank_plan({"budget": 0}, ["a"], sites)
    pool = {"a": (8, 16), "b": (16, 8), "c": (8, 16), "d": (16, 8)}
    first = compare_targeting.matched(["a", "b"], pool, 5)
    second = compare_targeting.matched(["a", "b"], pool, 5)
    assert first == second
    assert [pool[name] for name in first] == [pool["a"], pool["b"]]
    assert len(set(first)) == 2


def test_heldout_json_internal_consistency():
    heldout = json.loads((ROOT / "docs/heldout.json").read_text())
    for task in ("cpp", "browser"):
        result = heldout[task]
        assert result["target_rank_sum"] > 0
        assert {"contrastive", "matched_random", "target_only"} <= set(result["means"])
        for method, reported in result["means"].items():
            runs = [run for run in result["runs"] if run["method"] == method]
            assert len({run["seed"] for run in runs}) == len(runs)
            for run in runs:
                assert sum(run["ranks"].values()) == result["target_rank_sum"]
            for metric in result["base"]:
                values = [run["metrics"][metric] for run in runs]
                assert reported[metric] == pytest.approx(sum(values) / len(values))


@pytest.mark.skipif(not HAS_COMPILER, reason="no C++ compiler")
def test_cpp_eval_pass_fail_compile_error_and_timeout():
    from cpp_eval import evaluate_record

    passing = {
        "domain": "cpp",
        "preamble": "#include <cassert>\n",
        "prompt": "int square(int x) {",
        "completion": " return x * x; }",
        "tests": ["int main() { assert(square(3) == 9); assert(square(-2) == 4); }"],
    }
    result = evaluate_record(passing)
    assert result["status"] == "pass", result
    assert result["passed"] == 1 and result["failed"] == 0
    assert result["compile"]["ok"] is True

    failing = dict(passing, completion=" return x + x; }")
    result = evaluate_record(failing)
    assert result["status"] == "fail"
    assert result["passed"] == 0 and result["failed"] == 1
    assert result["tests"][0]["status"] == "fail"

    broken = dict(passing, completion=" return x * * 2; }")
    result = evaluate_record(broken)
    assert result["status"] == "compile_error"
    assert result["compile"]["ok"] is False
    assert result["compile"]["stderr"]

    hanging = {
        "domain": "cpp",
        "prompt": "int main() { volatile int x = 0; while (true) { x++; } }",
        "completion": "",
        "tests": [{"name": "hang"}],
    }
    start = time.monotonic()
    result = evaluate_record(hanging, run_timeout=0.2)
    assert time.monotonic() - start < 8.0
    assert result["status"] == "timeout", result
    assert result["tests"][0]["status"] == "timeout"


@pytest.mark.skipif(not HAS_COMPILER, reason="no C++ compiler")
def test_cpp_eval_program_cases_generations_and_skips(tmp_path):
    from cpp_eval import evaluate_dataset, evaluate_record

    program = {
        "domain": "cpp",
        "prompt": (
            "#include <iostream>\n"
            "int main() { int a, b; std::cin >> a >> b; std::cout << (a + b) << \"\\n\"; }"
        ),
        "completion": "",
        "tests": [
            {"name": "small", "input": "2 3\n", "expected_stdout": "5\n"},
            {"name": "large", "input": "10 20\n", "expected_stdout": "30\n"},
        ],
    }
    result = evaluate_record(program)
    assert result["status"] == "pass", result
    assert result["passed"] == 2 and result["total"] == 2
    wrong = dict(
        program,
        tests=[{"name": "wrong", "input": "2 3\n", "expected_stdout": "6\n"}],
    )
    result = evaluate_record(wrong)
    assert result["status"] == "fail"
    assert result["passed"] == 0 and result["failed"] == 1

    skipped = {"domain": "cpp", "prompt": "int add(", "completion": "int a);"}
    result = evaluate_record(skipped)
    assert result["status"] == "skipped"
    assert result["compile"] is None and result["total"] == 0

    square = {
        "domain": "cpp",
        "prompt": "int square(int x) {",
        "completion": " return x + x; }",
        "tests": ["int main() { return square(3) == 9 ? 0 : 1; }"],
    }
    data_path = tmp_path / "data.jsonl"
    generations_path = tmp_path / "generations.jsonl"
    data_path.write_text(json.dumps(square) + "\n" + json.dumps(skipped) + "\n")
    generations_path.write_text(
        json.dumps({"completion": " return x * x; }"})
        + "\n"
        + json.dumps({"completion": ""})
        + "\n"
    )
    summary = evaluate_dataset(data_path)
    assert summary["totals"]["fail"] == 1 and summary["totals"]["skipped"] == 1
    from cpp_eval import load_generations

    generations = load_generations(generations_path)
    summary = evaluate_dataset(data_path, generations=generations)
    assert summary["evaluated"] == 1
    assert summary["totals"]["pass"] == 1
    assert summary["totals"]["skipped"] == 1
    assert summary["passed_tests"] == 1 and summary["failed_tests"] == 0


@pytest.mark.skipif(not HAS_COMPILER, reason="no C++ compiler")
def test_cpp_eval_cli(tmp_path):
    record = {
        "domain": "cpp",
        "preamble": "#include <cassert>\n",
        "prompt": "int double_value(int x) {",
        "completion": " return x * 2; }",
        "tests": ["int main() { assert(double_value(4) == 8); }"],
    }
    data_path = tmp_path / "data.jsonl"
    output_path = tmp_path / "result.json"
    data_path.write_text(json.dumps(record) + "\n")
    result = run_script(
        "cpp_eval.py",
        "--data",
        str(data_path),
        "--output",
        str(output_path),
        "--compile-timeout",
        "10",
        "--run-timeout",
        "2",
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(output_path.read_text())
    assert summary["evaluated"] == 1
    assert summary["totals"]["pass"] == 1
    assert summary["passed_tests"] == 1 and summary["failed_tests"] == 0


def test_bundled_cpp_fixture_has_no_tests():
    from cpp_eval import evaluate_record

    rows = [
        json.loads(line)
        for line in (ROOT / "examples/eval/cpp.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 24
    assert all("tests" not in row and "reference" not in row for row in rows)
    assert evaluate_record(rows[0])["status"] == "skipped"

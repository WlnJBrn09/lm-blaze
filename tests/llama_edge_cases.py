"""Edge-case parity checks for the standalone Rust decoder trainer."""

import json
import struct
import subprocess
import time
from pathlib import Path

import pytest
import torch
import transformers as hf
from safetensors.torch import load_file, save_file
from lm_blaze import Blaze, discover
from train import backward_batch, encode

torch.set_num_threads(1)
BINARY = Path(__file__).resolve().parents[1] / "target/release/blaze-llama"
SPEC = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 53,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "rope_theta": 11000.0,
}
BASE_CONFIG = {
    "task": "C++",
    "objective": "sft",
    "max_sites": 6,
    "steps": 4,
    "warmup": 2,
    "interval": 1,
    "final_steps": 1,
    "budget": 10,
    "initial_rank": 3,
    "lr": 0.003,
}


def records(rl=False, count=4, prompt_len=4):
    rows = []
    for i in range(count):
        row = {
            "domain": "target" if i < count - 1 else "control",
            "prompt": [i, 8, 13, 2, 9, 11, 20, 21, 22][:prompt_len],
            "completion": [4, i, 5],
        }
        if rl:
            row.update(
                old_logp=[-1.7, -1.9, -1.8],
                allowed_ids=[0, 1, 2, 3, 4, 5],
                advantage=[0.25, -0.65, 1.25] if i % 2 else 0.8,
            )
        rows.append(row)
    return rows


def save_model(model, base):
    model.eval()
    model.save_pretrained(base, max_shard_size="8KB")
    model.float()


def run_native(tmp_path, base, rows, cfg, *, accumulate=1, extra=(), name="native"):
    data = tmp_path / "records.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    task = tmp_path / f"{name}.json"
    cfg = {**cfg, "model_key": str(base)}
    task.write_text(json.dumps(cfg))
    out = tmp_path / name
    command = [
        str(BINARY),
        "--model",
        str(base),
        "--data",
        str(data),
        "--config",
        str(task),
        "--output",
        str(out),
        "--accumulate",
        str(accumulate),
        *extra,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    return result, out, cfg


def check_parity(tmp_path, model, base, rows, cfg, *, accumulate=1, extra=(), name="native"):
    result, out, cfg = run_native(
        tmp_path, base, rows, cfg, accumulate=accumulate, extra=extra, name=name
    )
    assert result.returncode == 0, result.stderr
    actual = json.loads((out / "report.json").read_text())["report"]["allocations"]
    sites = {k: v for k, v in discover(model).items() if k != "lm_head"}
    rl = cfg["objective"] == "rl"
    encoded = [encode(row, range(64), rl) for row in rows]
    with Blaze(model, sites=sites, **cfg) as b:
        for row in encoded:
            with b.probe(row["domain"]):
                backward_batch(model, row, "cpu", native=b, probe=True)
        b.select()
        targets = [row for row, raw in zip(encoded, rows) if raw["domain"] == "target"]
        for step in range(cfg["steps"]):
            first = (step * accumulate) % len(targets)
            for j in range(accumulate):
                backward_batch(
                    model,
                    targets[(first + j) % len(targets)],
                    "cpu",
                    native=b,
                    accumulate=accumulate,
                )
            b.step()
        expected = b.info()["report"]["allocations"]
        save = tmp_path / f"{name}_torch"
        b.save(save)
    for site, a, e in zip(sites, actual, expected, strict=True):
        assert a["rank"] == e["rank"], site
        assert a["target_rms"] == pytest.approx(e["target_rms"], rel=1e-4, abs=1e-9), site
        assert a["reference_rms"] == pytest.approx(
            e["reference_rms"], rel=1e-4, abs=1e-9
        ), site
    gold = load_file(str(save))
    rust = load_file(str(out / "state.safetensors"))
    assert gold.keys() == rust.keys()
    for key in gold:
        torch.testing.assert_close(rust[key], gold[key], atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("max_window_layers", [28, 0])
def test_qwen2_layer_types_uniform_full_and_sliding(tmp_path, max_window_layers):
    torch.manual_seed(42)
    model = hf.Qwen2ForCausalLM(
        hf.Qwen2Config(
            **SPEC,
            use_sliding_window=True,
            sliding_window=3,
            max_window_layers=max_window_layers,
        )
    )
    base = tmp_path / "decoder"
    save_model(model, base)
    rows = records(prompt_len=9)
    cfg = {**BASE_CONFIG, "steps": 3, "warmup": 1, "final_steps": 1, "budget": 8}
    check_parity(tmp_path, model, base, rows, cfg, name="qwen_layer")


def test_qwen2_mixed_layer_types_still_rejected(tmp_path):
    torch.manual_seed(42)
    model = hf.Qwen2ForCausalLM(
        hf.Qwen2Config(**SPEC, use_sliding_window=True, sliding_window=3, max_window_layers=1)
    )
    base = tmp_path / "decoder"
    save_model(model, base)
    result, _, _ = run_native(tmp_path, base, records(), BASE_CONFIG)
    assert result.returncode != 0
    assert "mixed attention windows" in result.stderr


def test_rope_scaling_default_accepted_and_scaled_rejected(tmp_path):
    torch.manual_seed(42)
    model = hf.LlamaForCausalLM(
        hf.LlamaConfig(**SPEC, tie_word_embeddings=True, rope_scaling={"rope_type": "default"})
    )
    base = tmp_path / "default"
    save_model(model, base)
    rows = records()
    check_parity(tmp_path, model, base, rows, BASE_CONFIG, name="default_rope")

    scaled = hf.LlamaForCausalLM(
        hf.LlamaConfig(
            **SPEC, tie_word_embeddings=True, rope_scaling={"rope_type": "linear", "factor": 2.0}
        )
    )
    base2 = tmp_path / "scaled"
    save_model(scaled, base2)
    result, _, _ = run_native(tmp_path, base2, rows, BASE_CONFIG, name="scaled")
    assert result.returncode != 0
    assert "default split-half RoPE" in result.stderr


def test_sharded_weights_without_index(tmp_path):
    torch.manual_seed(42)
    model = hf.LlamaForCausalLM(hf.LlamaConfig(**SPEC, tie_word_embeddings=True)).bfloat16()
    base = tmp_path / "decoder"
    model.eval()
    model.save_pretrained(base, max_shard_size="6KB")
    model.float()
    index = base / "model.safetensors.index.json"
    assert index.exists()
    index.unlink()
    assert len(list(base.glob("model-*.safetensors"))) >= 2
    assert not (base / "model.safetensors").exists()
    rows = records()
    check_parity(tmp_path, model, base, rows, BASE_CONFIG, name="shards")


def test_edge_architecture_fields_parity(tmp_path):
    cases = [
        (
            "llama",
            dict(
                head_dim=16,
                attention_bias=True,
                mlp_bias=True,
                tie_word_embeddings=False,
                rms_norm_eps=1e-5,
                rope_theta=500000.0,
                hidden_act="silu",
            ),
            True,
        ),
        (
            "mistral",
            dict(head_dim=16, sliding_window=4, tie_word_embeddings=False),
            True,
        ),
        (
            "qwen2",
            dict(head_dim=12, tie_word_embeddings=True, use_sliding_window=False),
            False,
        ),
    ]
    for i, (kind, overrides, half) in enumerate(cases):
        torch.manual_seed(42 + i)
        config = {**SPEC, **overrides}
        if kind == "llama":
            model = hf.LlamaForCausalLM(hf.LlamaConfig(**config))
        elif kind == "mistral":
            model = hf.MistralForCausalLM(hf.MistralConfig(**config))
        else:
            model = hf.Qwen2ForCausalLM(hf.Qwen2Config(**config))
        if kind == "llama":
            model.bfloat16()
        elif half:
            model.half()
        base = tmp_path / kind
        save_model(model, base)
        rows = records(prompt_len=9 if kind == "mistral" else 4)
        if kind == "mistral":
            rows[1]["prompt"] = rows[0]["prompt"]
            rows[1]["completion"] = [4, 0, 3]
        else:
            rows[1]["prompt"] = rows[0]["prompt"]
            rows[1]["completion"] = [4, 0, 3]
        check_parity(tmp_path, model, base, rows, BASE_CONFIG, name=kind)


def test_calibrate_only_and_profile_reuse(tmp_path):
    torch.manual_seed(42)
    model = hf.LlamaForCausalLM(hf.LlamaConfig(**SPEC, tie_word_embeddings=True))
    base = tmp_path / "decoder"
    save_model(model, base)
    rows = records()
    cfg = {**BASE_CONFIG, "steps": 3, "warmup": 1, "final_steps": 1, "budget": 8}
    result, out, cfg = run_native(
        tmp_path, base, rows, cfg, extra=("--calibrate-only",), name="probe_only"
    )
    assert result.returncode == 0, result.stderr
    calibration = out / "calibration.json"
    assert calibration.exists()
    assert not (out / "adapter").exists()
    assert not (out / "state.safetensors").exists()
    assert not (out / "report.json").exists()
    data = tmp_path / "records.jsonl"
    result = subprocess.run(
        [
            str(BINARY),
            "--model",
            str(base),
            "--data",
            str(data),
            "--config",
            str(tmp_path / "probe_only.json"),
            "--output",
            str(tmp_path / "from_profile"),
            "--profile",
            str(calibration),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    reused = load_file(str(tmp_path / "from_profile" / "state.safetensors"))
    profile = json.loads(calibration.read_text())
    sites = {k: v for k, v in discover(model).items() if k != "lm_head"}
    with Blaze(model, sites=sites, **cfg) as b:
        b.select(profile)
        encoded = [encode(row, range(64), False) for row in rows]
        targets = [row for row, raw in zip(encoded, rows) if raw["domain"] == "target"]
        for step in range(cfg["steps"]):
            first = (step * 1) % len(targets)
            backward_batch(model, targets[first % len(targets)], "cpu", native=b, accumulate=1)
            b.step()
        reference = tmp_path / "profile_torch"
        b.save(reference)
    gold = load_file(str(reference))
    assert gold.keys() == reused.keys()
    for key in gold:
        torch.testing.assert_close(reused[key], gold[key], atol=2e-5, rtol=2e-4)

    # Calibration without target rows is still allowed to report zero signal.
    only_refs = [row for row in rows if row["domain"] != "target"]
    result, out, _ = run_native(
        tmp_path,
        base,
        only_refs,
        cfg,
        extra=("--calibrate-only",),
        name="references_only",
    )
    assert result.returncode == 0, result.stderr
    profile = json.loads((out / "calibration.json").read_text())
    assert all(m["target_calls"] == 0 for m in profile["measurements"])


def test_group_replays_rl_accumulate_wraps_and_shares(tmp_path):
    torch.manual_seed(42)
    model = hf.LlamaForCausalLM(hf.LlamaConfig(**SPEC, tie_word_embeddings=True))
    base = tmp_path / "decoder"
    save_model(model, base)
    prompt = [1, 8, 13, 2]
    menu = [0, 1, 2, 3, 4, 5, 8]
    rows = [
        {
            "domain": "target",
            "prompt": prompt,
            "completion": [4, 1],
            "allowed_ids": menu,
            "old_logp": [-1.5, -1.2],
            "advantage": [0.5, -0.25],
        },
        {
            "domain": "target",
            "prompt": prompt,
            "completion": [4, 2],
            "allowed_ids": list(reversed(menu)),
            "old_logp": [-1.3, -2.0],
            "advantage": 0.8,
        },
        {
            "domain": "target",
            "prompt": prompt,
            "completion": [4, 3],
            "allowed_ids": menu,
            "old_logp": [-1.4, -1.9],
            "advantage": [0.3, -0.7],
        },
        {
            "domain": "control",
            "prompt": [9, 8, 7, 6],
            "completion": [10, 11],
            "allowed_ids": [9, 10, 11, 12],
            "old_logp": [-1.1, -1.6],
            "advantage": 0.4,
        },
    ]
    cfg = {
        "task": "my-task",
        "domain": "target",
        "objective": "rl",
        "max_sites": 4,
        "steps": 4,
        "warmup": 2,
        "interval": 1,
        "final_steps": 1,
        "budget": 5,
        "initial_rank": 3,
        "lr": 0.003,
    }
    check_parity(
        tmp_path,
        model,
        base,
        rows,
        cfg,
        accumulate=4,
        extra=("--group-replays",),
        name="rl_group",
    )


def test_eval_nonmutation_and_peft_export(tmp_path):
    from peft import PeftModel

    torch.manual_seed(7)
    model = hf.LlamaForCausalLM(hf.LlamaConfig(**SPEC, tie_word_embeddings=False))
    base = tmp_path / "base"
    model.eval()
    model.save_pretrained(base)
    train = [
        {
            "domain": "target" if i < 4 else "other",
            "prompt": [i, 8, 13, 2, 9],
            "completion": [4, i, 5],
        }
        for i in range(6)
    ]
    held = [
        {"domain": "target", "prompt": [7, 1, 2, 3], "completion": [9, 10, 11]},
        {"domain": "other", "prompt": [5, 6, 7, 8], "completion": [12, 13]},
    ]
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in train))
    held_path = tmp_path / "held.jsonl"
    held_path.write_text("".join(json.dumps(row) + "\n" for row in held))
    cfg = {
        "task": "C++",
        "objective": "sft",
        "max_sites": 4,
        "steps": 6,
        "warmup": 2,
        "interval": 1,
        "final_steps": 2,
        "budget": 5,
        "initial_rank": 3,
        "alpha": 4.0,
        "lr": 0.003,
        "seed": 42,
        "model_key": str(base),
    }
    task = tmp_path / "task.json"
    task.write_text(json.dumps(cfg))
    outputs = {}
    for name, extra in (("with_eval", ("--eval", str(held_path))), ("plain", ())):
        out = tmp_path / name
        result = subprocess.run(
            [
                str(BINARY),
                "--model",
                str(base),
                "--data",
                str(data),
                "--config",
                str(task),
                "--output",
                str(out),
                *extra,
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        outputs[name] = (out, result.stdout)
    with_eval, stdout = outputs["with_eval"]
    plain, _ = outputs["plain"]
    rank_state = load_file(str(plain / "state.safetensors"))
    eval_state = load_file(str(with_eval / "state.safetensors"))
    assert rank_state.keys() == eval_state.keys()
    for key in rank_state:
        assert torch.equal(rank_state[key], eval_state[key])
    report = json.loads((with_eval / "report.json").read_text())
    ranks = [a["rank"] for a in report["report"]["allocations"]]
    assert sorted(r for r in ranks if r) == [1, 2, 2]

    def hf_eval(net):
        out = {}
        with torch.no_grad():
            for row in held:
                ids = torch.tensor(row["prompt"] + row["completion"])
                logits = net(input_ids=ids[:-1].unsqueeze(0)).logits[
                    0, len(row["prompt"]) - 1 :
                ]
                loss = torch.nn.functional.cross_entropy(
                    logits.float(), torch.tensor(row["completion"])
                ).item()
                out.setdefault(row["domain"], []).append(loss)
        return {k: sum(v) / len(v) for k, v in out.items()}

    def rust_eval(step):
        found = {}
        for line in stdout.splitlines():
            if not line.startswith(f"eval step={step} "):
                continue
            parts = dict(token.split("=", 1) for token in line.split()[1:])
            found[parts["domain"]] = float(parts["loss"])
        return found

    before = hf_eval(model)
    for domain, loss in rust_eval(0).items():
        assert loss == pytest.approx(before[domain], abs=2e-5, rel=1e-5)
    restored = hf.LlamaForCausalLM.from_pretrained(base).eval()
    peft = PeftModel.from_pretrained(restored, str(with_eval / "adapter")).eval()
    after = hf_eval(peft)
    for domain, loss in rust_eval(6).items():
        assert loss == pytest.approx(after[domain], abs=2e-5, rel=1e-5)

    # A finished checkpoint can be reloaded for evaluation and export without retraining.
    resumed = tmp_path / "resumed"
    result = subprocess.run(
        [
            str(BINARY),
            "--model",
            str(base),
            "--data",
            str(data),
            "--resume",
            str(with_eval / "state.safetensors"),
            "--output",
            str(resumed),
            "--eval",
            str(held_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    resumed_state = load_file(str(resumed / "state.safetensors"))
    for key in eval_state:
        assert torch.equal(resumed_state[key], eval_state[key])


def checkpoint_step(data):
    length = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + length])
    metadata = header.get("__metadata__", header.get("metadata", {}))
    config, report = json.loads(metadata["blaze.v2"])
    return report["step"]


def test_resume_midrun_matches_uninterrupted(tmp_path):
    torch.manual_seed(5)
    model = hf.LlamaForCausalLM(hf.LlamaConfig(**SPEC, tie_word_embeddings=True))
    base = tmp_path / "decoder"
    save_model(model, base)
    rows = [
        {
            "domain": "target" if i < 80 else "control",
            "prompt": [i % 7, 8, 13, 2, 9, 11],
            "completion": [4, i % 10, 5],
        }
        for i in range(100)
    ]
    data = tmp_path / "records.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg = {
        "task": "C++",
        "objective": "sft",
        "max_sites": 8,
        "steps": 30,
        "warmup": 8,
        "interval": 4,
        "final_steps": 4,
        "budget": 12,
        "initial_rank": 4,
        "lr": 0.003,
        "seed": 42,
        "model_key": str(base),
    }
    task = tmp_path / "task.json"
    task.write_text(json.dumps(cfg))
    common = [
        str(BINARY),
        "--model",
        str(base),
        "--data",
        str(data),
        "--accumulate",
        "60",
    ]
    full = tmp_path / "full"
    result = subprocess.run(
        [*common, "--config", str(task), "--output", str(full), "--save-every", "10"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    full_steps = {
        line.split()[0]: line.split("loss=")[1].split()[0]
        for line in result.stdout.splitlines()
        if line.startswith("step=")
    }

    interrupted = tmp_path / "interrupted"
    proc = subprocess.Popen(
        [*common, "--config", str(task), "--output", str(interrupted), "--save-every", "10"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    mid = tmp_path / "mid.safetensors"
    state = interrupted / "state.safetensors"
    captured = False
    deadline = time.time() + 30
    try:
        while time.time() < deadline:
            if state.exists():
                try:
                    data_bytes = state.read_bytes()
                    if len(data_bytes) > 8 and checkpoint_step(data_bytes) == 10:
                        mid.write_bytes(data_bytes)
                        captured = True
                        break
                except FileNotFoundError:
                    pass
            if proc.poll() is not None:
                break
            time.sleep(0.0002)
    finally:
        proc.kill()
        proc.wait()
    assert captured, "failed to capture mid-run state at step 10"
    resumed = tmp_path / "resumed"
    result = subprocess.run(
        [
            *common,
            "--resume",
            str(mid),
            "--output",
            str(resumed),
            "--save-every",
            "10",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    resumed_steps = {
        line.split()[0]: line.split("loss=")[1].split()[0]
        for line in result.stdout.splitlines()
        if line.startswith("step=")
    }
    for step in range(11, 31):
        assert resumed_steps[f"step={step}"] == full_steps[f"step={step}"], step
    gold = load_file(str(full / "state.safetensors"))
    rust = load_file(str(resumed / "state.safetensors"))
    assert gold.keys() == rust.keys()
    for key in gold:
        assert torch.equal(gold[key], rust[key]), key
    full_report = json.loads((full / "report.json").read_text())
    resumed_report = json.loads((resumed / "report.json").read_text())
    full_history = full_report.pop("rank_history")
    resumed_history = resumed_report.pop("rank_history")
    assert full_report == resumed_report
    assert resumed_history[0]["step"] == 10
    assert full_history[-1]["ranks"] == resumed_history[-1]["ranks"]
    assert full_history[-1]["kept_at_last_cut"] == resumed_history[-1]["kept_at_last_cut"]


@pytest.mark.parametrize(
    "case",
    ["extra", "nonfinite_bf16", "f64", "wrong_shape", "duplicate_shard"],
)
def test_loader_rejects_bad_safetensors(tmp_path, case):
    torch.manual_seed(42)
    model = hf.LlamaForCausalLM(hf.LlamaConfig(**SPEC, tie_word_embeddings=True)).eval()
    base = tmp_path / "decoder"
    model.save_pretrained(base)
    weights = load_file(str(base / "model.safetensors"))
    if case == "extra":
        weights["extra.weight"] = torch.zeros(2)
        save_file(weights, str(base / "model.safetensors"))
        expected = "unexpected tensor extra.weight"
    elif case == "nonfinite_bf16":
        bad = weights["model.embed_tokens.weight"].to(torch.bfloat16)
        bad[0, 0] = float("nan")
        weights["model.embed_tokens.weight"] = bad
        save_file(weights, str(base / "model.safetensors"))
        expected = "nonfinite weight"
    elif case == "f64":
        weights["model.embed_tokens.weight"] = weights["model.embed_tokens.weight"].double()
        save_file(weights, str(base / "model.safetensors"))
        expected = "unsupported F64 weight"
    elif case == "wrong_shape":
        weights["model.layers.0.self_attn.q_proj.weight"] = torch.zeros(4, 4)
        save_file(weights, str(base / "model.safetensors"))
        expected = "shape"
    else:
        (base / "model.safetensors").unlink()
        shards = sorted(weights)
        first = {key: weights[key] for key in shards[: len(shards) // 2]}
        second = {key: weights[key] for key in shards[len(shards) // 2 :]}
        duplicate = next(iter(first))
        second[duplicate] = first[duplicate]
        shard_a, shard_b = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
        save_file(first, str(base / shard_a))
        save_file(second, str(base / shard_b))
        weight_map = {key: shard_a for key in first}
        weight_map.update({key: shard_b for key in second})
        (base / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map})
        )
        expected = "duplicate weight across shards"
    result, _, _ = run_native(tmp_path, base, records(), BASE_CONFIG)
    assert result.returncode != 0
    assert expected in result.stderr

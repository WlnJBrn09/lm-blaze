"""Parity checks for the optional Rust decoder. Run with make test-llama."""

import json
import subprocess
from pathlib import Path

import pytest
import torch
import transformers as hf
from lm_blaze import Blaze, discover
from safetensors.torch import load_file
from train import backward_batch, encode

torch.set_num_threads(1)
BINARY = Path(__file__).resolve().parents[1] / "target/release/blaze-llama"


@pytest.mark.parametrize("kind", ["llama", "mistral", "qwen2"])
@pytest.mark.parametrize("rl", [False, True])
def test_decoder_parity(kind, rl, tmp_path):
    torch.manual_seed(42)
    spec = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 53,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "rope_theta": 11000.0,
    }
    if kind == "llama":
        model = hf.LlamaForCausalLM(hf.LlamaConfig(**spec, tie_word_embeddings=True))
        model.bfloat16()
    elif kind == "mistral":
        model = hf.MistralForCausalLM(hf.MistralConfig(**spec, sliding_window=3))
        model.half()
    else:
        model = hf.Qwen2ForCausalLM(hf.Qwen2Config(**spec))
    model.eval()
    base = tmp_path / "decoder"
    model.save_pretrained(base, max_shard_size="16KB" if kind == "qwen2" else "1GB")
    model.float()
    cfg = {
        "task": "browser" if rl else "C++",
        "objective": "rl" if rl else "sft",
        "max_sites": 14,
        "steps": 4,
        "warmup": 2,
        "interval": 1,
        "final_steps": 1,
        "budget": 24,
        "initial_rank": 4,
        "lr": 0.003,
        "model_key": str(base),
    }
    records = []
    for i in range(4):
        row = {
            "domain": "target" if i < 3 else "control",
            "prompt": [i, 8, 13, 2, 9, 11],
            "completion": [4, i, 5],
        }
        if rl:
            row.update(
                old_logp=[-1.7, -1.9, -1.8],
                allowed_ids=[0, 1, 2, 3, 4, 5],
                advantage=[0.25, -0.65, 1.25] if i % 2 else 1.0,
            )
        if i == 1:
            row["prompt"] = records[0]["prompt"]
            row["completion"] = [4, 0, 3]
        records.append(row)
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    config = tmp_path / "task.json"
    config.write_text(json.dumps(cfg))
    out = tmp_path / "native"
    command = [
        BINARY,
        "--model",
        base,
        "--data",
        path,
        "--config",
        config,
        "--output",
        out,
        "--group-replays",
        "--accumulate",
        "2",
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    actual = json.loads((out / "report.json").read_text())["report"]["allocations"]
    sites = {k: v for k, v in discover(model).items() if k != "lm_head"}
    rows = [encode(r, range(64), rl) for r in records]
    with Blaze(model, sites=sites, **cfg) as b:
        for row in rows:
            with b.probe(row["domain"]):
                backward_batch(model, row, "cpu", native=b, probe=True)
        b.select()
        for step in range(4):
            for j in range(2):
                backward_batch(model, rows[(2 * step + j) % 3], "cpu", native=b, accumulate=2)
            b.step()
        expected = b.info()["report"]["allocations"]
        b.save(tmp_path / "torch")
    for name, a, e in zip(sites, actual, expected, strict=True):
        assert a["target_rms"] == pytest.approx(e["target_rms"], rel=1e-4, abs=1e-9), name
        assert a["reference_rms"] == pytest.approx(e["reference_rms"], rel=1e-4, abs=1e-9), name
        assert a["rank"] == e["rank"], name
    gold = load_file(tmp_path / "torch")
    rust = load_file(out / "state.safetensors")
    assert gold.keys() == rust.keys()
    for name in gold:
        torch.testing.assert_close(rust[name], gold[name], atol=2e-5, rtol=2e-4)
    # A finished native state must load on the Python side without any relabeling.
    with Blaze(model, sites=sites, checkpoint=out / "state.safetensors") as b:
        assert b.version == 4

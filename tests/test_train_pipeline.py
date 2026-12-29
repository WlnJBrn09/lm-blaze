"""Regression tests for tokenization, validation, batching and CLI data checks."""

import hashlib
import json
import sys

import pytest
import torch

import train
from train import _batches, encode, index_rows


class FakeTokenizer:
    def __len__(self):
        return 64

    def encode(self, text, add_special_tokens=False):
        return [1 + (ord(c) % 60) for c in text]


class FakeEngine:
    def __init__(self, rl=False, target="cpp"):
        self.config = {"objective": "rl" if rl else "sft"}
        self.target = target

    def is_target(self, label):
        return label.lower() in ("target", self.target)


def test_encode_explicit_ids_and_mask_boundaries():
    row = {"domain": "cpp", "prompt": [10, 11], "completion": [20, 21, 22]}
    item = encode(row, FakeTokenizer(), False)
    assert item["ids"].tolist() == [10, 11, 20, 21, 22]
    assert item["start"] == 2
    assert torch.equal(item["ids"][item["start"] :], torch.tensor([20, 21, 22]))


@pytest.mark.parametrize("field", ["old_logp", "advantage", "allowed_ids"])
def test_encode_rejects_policy_fields_for_sft(field):
    row = {"domain": "cpp", "prompt": [1, 2], "completion": [3]}
    row[field] = [-0.5] if field == "old_logp" else (1.0 if field == "advantage" else [3, 4])
    with pytest.raises(ValueError, match="unexpected policy fields for SFT"):
        encode(row, FakeTokenizer(), False)


def test_encode_rl_validation_messages():
    base = {"domain": "browser", "prompt": [1, 2], "completion": [3]}
    with pytest.raises(ValueError, match="old_logp"):
        encode(dict(base, advantage=1.0), FakeTokenizer(), True)
    with pytest.raises(ValueError, match="advantage"):
        encode(dict(base, old_logp=[-0.5]), FakeTokenizer(), True)
    with pytest.raises(ValueError, match="allowed_ids"):
        encode(
            dict(base, old_logp=[-0.5], advantage=1.0, allowed_ids="some text"),
            FakeTokenizer(),
            True,
        )
    with pytest.raises(ValueError, match="allowed_ids"):
        encode(
            dict(base, old_logp=[-0.5], advantage=1.0, allowed_ids=[3, 3]),
            FakeTokenizer(),
            True,
        )
    with pytest.raises(ValueError, match="old_logp"):
        encode(dict(base, old_logp=[0.5], advantage=1.0), FakeTokenizer(), True)


def test_encode_missing_and_invalid_fields():
    tok = FakeTokenizer()
    with pytest.raises(ValueError, match="prompt"):
        encode({"domain": "cpp", "completion": [3]}, tok, False)
    with pytest.raises(ValueError, match="completion"):
        encode({"domain": "cpp", "prompt": [1, 2]}, tok, False)
    with pytest.raises(ValueError, match="completion"):
        encode({"domain": "cpp", "prompt": [1, 2], "completion": []}, tok, False)
    with pytest.raises(ValueError, match="domain"):
        encode({"prompt": [1, 2], "completion": [3]}, tok, False)
    with pytest.raises(ValueError, match="prompt"):
        encode({"domain": "cpp", "prompt": [1, 2.0], "completion": [3]}, tok, False)
    with pytest.raises(ValueError, match="prompt"):
        encode({"domain": "cpp", "prompt": [1, 64], "completion": [3]}, tok, False)


def test_index_rows_lines_digest_and_validation(tmp_path):
    data = tmp_path / "data.jsonl"
    lines = [
        "\n",
        '{"domain": "cpp", "prompt": [1, 2], "completion": [3]}\n',
        "   \n",
        '{"domain": "reference", "prompt": [2, 3], "completion": [4]}\n',
    ]
    data.write_text("".join(lines))
    engine = FakeEngine()
    line_map = {}
    digest = hashlib.sha256()
    with data.open("rb") as source:
        targets, refs = index_rows(source, engine, FakeTokenizer(), line_map, digest)
    assert len(targets) == 1 and len(refs) == 1
    assert digest.digest() == hashlib.sha256(data.read_bytes()).digest()
    assert set(line_map.values()) == {2, 4}
    assert line_map[targets[0]] == 2 and line_map[refs[0]] == 4

    bad_cases = [
        ('[1, 2]\n', "expected a JSON object"),
        ('{"domain": "cpp", "completion": [3]}\n', "prompt"),
        ('{"domain": "cpp", "prompt": [1], "completion": []}\n', "completion"),
        ('{"domain": "cpp", "prompt": [1], "completion": [2], "old_logp": [-1]}\n',
         "unexpected policy fields for SFT"),
    ]
    for text, message in bad_cases:
        path = tmp_path / "bad.jsonl"
        path.write_text("\n" + text)
        with pytest.raises(ValueError, match=f"line 2:.*{message}"):
            with path.open("rb") as source:
                index_rows(source, engine, FakeTokenizer())
    rl_path = tmp_path / "bad_rl.jsonl"
    rl_path.write_text('{"domain": "browser", "prompt": [1], "completion": [2], "advantage": 1}\n')
    with pytest.raises(ValueError, match="line 1:.*old_logp"):
        with rl_path.open("rb") as source:
            index_rows(source, FakeEngine(True), FakeTokenizer())
    rl_path.write_text(
        '{"domain": "browser", "prompt": [1], "completion": [2], "old_logp": [-1], '
        '"advantage": 1, "allowed_ids": "text"}\n'
    )
    with pytest.raises(ValueError, match="line 1:.*allowed_ids"):
        with rl_path.open("rb") as source:
            index_rows(source, FakeEngine(True), FakeTokenizer())


def test_batches_group_equal_shapes_across_local_window():
    def row(prefix_len, completion_len, tag):
        return {
            "ids": torch.arange(prefix_len + completion_len),
            "start": prefix_len,
            "tag": tag,
        }

    rows = [
        row(2, 1, "a1"),
        row(3, 2, "b1"),
        row(2, 1, "a2"),
        row(3, 2, "b2"),
        row(3, 2, "b3"),
    ]
    batches = list(_batches(iter(rows), 2))
    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert [[r["tag"] for r in batch] for batch in batches] == [
        ["a1", "a2"],
        ["b1", "b2"],
        ["b3"],
    ]
    assert all(len({(len(r["ids"]), r["start"]) for r in batch}) == 1 for batch in batches)


def _tiny_model_dir(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    vocab = {f"t{i}": i for i in range(64)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="t0").save_pretrained(model_dir)
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    LlamaForCausalLM(cfg).save_pretrained(model_dir)
    config = tmp_path / "task.json"
    config.write_text(
        json.dumps(
            {
                "task": "This SFT task is for C++ programming.",
                "objective": "sft",
                "max_sites": 2,
                "initial_rank": 2,
                "budget": 2,
                "alpha": 2,
                "steps": 2,
                "warmup": 0,
                "interval": 1,
                "final_steps": 0,
                "lr": 0.003,
            }
        )
    )
    return model_dir, config


def test_cli_rejects_empty_dataset_and_policy_fields(tmp_path, monkeypatch, capsys):
    model_dir, config = _tiny_model_dir(tmp_path)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    argv = [
        "train.py",
        "--model",
        str(model_dir),
        "--device",
        "cpu",
        "--config",
        str(config),
        "--data",
        str(empty),
        "--output",
        str(tmp_path / "empty_out"),
        "--calibrate-only",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        train.main()
    assert error.value.code == 2
    assert "no records" in capsys.readouterr().err

    policy = tmp_path / "policy.jsonl"
    policy.write_text(
        json.dumps(
            {
                "domain": "cpp",
                "prompt": [1, 2],
                "completion": [3],
                "allowed_ids": [3, 4],
                "old_logp": [-0.5],
                "advantage": 1.0,
            }
        )
        + "\n"
    )
    argv[argv.index(str(empty))] = str(policy)
    monkeypatch.setattr(sys, "argv", argv[:-1])
    with pytest.raises(ValueError, match="line 1: unexpected policy fields for SFT"):
        train.main()


def test_cli_seed_override(tmp_path, monkeypatch):
    model_dir, config = _tiny_model_dir(tmp_path)
    data = tmp_path / "data.jsonl"
    rows = [
        {"domain": "cpp", "prompt": [i, i + 10], "completion": [i + 20]}
        for i in range(1, 9)
    ]
    rows += [
        {"domain": "reference", "prompt": [i, i + 30], "completion": [i + 40]}
        for i in range(1, 5)
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    results = []
    for index, seed in enumerate([3, 3, 4]):
        out = tmp_path / f"out{index}"
        argv = [
            "train.py",
            "--model",
            str(model_dir),
            "--device",
            "cpu",
            "--config",
            str(config),
            "--data",
            str(data),
            "--output",
            str(out),
            "--probe-count",
            "2",
            "--seed",
            str(seed),
        ]
        monkeypatch.setattr(sys, "argv", argv)
        train.main()
        profile = json.loads((out / "calibration.json").read_text())
        results.append(json.dumps(profile["measurements"], sort_keys=True))
    assert results[0] == results[1]
    assert results[0] != results[2]

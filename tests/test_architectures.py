"""Cross-architecture, fused-slice, shared-layer, MoE and PEFT export checks."""

import copy
import json
import warnings

import pytest
import torch
from lm_blaze import Blaze, discover
from safetensors.torch import load_file
from torch import nn

torch.set_num_threads(1)


def tiny(kind):
    import transformers as t

    if kind == "llama":
        return t.LlamaForCausalLM(
            t.LlamaConfig(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
    if kind == "mistral":
        return t.MistralForCausalLM(
            t.MistralConfig(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
    if kind == "qwen2":
        return t.Qwen2ForCausalLM(
            t.Qwen2Config(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
    if kind == "gpt2":
        return t.GPT2LMHeadModel(
            t.GPT2Config(vocab_size=48, n_embd=16, n_layer=1, n_head=2)
        )
    if kind == "t5":
        return t.T5ForConditionalGeneration(
            t.T5Config(
                vocab_size=48,
                d_model=16,
                d_kv=4,
                d_ff=24,
                num_layers=1,
                num_heads=4,
                decoder_start_token_id=0,
            )
        )
    if kind == "bert":
        return t.BertForSequenceClassification(
            t.BertConfig(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_labels=5,
            )
        )
    if kind == "mamba":
        return t.MambaForCausalLM(
            t.MambaConfig(
                vocab_size=48,
                hidden_size=16,
                state_size=4,
                num_hidden_layers=1,
                expand=2,
                conv_kernel=3,
            )
        )
    if kind == "mixtral":
        return t.MixtralForCausalLM(
            t.MixtralConfig(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_local_experts=4,
                num_experts_per_tok=2,
            )
        )
    raise AssertionError(kind)


def model_data(kind):
    torch.manual_seed(21)
    model = tiny(kind).eval()
    if kind == "t5":
        data = {
            "input_ids": torch.randint(0, 48, (2, 7)),
            "decoder_input_ids": torch.randint(0, 48, (2, 5)),
            "use_cache": False,
        }
    elif kind == "bert":
        data = {"input_ids": torch.randint(0, 48, (2, 7))}
    else:
        data = {"input_ids": torch.randint(0, 48, (2, 7)), "use_cache": False}
    return model, data


def load_peft(base, path):
    """Load on CPU with PEFT's Conv1D orientation warning promoted to an error."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("error", category=UserWarning)
        from peft import PeftModel

        return PeftModel.from_pretrained(base, str(path)).eval()


def test_discover_architectures_linear_conv1d_and_exclusions():
    llama = tiny("llama")
    sites = discover(llama)
    assert sites["model.layers.0.self_attn.q_proj"] == (16, 16)
    assert sites["model.layers.0.self_attn.k_proj"] == (16, 8)
    assert sites["model.layers.0.mlp.gate_proj"] == (16, 24)
    assert "lm_head" in sites

    gpt2 = tiny("gpt2")
    sites = discover(gpt2)
    # Conv1D stores weight as (in, out); discover must report input before output.
    assert sites["transformer.h.0.attn.c_attn"] == (16, 48)
    assert sites["transformer.h.0.mlp.c_fc"] == (16, 64)
    assert sites["transformer.h.0.mlp.c_proj"] == (64, 16)
    assert "lm_head" in sites

    for kind in ("mistral", "qwen2"):
        sites = discover(tiny(kind))
        assert sites["model.layers.0.self_attn.v_proj"] == (16, 8)
        assert sites["model.layers.0.mlp.down_proj"] == (24, 16)

    t5 = discover(tiny("t5"))
    assert t5["encoder.block.0.layer.0.SelfAttention.q"] == (16, 16)
    assert t5["decoder.block.0.layer.1.EncDecAttention.q"] == (16, 16)
    assert t5["encoder.block.0.layer.1.DenseReluDense.wi"] == (16, 24)
    bert = discover(tiny("bert"))
    assert bert["bert.encoder.layer.0.attention.self.query"] == (16, 16)
    assert bert["classifier"] == (16, 5)

    mamba = tiny("mamba")
    assert "backbone.layers.0.mixer.in_proj" in discover(mamba)
    assert "backbone.layers.0.mixer.out_proj" not in discover(mamba)
    assert discover(mamba, peft_compatible=False)["backbone.layers.0.mixer.out_proj"] == (
        32,
        16,
    )

    mixtral = discover(tiny("mixtral"))
    assert mixtral["model.layers.0.block_sparse_moe.gate"] == (16, 4)
    for expert in range(4):
        prefix = f"model.layers.0.block_sparse_moe.experts.{expert}"
        assert mixtral[f"{prefix}.w1"] == (16, 24)
        assert mixtral[f"{prefix}.w2"] == (24, 16)
        assert mixtral[f"{prefix}.w3"] == (16, 24)


def test_discover_handles_one_dimensional_input_and_composite_outputs():
    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(5, 3)

        def forward(self, x):
            y = self.proj(x)
            return y, y.sum()

    model = Wrapped()
    sites = discover(model)
    assert sites == {"proj": (5, 3)}
    x = torch.randn(2, 5)
    with Blaze(model, task="target", max_sites=1) as b:
        with b.probe("target"):
            y, total = model(x)
            (y.sum() + total).backward()
        assert b.select()["allocations"][0]["target_calls"] == 1
        model(x[0])  # 1D input through the module hook
        model(x)[0].sum().backward()
        b.step()
    assert torch.isfinite(b.anchor).all()


def test_split_configuration_validation():
    model = nn.Sequential(nn.Linear(8, 10))
    x = torch.ones(2, 8)
    cases = [
        ({"0": [10, 0]}, "partition"),
        ({"0": [12, -2]}, "partition"),
        ({"0": [6, 4, 0]}, "partition"),
        ({"0": [True, 9]}, "partition"),
        ({"0": [5.0, 5.0]}, "partition"),
        ({"0": []}, "partition"),
        ({"0": [9]}, "partition"),
        ({"missing": [10]}, "existing module"),
        (["0"], "existing module"),
    ]
    for splits, match in cases:
        with pytest.raises(ValueError, match=match):
            Blaze(model, task="test", splits=splits)
    with Blaze(model, task="test", splits={"0": [4, 6]}) as b:
        with b.probe("target"):
            model(x).sum().backward()
        assert len(b.names) == 2
        assert b.names[0].startswith("0[") and b.names[1].startswith("0[")


def test_native_output_slice_validation_from_python():
    import lm_blaze

    lib = lm_blaze._lib

    def error(sites):
        spec = {"task": "test", "sites": sites}
        handle = lib.blaze_new(json.dumps(spec).encode(), None)
        if handle:
            lib.blaze_free(handle)
            return None
        return lib.blaze_error().decode()

    q = {"name": "q", "input": 4, "output": 4, "slice": {"module": "qkv", "start": 0,
                                                          "total": 8}}
    assert "overlapping slices" in error(
        [q, {"name": "k", "input": 4, "output": 4,
             "slice": {"module": "qkv", "start": 2, "total": 8}}]
    )
    assert "inconsistent projection dimensions" in error(
        [q, {"name": "v", "input": 4, "output": 2,
             "slice": {"module": "qkv", "start": 6, "total": 10}}]
    )
    assert "invalid output slice" in error(
        [{"name": "v", "input": 4, "output": 2,
          "slice": {"module": "qkv", "start": 7, "total": 8}}]
    )
    assert "empty or duplicate site name" in error([q, dict(q)])
    # Native hosts may adapt a non-covering, non-overlapping subset of columns.
    assert error(
        [{"name": "q", "input": 4, "output": 2,
          "slice": {"module": "qkv", "start": 0, "total": 8}},
         {"name": "v", "input": 4, "output": 2,
          "slice": {"module": "qkv", "start": 6, "total": 8}}]
    ) is None


def test_fused_slices_forward_and_input_gradient_match_reference(tmp_path):
    torch.manual_seed(11)
    model = nn.Sequential(nn.Linear(6, 18, bias=True))
    base = copy.deepcopy(model)
    x = torch.randn(5, 6)
    g = torch.randn(5, 18)
    alpha = 5.0
    starts, widths = [0, 4, 10], [4, 6, 8]
    state = tmp_path / "state"
    with Blaze(
        model,
        sites={"0": (6, 18)},
        splits={"0": widths},
        task="target",
        max_sites=3,
        initial_rank=4,
        budget=6,
        steps=4,
        warmup=1,
        interval=1,
        final_steps=1,
        lr=0.05,
        alpha=alpha,
        orthogonal=0.0,
    ) as b:
        with b.probe("target"):
            model(x).backward(g)
        report = b.select()
        for _ in range(3):
            x.grad = None
            model(x).backward(g)
            b.step()
        assert sum(b.ranks) == 6
        b.save(state)
        xg = x.clone().requires_grad_(True)
        native = model(xg)
        native.backward(g)
        saved = load_file(state)
        ranks = b.ranks
    xr = x.clone().requires_grad_(True)
    weight, bias = base[0].weight, base[0].bias
    plain = xr @ weight.T + bias
    pieces = [plain[..., s : s + w] for s, w in zip(starts, widths)]
    expected = []
    for site, (s, w) in enumerate(zip(starts, widths)):
        r = ranks[site]
        if r == 0:
            expected.append(pieces[site])
            continue
        flat = saved[f"site.{site}"][0]
        a = flat[: r * 6].view(r, 6)
        bmat = flat[r * 6 : r * (6 + w)].view(r, w)
        gate = flat[r * (6 + w) :].view(r)
        initial = report["allocations"][site]["initial"]
        z = xr @ a.T
        delta = (z * gate * (alpha / initial)) @ bmat
        expected.append(pieces[site] + delta)
    expected = torch.cat(expected, dim=-1)
    expected.backward(g)
    torch.testing.assert_close(native.detach(), expected.detach(), atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(xg.grad, xr.grad, atol=2e-5, rtol=1e-5)


def test_unselected_fused_slice_is_exact_and_exported_as_zero_rows(tmp_path):
    torch.manual_seed(4)
    model = nn.Sequential(nn.Linear(4, 10))
    base = copy.deepcopy(model)
    x = torch.randn(3, 4)
    widths = [4, 3, 3]
    with Blaze(
        model,
        sites={"0": (4, 10)},
        splits={"0": widths},
        task="target",
        max_sites=1,
        initial_rank=4,
        budget=2,
        steps=4,
        warmup=1,
        interval=1,
        final_steps=1,
        lr=0.05,
    ) as b:
        with b.probe("target"):
            model(x)[:, 5].sum().backward()
        report = b.select()
        assert [a["initial"] for a in report["allocations"]] == [0, 3, 0]
        for _ in range(4):
            model(x)[:, 5].sum().backward()
            b.step()
        trained = model(x).detach()
        untouched = model(x)[:, [0, 1, 2, 3, 7, 8, 9]].detach()
        plain = base(x)[:, [0, 1, 2, 3, 7, 8, 9]]
        torch.testing.assert_close(untouched, plain, atol=0, rtol=0)
        assert not torch.equal(trained[:, 4:7], base(x)[:, 4:7])
        b.export(tmp_path / "adapter")
    cfg = json.loads((tmp_path / "adapter/adapter_config.json").read_text())
    assert cfg["rank_pattern"] == {"^0": 2}
    tensors = load_file(tmp_path / "adapter/adapter_model.safetensors")
    lora_a = tensors["base_model.model.0.lora_A.weight"]
    lora_b = tensors["base_model.model.0.lora_B.weight"]
    assert lora_a.shape == (2, 4)
    assert lora_b.shape == (10, 2)
    assert torch.count_nonzero(lora_b[[0, 1, 2, 3, 7, 8, 9]]) == 0
    loaded = load_peft(copy.deepcopy(base), tmp_path / "adapter")
    torch.testing.assert_close(
        loaded.base_model.model[0](x), trained, atol=1e-6, rtol=1e-5
    )


def test_fused_slices_compaction_masked_gates_and_resume_export(tmp_path):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(7, 30))
    base = copy.deepcopy(model)
    x = torch.randn(9, 7)
    g = torch.randn(9, 30)
    g[:, 4:8] *= 0.1
    g[:, 10:12] *= 3
    widths = [3, 5, 22]
    config = dict(
        sites={"0": (7, 30)},
        splits={"0": widths},
        task="target",
        initial_rank=4,
        max_sites=3,
        budget=6,
        lr=0.01,
        alpha=3.0,
        steps=6,
        warmup=2,
        interval=1,
        final_steps=1,
        regrow=True,
    )
    ckpt = tmp_path / "state"
    with Blaze(model, **config) as b:
        with b.probe("target"):
            model(x).backward(g)
        report = b.select()
        assert [a["initial"] for a in report["allocations"]] == [3, 4, 4]
        for _ in range(4):
            x.grad = None
            model(x).backward(g)
            b.step()
        mid = b.info()["report"]["allocations"]
        assert any(a["kept_at_last_cut"] < a["rank"] for a in mid)
        mid_out = model(x).detach()
        b.export(tmp_path / "mid")
        for _ in range(2):
            x.grad = None
            model(x).backward(g)
            b.step()
        final_ranks = b.ranks
        assert sum(final_ranks) == 6
        assert final_ranks[1] == 0
        assert final_ranks[0] > 0 and final_ranks[2] > 0
        final_out = model(x).detach()
        b.export(tmp_path / "final")
        b.save(ckpt)
    for name, observed in (("mid", mid_out), ("final", final_out)):
        loaded = load_peft(copy.deepcopy(base), tmp_path / name)
        torch.testing.assert_close(
            loaded.base_model.model[0](x), observed, atol=1e-5, rtol=1e-4
        )
    cfg = json.loads((tmp_path / "final/adapter_config.json").read_text())
    total_rank = sum(final_ranks)
    assert cfg["rank_pattern"] == {"^0": total_rank}
    assert cfg["alpha_pattern"] == {"^0": total_rank}
    tensors = load_file(tmp_path / "final/adapter_model.safetensors")
    lora_a = tensors["base_model.model.0.lora_A.weight"]
    lora_b = tensors["base_model.model.0.lora_B.weight"]
    assert lora_a.shape == (total_rank, 7)
    assert lora_b.shape == (30, total_rank)
    assert torch.count_nonzero(lora_b[3:8]) == 0
    with Blaze(model, sites={"0": (7, 30)}, checkpoint=ckpt) as resumed:
        torch.testing.assert_close(model(x), final_out, atol=1e-6, rtol=1e-5)
        resumed.export(tmp_path / "resumed")
    loaded = load_peft(copy.deepcopy(base), tmp_path / "resumed")
    torch.testing.assert_close(
        loaded.base_model.model[0](x), final_out, atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("kind", ["mistral", "qwen2", "t5", "bert", "mixtral"])
def test_peft_roundtrip_across_families(tmp_path, kind):
    model, data = model_data(kind)
    base = copy.deepcopy(model)
    sites = {k: v for k, v in discover(model).items() if k != "lm_head"}
    with Blaze(
        model,
        sites=sites,
        task="target",
        steps=4,
        warmup=1,
        final_steps=1,
        initial_rank=4,
        max_sites=4,
        budget=6,
        lr=0.02,
        interval=1,
    ) as b:
        with b.probe("target"):
            model(**data).logits[..., 0].sum().backward()
        b.select()
        for _ in range(4):
            model(**data).logits[..., 0].sum().backward()
            b.step()
        trained = model(**data).logits.detach()
        b.export(tmp_path / "adapter")
    loaded = load_peft(copy.deepcopy(base), tmp_path / "adapter")
    torch.testing.assert_close(
        loaded(**data).logits, trained, atol=1e-5, rtol=1e-4
    )


def test_gpt2_conv1d_export_marks_fan_in_fan_out_and_roundtrips_without_warning(tmp_path):
    model, data = model_data("gpt2")
    base = copy.deepcopy(model)
    sites = {k: v for k, v in discover(model).items() if k != "lm_head"}
    assert sites["transformer.h.0.attn.c_attn"] == (16, 48)
    with Blaze(
        model,
        sites=sites,
        task="target",
        steps=4,
        warmup=1,
        final_steps=1,
        initial_rank=3,
        max_sites=3,
        budget=5,
        lr=0.02,
        interval=1,
    ) as b:
        with b.probe("target"):
            model(**data).logits[..., 0].sum().backward()
        b.select()
        for _ in range(4):
            model(**data).logits[..., 0].sum().backward()
            b.step()
        trained = model(**data).logits.detach()
        b.export(tmp_path / "adapter")
    cfg = json.loads((tmp_path / "adapter/adapter_config.json").read_text())
    assert cfg["fan_in_fan_out"] is True
    loaded = load_peft(copy.deepcopy(base), tmp_path / "adapter")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=UserWarning)
        output = loaded(**data).logits
    torch.testing.assert_close(output, trained, atol=1e-5, rtol=1e-4)


def test_shared_module_aliases_native_adaptation_and_export_guard(tmp_path):
    torch.manual_seed(0)

    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(6, 6)
            self.b = self.a
            self.c = nn.Linear(6, 6)

        def forward(self, x):
            return self.c(torch.tanh(self.a(x)) + self.b(x))

    model = Shared()
    base = copy.deepcopy(model)
    assert list(discover(model)) == ["a", "c"]
    x = torch.randn(4, 6)
    sites = {"a": (6, 6), "c": (6, 6)}
    ckpt = tmp_path / "state"
    alpha = 8.0
    with Blaze(
        model,
        sites=sites,
        task="target",
        steps=4,
        warmup=1,
        interval=1,
        final_steps=1,
        initial_rank=3,
        max_sites=2,
        budget=4,
        lr=0.05,
        alpha=alpha,
    ) as b:
        with b.probe("target"):
            model(x).square().sum().backward()
        report = b.select()
        for _ in range(4):
            model(x).square().sum().backward()
            b.step()
        trained = model(x).detach()
        b.save(ckpt)
        assert not torch.equal(trained, base(x))
        with pytest.raises(ValueError, match="shared module"):
            b.export(tmp_path / "adapter")
        assert not (tmp_path / "adapter").exists()
        state = load_file(ckpt)
        ranks = b.ranks
    assert sum(ranks) == 4
    deltas = []
    for site in range(2):
        r = ranks[site]
        flat = state[f"site.{site}"][0]
        a = flat[: r * 6].view(r, 6)
        bmat = flat[r * 6 : r * 12].view(r, 6)
        gate = flat[r * 12 :].view(r)
        scale = alpha / report["allocations"][site]["initial"]
        deltas.append((a, bmat, gate * scale))

    def adapted(linear_ref, z, delta):
        weight, bias = linear_ref.weight, linear_ref.bias
        a, bmat, scale = delta
        out = z @ weight.T + bias
        return out + (((z @ a.T) * scale) @ bmat)

    da, dc = deltas
    shared = adapted(base.a, x.detach(), da)
    reference = adapted(base.c, torch.tanh(shared) + shared, dc)
    torch.testing.assert_close(trained, reference, atol=2e-5, rtol=1e-4)
    with Blaze(model, sites=sites, checkpoint=ckpt):
        torch.testing.assert_close(model(x), trained, atol=1e-6, rtol=1e-5)


def test_duplicate_shared_module_site_names_are_rejected():
    class Alias(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)
            self.b = self.a

        def forward(self, x):
            return self.a(x)

    model = Alias()
    x = torch.randn(2, 4)
    with pytest.raises(ValueError, match="shared module"):
        Blaze(model, sites={"a": (4, 4), "b": (4, 4)}, task="target")
    assert all(p.requires_grad for p in model.parameters())
    with Blaze(model, sites={"a": (4, 4)}, task="target", max_sites=1) as b:
        with b.probe("target"):
            model(x).sum().backward()
        assert b.select()["allocations"][0]["target_calls"] == 1


def test_repeated_invocation_same_path_peft_roundtrip(tmp_path):
    torch.manual_seed(6)

    class Reuse(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(5, 5)

        def forward(self, x):
            return self.layer(x) + self.layer(0.5 * x)

    model = Reuse()
    base = copy.deepcopy(model)
    x = torch.randn(4, 5)
    with Blaze(
        model,
        task="target",
        steps=4,
        warmup=1,
        interval=1,
        final_steps=1,
        initial_rank=3,
        max_sites=1,
        budget=2,
        lr=0.05,
    ) as b:
        with b.probe("target"):
            model(x).square().sum().backward()
        report = b.select()
        assert report["allocations"][0]["target_calls"] == 2
        for _ in range(4):
            model(x).square().sum().backward()
            b.step()
        trained = model(x).detach()
        b.export(tmp_path / "adapter")
    loaded = load_peft(copy.deepcopy(base), tmp_path / "adapter")
    torch.testing.assert_close(loaded(x), trained, atol=1e-5, rtol=1e-4)


def test_tied_weight_parameters_separate_modules_export(tmp_path):
    torch.manual_seed(8)

    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(5, 5, bias=False)
            self.b = nn.Linear(5, 5, bias=False)
            self.b.weight = self.a.weight

        def forward(self, x):
            return self.b(torch.tanh(self.a(x)))

    model = Tied()
    base = copy.deepcopy(model)
    assert list(discover(model)) == ["a", "b"]
    x = torch.randn(4, 5)
    with Blaze(
        model,
        task="target",
        steps=4,
        warmup=1,
        interval=1,
        final_steps=1,
        initial_rank=3,
        max_sites=2,
        budget=4,
        lr=0.05,
    ) as b:
        with b.probe("target"):
            model(x).square().sum().backward()
        b.select()
        for _ in range(4):
            model(x).square().sum().backward()
            b.step()
        trained = model(x).detach()
        b.export(tmp_path / "adapter")
    loaded = load_peft(copy.deepcopy(base), tmp_path / "adapter")
    torch.testing.assert_close(loaded(x), trained, atol=1e-5, rtol=1e-4)


class PackedMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bank", torch.randn(4, 7, 5))

    def forward(self, x, routes, engine=None):
        out = x.new_zeros((x.shape[0], self.bank.shape[1]))
        for expert in range(self.bank.shape[0]):
            mask = routes == expert
            if not mask.any():
                continue
            xe = x[mask]
            base = nn.functional.linear(xe, self.bank[expert])
            if engine is not None:
                base = engine.adapt(f"bank.{expert}", xe, base)
            out = out.index_add(0, mask.nonzero(as_tuple=False).squeeze(1), base)
        return out


def test_manual_packed_experts_sparse_calibration_dormant_and_no_grad():
    torch.manual_seed(13)
    model = PackedMoE()
    x = torch.randn(6, 5)
    sites = {f"bank.{i}": (5, 7) for i in range(4)}
    target_routes = torch.tensor([0, 0, 1, 0, 1, 1])
    reference_routes = torch.tensor([2, 2, 2, 2, 2, 2])
    with Blaze(
        model,
        sites=sites,
        manual=True,
        task="cpp",
        max_sites=2,
        initial_rank=4,
        budget=3,
        steps=5,
        warmup=1,
        interval=1,
        final_steps=1,
        lr=0.05,
    ) as engine:
        for routes, label in ((target_routes, "cpp"), (reference_routes, "other")):
            with engine.probe(label):
                model(x, routes, engine).square().mean().backward()
        report = engine.select()
        allocations = report["allocations"]
        assert [a["target_calls"] for a in allocations] == [1, 1, 0, 0]
        assert allocations[2]["reference_calls"] == 1
        assert allocations[3]["target_calls"] == allocations[3]["reference_calls"] == 0
        assert engine.ranks[2] == engine.ranks[3] == 0
        assert sum(engine.ranks) == 8
        assert not engine.hooks

        # Step 1 routes to both active experts; later steps leave expert 0 dormant.
        for step in range(5):
            routes = target_routes if step == 0 else torch.full((6,), 1)
            x.grad = None
            loss = model(x, routes, engine).square().mean()
            assert loss.requires_grad
            loss.backward()
            engine.step()
        steps = [a["optimizer_steps"] for a in engine.info()["report"]["allocations"]]
        assert steps[0] == 1
        assert steps[1] == 5
        assert steps[2] == steps[3] == 0
        assert sum(engine.ranks) == 3

        # Unselected experts return the exact frozen output and stay detached.
        inactive = torch.full((6,), 3)
        torch.testing.assert_close(
            model(x, inactive, engine), model(x, inactive, None), atol=0, rtol=0
        )
        base_out = model(x, target_routes, None)
        adapted = model(x, target_routes, engine).detach()
        assert not torch.equal(adapted, base_out)
        with torch.no_grad():
            eval_out = model(x, target_routes, engine)
        assert not eval_out.requires_grad
        torch.testing.assert_close(eval_out, adapted, atol=0, rtol=0)


def test_manual_adapt_gradients_without_input_requires_grad(tmp_path):
    torch.manual_seed(17)
    model = PackedMoE()
    x = torch.randn(5, 5)
    routes = torch.tensor([0, 1, 0, 1, 0])
    sites = {f"bank.{i}": (5, 7) for i in range(2)}
    config = dict(
        sites=sites,
        manual=True,
        task="target",
        max_sites=2,
        initial_rank=3,
        budget=4,
        steps=3,
        warmup=1,
        interval=1,
        final_steps=1,
        lr=0.05,
    )
    states = []
    for required in (False, True):
        path = tmp_path / f"state_{required}"
        with Blaze(model, **config) as engine:
            with engine.probe("target"):
                x_probe = x.clone().requires_grad_(required)
                model(x_probe, routes, engine).square().mean().backward()
            engine.select()
            for _ in range(3):
                x_step = x.clone().requires_grad_(required)
                out = model(x_step, routes, engine)
                out.square().mean().backward()
                engine.step()
            engine.save(path)
        saved = load_file(path)
        states.append({k: v[0].clone() for k, v in saved.items()})
    assert states[0].keys() == states[1].keys()
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], atol=0, rtol=0)
        assert torch.count_nonzero(states[0][key]) > 0
        rank = engine.ranks[int(key.split(".")[1])]
        flat = states[0][key]
        assert torch.count_nonzero(flat[: rank * 5]) > 0
        assert torch.count_nonzero(flat[rank * 5 : rank * 12]) > 0
        assert torch.count_nonzero(flat[rank * 12 :]) > 0


def test_manual_fused_slices_with_packed_buffer(tmp_path):
    torch.manual_seed(23)

    class Junction(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", torch.randn(7, 5))

        def forward(self, x, engine=None):
            base = nn.functional.linear(x, self.w)
            return base if engine is None else engine.adapt("mix", x, base)

    model = Junction()
    x = torch.randn(4, 5)
    g = torch.randn(4, 7)
    g[:, :2] = 0
    base_out = nn.functional.linear(x, model.w)
    with Blaze(
        model,
        sites={"mix": (5, 7)},
        splits={"mix": [2, 5]},
        manual=True,
        task="target",
        max_sites=1,
        initial_rank=4,
        budget=2,
        steps=3,
        warmup=1,
        interval=1,
        final_steps=1,
        lr=0.05,
    ) as engine:
        with engine.probe("target"):
            model(x, engine).backward(g)
        report = engine.select()
        assert [a["initial"] for a in report["allocations"]] == [0, 4]
        for _ in range(3):
            x.grad = None
            model(x, engine).backward(g)
            engine.step()
        assert engine.ranks == (0, 2)
        with torch.no_grad():
            out = model(x, engine)
        torch.testing.assert_close(out[:, :2], base_out[:, :2], atol=0, rtol=0)
        assert not torch.equal(out[:, 2:], base_out[:, 2:])


def test_rl_objective_export_and_checkpoint_resume(tmp_path):
    torch.manual_seed(31)
    model = nn.Sequential(nn.Linear(4, 5))
    base = copy.deepcopy(model)
    x = torch.randn(3, 4)
    labels = torch.tensor([1, 2, 3])
    old_logp = torch.full((3,), -1.5)
    advantages = torch.tensor([1.0, -1.0, 0.5])

    def train_step(engine):
        logits = model(x)
        _, grad = engine.token_loss(
            logits.detach(), labels, old_logp=old_logp, advantages=advantages
        )
        logits.backward(grad)

    ckpt = tmp_path / "state"
    with Blaze(
        model,
        task="browser",
        objective="rl",
        steps=4,
        warmup=1,
        final_steps=1,
        interval=1,
        initial_rank=3,
        max_sites=1,
        budget=2,
        lr=0.05,
    ) as engine:
        with engine.probe("browser"):
            train_step(engine)
        engine.select()
        for _ in range(4):
            train_step(engine)
            engine.step()
        trained = model(x).detach()
        engine.export(tmp_path / "adapter")
        engine.save(ckpt)
    loaded = load_peft(copy.deepcopy(base), tmp_path / "adapter")
    torch.testing.assert_close(loaded.base_model.model[0](x), trained, atol=1e-5, rtol=1e-4)
    with Blaze(model, sites={"0": (4, 5)}, checkpoint=ckpt) as resumed:
        torch.testing.assert_close(model(x), trained, atol=1e-6, rtol=1e-5)
        resumed.export(tmp_path / "resumed")
    loaded = load_peft(copy.deepcopy(base), tmp_path / "resumed")
    torch.testing.assert_close(loaded.base_model.model[0](x), trained, atol=1e-5, rtol=1e-4)


def test_fully_pruned_module_is_omitted_from_peft_export(tmp_path):
    torch.manual_seed(37)

    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(5, 5)
            self.second = nn.Linear(5, 5)

        def forward(self, x):
            return self.second(torch.tanh(self.first(x)))

    model = Pair()
    base = copy.deepcopy(model)
    x = torch.randn(4, 5)
    with Blaze(
        model,
        task="target",
        steps=6,
        warmup=1,
        final_steps=1,
        interval=1,
        initial_rank=4,
        max_sites=2,
        budget=1,
        lr=0.05,
    ) as b:
        with b.probe("target"):
            (model(x) ** 2).sum().backward()
        b.select()
        for step in range(6):
            (model(x) ** 2).sum().backward()
            b.step()
        report = b.info()["report"]["allocations"]
        assert [a["initial"] for a in report] == [4, 4]
        assert sum(a["rank"] for a in report) == 1
        assert sorted(a["rank"] for a in report) == [0, 1]
        trained = model(x).detach()
        b.export(tmp_path / "adapter")
    cfg = json.loads((tmp_path / "adapter/adapter_config.json").read_text())
    tensors = load_file(tmp_path / "adapter/adapter_model.safetensors")
    pruned = "first" if report[0]["rank"] == 0 else "second"
    assert pruned not in cfg["target_modules"]
    assert all(f".{pruned}." not in key for key in tensors)
    loaded = load_peft(copy.deepcopy(base), tmp_path / "adapter")
    torch.testing.assert_close(loaded(x), trained, atol=1e-5, rtol=1e-4)

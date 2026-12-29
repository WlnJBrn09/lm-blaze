"""Run with PYTHONPATH=python python -m pytest -q tests/test_host.py."""

import copy
import os

import pytest
import torch
from lm_blaze import Blaze, discover
from safetensors.torch import load_file
from torch import nn
from train import objective

torch.set_num_threads(1)
MODES = ["cpu"]
if os.environ.get("BLAZE_TEST_CUDA"):
    MODES.extend(["cuda-f32", "cuda-bf16"])


@pytest.mark.parametrize("mode", MODES)
def test_forward_grad_adam_and_importance_against_torch(tmp_path, mode):
    torch.manual_seed(1)
    device = torch.device("cpu" if mode == "cpu" else "cuda")
    dtype = torch.bfloat16 if mode == "cuda-bf16" else torch.float32
    model = nn.Sequential(nn.Linear(13, 17, bias=False)).to(device, dtype)
    orig = model[0].weight.detach().clone()
    x = torch.randn(3, 11, 13, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(3, 11, 17, device=device, dtype=dtype)
    cfg = {
        "task": "Translation",
        "domain": "fr",
        "device": mode,
        "initial_rank": 5,
        "alpha": 3.0,
        "steps": 9,
        "warmup": 3,
        "final_steps": 2,
        "interval": 1,
        "orthogonal": 0.01,
        "lr": 0.002,
    }
    path = tmp_path / "model.safetensors"
    with Blaze(model, **cfg) as b:
        with b.probe("fr"):
            (model(x) * g).sum().backward()
        report = b.select()
        expected = (
            (x.detach().float().square().mean(-1) * g.float().square().mean(-1)).mean().sqrt()
        )
        assert report["allocations"][0]["target_rms"] == pytest.approx(expected.item(), rel=1e-5)
        b.save(path)
        w = load_file(path)["site.0"][0].to(device).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=cfg["lr"], foreach=False)
        s = torch.zeros_like(w)
        u = torch.zeros_like(w)
        for step in range(3):
            x.grad = None
            opt.zero_grad(set_to_none=True)
            y = model(x)
            (y * g).sum().backward()
            b.step()
            a, up, e = w.split([5 * 13, 5 * 17, 5])
            a, up = a.view(5, 13), up.view(5, 17)
            ref = x.detach().clone().requires_grad_(True)
            z = ref @ a.to(dtype).T
            expected = nn.functional.linear(ref, orig) + (z.float() * e * 0.6).to(dtype) @ up.to(
                dtype
            )
            eye = torch.eye(5, device=device)
            orth = sum((m @ m.T - eye).square().sum() for m in [a, up])
            ((expected * g).sum() + (0.01 if step else 0) * orth).backward()
            tol = 0.02 if dtype == torch.bfloat16 else 3e-6
            torch.testing.assert_close(y, expected, rtol=tol, atol=tol)
            torch.testing.assert_close(x.grad, ref.grad, rtol=tol, atol=tol)
            instant = (w.detach() * w.grad).abs()
            s = 0.85 * s + 0.15 * instant
            u = 0.85 * u + 0.15 * (instant - s).abs()
            opt.step()
            state = opt.state[w]
            b.save(path)
            packed = load_file(path)["site.0"].to(device)
            reference = torch.stack([w.detach(), state["exp_avg"], state["exp_avg_sq"], s, u])
            torch.testing.assert_close(packed, reference, rtol=tol * 10, atol=tol)
        torch.testing.assert_close(model[0].weight, orig, rtol=0, atol=0)
    assert model[0].weight.requires_grad and len(model[0]._forward_hooks) == 0


def small_model(kind):
    import transformers as t

    if kind == "gpt2":
        return t.GPT2LMHeadModel(t.GPT2Config(vocab_size=48, n_embd=16, n_layer=2, n_head=2))
    if kind == "llama":
        return t.LlamaForCausalLM(
            t.LlamaConfig(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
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
    if kind == "mamba":
        return t.MambaForCausalLM(
            t.MambaConfig(
                vocab_size=48,
                hidden_size=16,
                state_size=4,
                num_hidden_layers=2,
                expand=2,
                conv_kernel=3,
            )
        )
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["gpt2", "llama", "t5", "mamba"])
def test_models_checkpoint_and_peft(tmp_path, kind):
    from peft import PeftModel

    torch.manual_seed(9)
    model = small_model(kind).eval()
    base = copy.deepcopy(model)
    data = {"input_ids": torch.randint(0, 48, (2, 7)), "use_cache": False}
    if kind == "t5":
        data["decoder_input_ids"] = torch.randint(0, 48, (2, 5))
    sites = {k: v for k, v in discover(model).items() if k != "lm_head"}
    assert len(sites) >= 4
    before = model(**data).logits.detach()
    cfg = {
        "task": "SFT for C++",
        "steps": 6,
        "warmup": 2,
        "final_steps": 1,
        "initial_rank": 4,
        "interval": 1,
        "max_sites": 4,
        "budget": 6,
        "lr": 0.01,
    }
    ckpt = tmp_path / "checkpoint"
    with Blaze(model, sites=sites, **cfg) as b:
        with b.probe("cpp"):
            model(**data).logits[..., 0].sum().backward()
        b.select()
        for _ in range(6):
            model(**data).logits[..., 0].sum().backward()
            b.step()
        with torch.no_grad():
            trained = model(**data).logits
        assert (trained - before).abs().max() > 1e-5
        b.save(ckpt)
        b.export(tmp_path / "adapter")
        assert sum(a["rank"] for a in b.info()["report"]["allocations"]) == 6
    torch.testing.assert_close(model(**data).logits, before)
    with Blaze(model, checkpoint=ckpt, sites=sites):
        torch.testing.assert_close(model(**data).logits, trained, atol=1e-6, rtol=1e-5)
    restored = PeftModel.from_pretrained(base, str(tmp_path / "adapter")).eval()
    torch.testing.assert_close(restored(**data).logits, trained, atol=1e-5, rtol=1e-4)


def test_shapes_and_bad_config():
    model = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 8))
    with pytest.raises(RuntimeError, match="unknown field"):
        Blaze(model, task="sft", foo=4)
    with (
        Blaze(model, task="browser", sites={"0": (9, 4)}) as b,
        pytest.raises(ValueError, match="incompatible"),
        b.probe("target"),
    ):
        model(torch.ones(2, 8))
    assert all(p.requires_grad for p in model.parameters())


def test_policy_gradient():
    torch.manual_seed(3)
    model = small_model("llama").eval()
    ids = torch.tensor([0, 1, 2, 3, 4])
    choices = torch.tensor([3, 4, 5])
    actions = torch.tensor([0, 1])
    policy = model(ids[:-1].unsqueeze(0)).logits[0, 2:, choices].log_softmax(-1)
    old = policy.detach()[[0, 1], actions]
    row = {
        "ids": ids,
        "start": 3,
        "old": old,
        "advantage": torch.tensor([1.0, -1.0]),
        "choices": choices,
        "actions": actions,
    }
    loss = objective(model, row, "cpu")
    (grad,) = torch.autograd.grad(loss, model.lm_head.weight)
    (expected,) = torch.autograd.grad(0.5 * (policy[1, 1] - policy[0, 0]), model.lm_head.weight)
    torch.testing.assert_close(grad, expected)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("regrow", [True, False])
def test_irregular_rank_compaction_and_restore(tmp_path, mode, regrow):
    torch.manual_seed(72)
    device = torch.device("cpu" if mode == "cpu" else "cuda")
    dtype = torch.bfloat16 if mode == "cuda-bf16" else torch.float32
    model = nn.Sequential(nn.Linear(35, 53), nn.Tanh(), nn.Linear(53, 19)).to(device, dtype)
    x = torch.randn(71, 35, device=device, dtype=dtype)
    checkpoint = tmp_path / "state"
    with Blaze(
        model,
        device=mode,
        task="browser",
        initial_rank=11,
        max_sites=2,
        budget=7,
        lr=0.008,
        steps=8,
        warmup=2,
        interval=1,
        final_steps=2,
        regrow=regrow,
    ) as b:
        with b.probe("target"):
            model(x).float().square().mean().backward()
        b.select()
        for _ in range(8):
            model(x).float().square().mean().backward()
            b.step()
        b.synchronize()
        assert sum(a["rank"] for a in b.info()["report"]["allocations"]) == 7
        expected = model(x).detach()
        b.save(checkpoint)
    with Blaze(model, checkpoint=checkpoint, device=mode):
        torch.testing.assert_close(model(x), expected)


def test_routed_experts_and_shared_weights():
    class Routed(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.ModuleList([nn.Linear(5, 5) for _ in range(3)])

        def forward(self, x, index):
            layer = self.experts[index]
            return layer(input=x) + layer(input=0.5 * x)

    model = Routed()
    x = torch.randn(6, 5)
    base = [model(x, i).detach() for i in range(3)]
    with Blaze(model, task="Computer use", max_sites=3) as b:
        for domain, index in [("cpp", 0), ("browser", 1)]:
            with b.probe(domain):
                model(x, index).sum().backward()
        a = b.select()["allocations"]
        assert a[1]["target_calls"] == 2
        assert a[0]["rank"] == a[2]["rank"] == 0
        model(x, 1).square().mean().backward()
        b.step()
        assert not torch.equal(base[1], model(x, 1))
        for i in (0, 2):
            torch.testing.assert_close(base[i], model(x, i))


def test_cached_projection_matches_recompute_across_tiles(tmp_path):
    torch.manual_seed(11)
    model = nn.Sequential(nn.Linear(251, 267))
    x = torch.randn(521, 251)
    g = torch.randn(521, 267)
    states = []
    for cache in (True, False):
        with Blaze(model, task="test", cache=cache, initial_rank=8) as b:
            with b.probe("target"):
                model(x).backward(g)
            b.select()
            for _ in range(4):
                model(x).backward(g)
                b.step()
            p = tmp_path / "state"
            b.save(p)
            states.append(load_file(p)["site.0"].clone())
    torch.testing.assert_close(*states, rtol=0, atol=0)


def test_config_rejects_mismatched_checkpoint_and_stale_graph(tmp_path):
    model = nn.Sequential(nn.Linear(5, 4))
    x = torch.ones(2, 5)
    ckpt = tmp_path / "state"
    with Blaze(model, task="test") as b:
        with b.probe("target"):
            model(x).sum().backward()
        b.select()
        y = model(x).sum()
        y.backward(retain_graph=True)
        b.step()
        with pytest.raises(RuntimeError, match="reuse a graph"):
            y.backward()
        b.save(ckpt)
    with pytest.raises(ValueError, match="layout"):
        Blaze(nn.Sequential(nn.Linear(5, 5)), checkpoint=ckpt)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("rl", [False, True])
@pytest.mark.parametrize("vocab", [3, 273, 49152])
def test_native_token_loss(mode, rl, vocab):
    torch.manual_seed(41)
    device = "cpu" if mode == "cpu" else "cuda"
    dtype = torch.bfloat16 if mode == "cuda-bf16" else torch.float32
    model = nn.Sequential(nn.Linear(4, 5)).to(device)
    n = 7
    x = torch.randn(vocab, n, device=device, dtype=dtype).T.requires_grad_(True)
    labels = torch.randint(vocab, (n,), device=device)
    with Blaze(model, task="example", device=mode, objective="rl" if rl else "sft") as engine:
        ce = nn.functional.cross_entropy(x.float(), labels, reduction="none")
        kwargs = {}
        if rl:
            # Include both clipping branches, a zero advantage, and interior ratios.
            old = (
                -ce.detach()
                + torch.tensor([0.5, -0.6, -0.3, 0.2, 0.01, -0.03, 0.05], device=device)
            ).clamp(max=0)
            adv = torch.tensor([-1.0, 1.0, -1.0, 1.0, -0.5, 0.0, 0.5], device=device)
            ratio = (-ce - old).exp()
            ce = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            kwargs.update(old_logp=old, advantages=adv)
        expected = ce.sum() * 0.13
        expected.backward()
        actual, grad = engine.token_loss(x, labels, weight=0.13, **kwargs)
        engine.synchronize()
        tol = 0.002 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(actual, expected.detach(), atol=tol, rtol=tol)
        torch.testing.assert_close(grad, x.grad, atol=tol, rtol=tol)


@pytest.mark.parametrize("mode", MODES)
def test_native_token_loss_invalid_data_and_recovery(mode):
    device = "cpu" if mode == "cpu" else "cuda"
    dtype = torch.bfloat16 if mode == "cuda-bf16" else torch.float32
    torch.manual_seed(83)
    model = nn.Sequential(nn.Linear(3, 4)).to(device, dtype)
    x = torch.randn(3, 5, device=device, dtype=dtype)
    labels = torch.tensor([1, 2, 3], device=device)
    bad_labels = torch.tensor([-1, 2, 3], device=device)
    with Blaze(model, task="test", device=mode) as engine:
        if mode == "cpu":
            with pytest.raises(RuntimeError, match="invalid label"):
                engine.token_loss(x, bad_labels)
            with pytest.raises(RuntimeError, match="invalid label"):
                engine.token_loss(torch.full_like(x, float("nan")), labels)
        else:
            engine.token_loss(x, bad_labels)
            with pytest.raises(RuntimeError, match="invalid label"):
                engine.synchronize()
            engine.token_loss(torch.full_like(x, float("nan")), labels)
            with pytest.raises(RuntimeError, match="invalid label"):
                engine.synchronize()
        loss, _ = engine.token_loss(x, labels, weight=1.0)
        engine.synchronize()
        expected = nn.functional.cross_entropy(x.float(), labels, reduction="sum")
        tol = 0.01 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(loss, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("mode", MODES)
def test_native_policy_overflow_and_recovery(mode):
    device = "cpu" if mode == "cpu" else "cuda"
    dtype = torch.bfloat16 if mode == "cuda-bf16" else torch.float32
    torch.manual_seed(91)
    model = nn.Sequential(nn.Linear(3, 4)).to(device, dtype)
    x = torch.randn(3, 5, device=device, dtype=dtype)
    labels = torch.tensor([1, 2, 3], device=device)
    advantage = torch.ones(3, device=device)
    with Blaze(model, task="test", objective="rl", device=mode) as engine:
        old = torch.full((3,), -1000.0, device=device)
        # Positive advantage with an overflowing ratio lands on the clipped branch:
        # finite loss and zero gradient without poisoning later calls.
        loss, grad = engine.token_loss(
            x, labels, old_logp=old, advantages=advantage, weight=1.0
        )
        engine.synchronize()
        tol = 0.01 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(
            loss, torch.tensor(-3.0 * 1.2, device=device), atol=tol, rtol=tol
        )
        assert torch.count_nonzero(grad) == 0

        # Negative advantage on an overflowing ratio has unbounded loss: must fail,
        # and must not leave a sticky error that breaks subsequent valid calls.
        if mode == "cpu":
            with pytest.raises(RuntimeError, match="overflow"):
                engine.token_loss(
                    x, labels, old_logp=old, advantages=-advantage, weight=1.0
                )
        else:
            engine.token_loss(x, labels, old_logp=old, advantages=-advantage, weight=1.0)
            with pytest.raises(RuntimeError, match="invalid"):
                engine.synchronize()
        logp = x.float().log_softmax(-1).gather(1, labels[:, None]).squeeze(1).detach()
        loss, grad = engine.token_loss(
            x, labels, old_logp=logp, advantages=advantage, weight=1.0
        )
        engine.synchronize()
        expected_loss = torch.tensor(-3.0, device=device)
        prob = x.float().softmax(-1)
        prob[torch.arange(3, device=device), labels] -= 1
        expected_grad = prob
        tol = 0.01 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(loss, expected_loss, atol=tol, rtol=tol)
        torch.testing.assert_close(grad, expected_grad.to(dtype), atol=tol, rtol=tol)


def test_native_loss_checks_and_signed_advantages():
    model = nn.Sequential(nn.Linear(2, 2))
    x = torch.zeros(2, 2)
    with Blaze(model, task="test") as engine:
        with pytest.raises(RuntimeError, match="invalid label"):
            engine.token_loss(x, torch.tensor([-1, 0]))
        with pytest.raises(ValueError, match="int64"):
            engine.token_loss(x, torch.tensor([0.0, 1.0]))
    with Blaze(model, task="test", objective="rl") as engine:
        old = torch.full((2,), -torch.log(torch.tensor(2.0)).item())
        loss, grad = engine.token_loss(
            x, torch.tensor([0, 0]), old_logp=old, advantages=torch.tensor(-1.0)
        )
        torch.testing.assert_close(loss, torch.tensor(1.0))
        torch.testing.assert_close(grad, torch.tensor([[0.25, -0.25], [0.25, -0.25]]))


def test_reuse_probe_profile():
    model = nn.Sequential(nn.Linear(5, 6), nn.Linear(6, 4))
    x = torch.randn(4, 5)
    with Blaze(model, task="C++ SFT", model_key="v1") as engine:
        with engine.probe("cpp"):
            model(x).square().sum().backward()
        profile = engine.calibration()
        report = engine.select()
    with Blaze(model, task="C++ SFT", model_key="v1") as fresh:
        assert fresh.select(profile) == report
    with (
        Blaze(model, task="C++ SFT", model_key="v2") as bad,
        pytest.raises(RuntimeError, match="model key"),
    ):
        bad.select(profile)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("restricted", [True, False])
def test_grouped_gradients_match_individual_draws(native, restricted):
    from train import backward_batch, backward_group

    torch.manual_seed(12)
    base = small_model("llama").eval()
    first, second = copy.deepcopy(base), copy.deepcopy(base)
    rows = []
    for prefix, target in [([0, 1], 2), ([0, 1], 3), ([1, 2], 3), ([1, 2], 2), ([4], 2)]:
        ids = prefix + [4, target]
        row = {"ids": torch.tensor(ids), "start": len(prefix)}
        if restricted:
            choices = [2, 3, 4] if target == 2 else [4, 3, 1]
            row.update(
                old=torch.tensor([-1.1, -1.05]),
                advantage=torch.tensor(-0.5 if target == 3 else [1.0, -0.3]),
                choices=torch.tensor(choices),
                actions=torch.tensor([choices.index(4), choices.index(target)]),
            )
        rows.append(row)

    batches = []
    second.register_forward_pre_hook(
        lambda _, args, kwargs: batches.append(len(kwargs["input_ids"])), with_kwargs=True
    )
    with Blaze(base, task="test", objective="rl" if restricted else "sft") as blaze:
        engine = blaze if native else None
        a = sum(
            backward_batch(first, row, "cpu", native=engine, accumulate=len(rows)) for row in rows
        )
        b = backward_group(second, rows, "cpu", native=engine, accumulate=len(rows))
    assert batches == [2, 1]
    torch.testing.assert_close(a, b)
    for p, q in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("mode", MODES)
def test_many_sites_mixed_ranks_grouping(tmp_path, mode, monkeypatch):
    """Full group, partial group, rank > 32 and conditional visits in one step."""
    torch.manual_seed(19)
    device = "cpu" if mode == "cpu" else "cuda"
    dtype = torch.bfloat16 if mode == "cuda-bf16" else torch.float32
    sizes = [(3 + (i * 5) % 30, 65 + i) for i in range(52)] + [(33, 40)]
    model = nn.ModuleList([nn.Linear(d, o) for d, o in sizes]).to(device, dtype)
    inputs = [torch.randn(5, d, device=device, dtype=dtype) for d, _ in sizes]
    upstream = [torch.randn(5, o, device=device, dtype=dtype) for _, o in sizes]
    states = []
    for flag in ("0", "1"):
        monkeypatch.setenv("BLAZE_CUDA_FUSION", flag)
        with Blaze(
            model, task="test", initial_rank=35, max_sites=len(sizes), device=mode, alpha=8
        ) as b:
            with b.probe("target"):
                for i, layer in enumerate(model):
                    layer(inputs[i]).backward(upstream[i])
            b.select()
            for step in range(4):
                for i, layer in enumerate(model):
                    if step == 1 and i % 2:
                        continue
                    layer(inputs[i]).backward(upstream[i])
                b.step()
            b.synchronize()
            path = tmp_path / f"group{flag}"
            b.save(path)
            states.append(load_file(path))
            assert b.info()["report"]["allocations"][1]["optimizer_steps"] == 3
    assert len(states[0]) == len(sizes)
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], rtol=5e-4, atol=5e-5)


def test_fused_ranges_train_and_export_independently(tmp_path):
    from peft import PeftModel

    torch.manual_seed(49)
    model = small_model("gpt2").eval()
    base = copy.deepcopy(model)
    name = "transformer.h.0.attn.c_attn"
    mod = model.get_submodule(name)
    x = torch.randn(2, 7, 16)
    y = mod(x).detach()
    derivative = torch.randn_like(y)
    derivative[..., 16:32] = 0
    with Blaze(
        model,
        sites={name: (16, 48)},
        splits={name: [16, 16, 16]},
        task="C++",
        max_sites=3,
        initial_rank=4,
        budget=5,
        steps=6,
        warmup=2,
        interval=1,
        final_steps=1,
    ) as b:
        with b.probe("target"):
            mod(x).backward(derivative)
        assert [a["rank"] for a in b.select()["allocations"]] == [4, 0, 4]
        for _ in range(6):
            mod(x).backward(derivative)
            b.step()
        assert sum(b.ranks) == 5
        trained = mod(x).detach()
        torch.testing.assert_close(trained[..., 16:32], y[..., 16:32], rtol=0, atol=0)
        assert not torch.equal(trained[..., :16], y[..., :16])
        assert not torch.equal(trained[..., 32:], y[..., 32:])
        b.export(tmp_path / "adapter")
        b.save(tmp_path / "state")
    with Blaze(model, sites={name: (16, 48)}, checkpoint=tmp_path / "state"):
        torch.testing.assert_close(mod(x), trained)
    peft = PeftModel.from_pretrained(base, str(tmp_path / "adapter"))
    torch.testing.assert_close(peft.base_model.model.get_submodule(name)(x), trained)
    with pytest.raises(ValueError, match="partition"):
        Blaze(model, task="test", splits={name: [12, 12, 12]})
    with pytest.raises(ValueError, match="existing module"):
        Blaze(model, task="test", splits={"missing": [1]})


@pytest.mark.parametrize("mode", MODES)
def test_fused_slices_train_on_device(tmp_path, mode):
    torch.manual_seed(31)
    device = torch.device("cpu" if mode == "cpu" else "cuda")
    dtype = torch.bfloat16 if mode == "cuda-bf16" else torch.float32
    model = nn.Sequential(nn.Linear(11, 17)).to(device, dtype)
    original = model[0].weight.detach().clone()
    x = torch.randn(9, 11, device=device, dtype=dtype)
    g = torch.randn(9, 17, device=device, dtype=dtype)
    with Blaze(
        model,
        task="test",
        device=mode,
        splits={"0": [5, 12]},
        max_sites=2,
        initial_rank=4,
        budget=8,
        alpha=8,
        steps=6,
        warmup=1,
        interval=1,
        final_steps=1,
        lr=0.003,
    ) as b:
        with b.probe("target"):
            (model(x) * g).sum().backward()
        assert [a["rank"] for a in b.select()["allocations"]] == [4, 4]
        for _ in range(4):
            (model(x) * g).sum().backward()
            b.step()
        b.synchronize()
        base = nn.functional.linear(x, original.to(dtype))
        assert (model(x) - base).abs().max() > 0
        trained = model(x).detach()
        b.save(tmp_path / "state")
    state = load_file(tmp_path / "state")
    assert set(state) == {"site.0", "site.1"}
    assert tuple(state["site.0"].shape) == (5, 4 * (11 + 5 + 1))
    assert tuple(state["site.1"].shape) == (5, 4 * (11 + 12 + 1))
    assert state["site.0"][0, 4 * (11 + 5) :].abs().sum() > 0
    assert state["site.1"][0, 4 * (11 + 12) :].abs().sum() > 0
    with Blaze(model, checkpoint=tmp_path / "state", device=mode):
        torch.testing.assert_close(model(x), trained)
    torch.testing.assert_close(model[0].weight, original, rtol=0, atol=0)


def test_split_dimensions_can_differ():
    model = nn.Sequential(nn.Linear(4, 10))
    x = torch.randn(2, 4)
    with Blaze(model, task="test", splits={"0": [6, 2, 2]}, max_sites=1) as b:
        with b.probe("target"):
            model(x)[:, 6:8].sum().backward()
        assert [a["rank"] for a in b.select()["allocations"]] == [0, 2, 0]
        model(x).sum().backward()
        b.step()


def test_functional_packed_expert_host():
    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("packed", torch.randn(3, 7, 5))

        def forward(self, x, expert, engine):
            base = nn.functional.linear(x, self.packed[expert])
            return engine.adapt(f"bank.{expert}", x, base)

    model = Experts()
    x = torch.randn(4, 5, requires_grad=True)
    sites = {f"bank.{i}": (5, 7) for i in range(3)}
    with Blaze(model, sites=sites, manual=True, task="browser", max_sites=2) as engine:
        for i, domain in enumerate(["cpp", "browser", "browser"]):
            with engine.probe(domain):
                model(x, i, engine).sum().backward()
        engine.select()
        assert engine.ranks == (0, 5, 5)
        assert not engine.hooks
        for _ in range(2):
            x.grad = None
            model(x, 1, engine).sum().backward()
            engine.step()
        assert not torch.equal(model(x, 1, engine), nn.functional.linear(x, model.packed[1]))
        assert torch.equal(model(x, 2, engine), nn.functional.linear(x, model.packed[2]))
        assert not torch.equal(x.grad, model.packed[1].sum(0).expand_as(x))
        with pytest.raises(KeyError):
            engine.adapt("missing", x, x)

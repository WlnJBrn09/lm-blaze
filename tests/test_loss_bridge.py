import ctypes as C
import math

import pytest
import torch
from lm_blaze import Blaze, _lib, _Tokens
from safetensors.torch import load_file
from torch import nn

torch.set_num_threads(1)


def test_token_loss_weight_scale_and_c_abi_errors():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3))
    with Blaze(model, task="test") as engine:
        for rows in (1, 4):
            logits = torch.randn(rows, 7, requires_grad=True)
            labels = torch.randint(7, (rows,))
            ref_logits = logits.detach().clone().requires_grad_(True)
            expected_ce = nn.functional.cross_entropy(ref_logits, labels, reduction="none")
            for weight in (None, 1.0, 0.25, 2.5):
                loss, grad = engine.token_loss(logits, labels, weight=weight)
                scale = 1.0 / rows if weight is None else weight
                ref_loss = (expected_ce * scale).sum()
                (ref_grad,) = torch.autograd.grad(ref_loss, ref_logits, retain_graph=True)
                torch.testing.assert_close(loss, ref_loss.detach(), atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(grad, ref_grad, atol=1e-5, rtol=1e-5)
                # Every row's gradient sums to zero.
                assert grad.sum(-1).abs().max() < 1e-5

        # Direct C ABI: valid sum scaled by weight, then failing inputs.
        logits = torch.tensor([0.2, -0.5, 0.7, 0.1, 0.3, -0.2, 0.4, 0.5], dtype=torch.float32)
        labels = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
        grad = torch.empty_like(logits)
        loss = torch.empty((), dtype=torch.float32)
        tokens = _Tokens(
            4,
            2,
            logits.data_ptr(),
            labels.data_ptr(),
            None,
            None,
            0.0,
            0.25,
            loss.data_ptr(),
            grad.data_ptr(),
        )
        assert _lib.blaze_token_loss(engine.handle, C.byref(tokens)) == 0
        ce = nn.functional.cross_entropy(logits.view(4, 2), labels, reduction="sum")
        torch.testing.assert_close(loss, ce * 0.25, atol=1e-5, rtol=1e-5)

        def call(tokens):
            assert _lib.blaze_token_loss(engine.handle, C.byref(tokens)) == -1
            return _lib.blaze_error().decode()

        def base_tokens(**changes):
            fields = {
                "rows": 1,
                "vocab": 2,
                "logits": logits.data_ptr(),
                "labels": labels.data_ptr(),
                "old_logp": None,
                "advantages": None,
                "clip": 0.0,
                "weight": 1.0,
                "loss": loss.data_ptr(),
                "grad": grad.data_ptr(),
            }
            fields.update(changes)
            return _Tokens(**fields)

        assert "invalid token dimensions" in call(base_tokens(rows=0))
        assert "invalid token dimensions" in call(base_tokens(vocab=0))
        assert "invalid loss buffers" in call(base_tokens(weight=0.0))
        assert "invalid loss buffers" in call(base_tokens(weight=float("nan")))
        assert "invalid loss buffers" in call(base_tokens(logits=None))
        assert "policy buffers" in call(base_tokens(old_logp=labels.data_ptr()))
        bad = torch.tensor([-1, 0], dtype=torch.int64)
        assert "invalid label" in call(base_tokens(labels=bad.data_ptr()))
        nan_logits = torch.tensor([float("nan"), 0.0], dtype=torch.float32)
        assert "invalid label" in call(base_tokens(logits=nan_logits.data_ptr()))
    with Blaze(model, task="test", objective="rl") as engine:
        old = torch.tensor([-1.0], dtype=torch.float32)
        adv = torch.tensor([1.0], dtype=torch.float32)
        logits = torch.tensor([0.2, -0.5], dtype=torch.float32)
        labels = torch.tensor([0], dtype=torch.int64)
        grad = torch.empty_like(logits)
        loss = torch.empty((), dtype=torch.float32)
        tokens = _Tokens(
            1,
            2,
            logits.data_ptr(),
            labels.data_ptr(),
            old.data_ptr(),
            adv.data_ptr(),
            0.2,
            1.0,
            loss.data_ptr(),
            grad.data_ptr(),
        )
        assert _lib.blaze_token_loss(engine.handle, C.byref(tokens)) == 0
        # Missing policy buffers and out-of-range clip fail cleanly.
        tokens.old_logp = None
        assert _lib.blaze_token_loss(engine.handle, C.byref(tokens)) == -1
        tokens.old_logp = old.data_ptr()
        tokens.advantages = None
        assert _lib.blaze_token_loss(engine.handle, C.byref(tokens)) == -1
        tokens.advantages = adv.data_ptr()
        tokens.clip = 1.0
        assert _lib.blaze_token_loss(engine.handle, C.byref(tokens)) == -1


def test_rl_extremes_and_quadrants():
    torch.manual_seed(2)
    model = nn.Sequential(nn.Linear(4, 3))
    with Blaze(model, task="test", objective="rl") as engine:
        logits = torch.tensor(
            [[0.3, -0.4, 0.1], [1.0, 0.0, -1.0], [-0.2, 0.5, 0.0], [0.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        labels = torch.tensor([0, 2, 1, 0])
        logp = logits.log_softmax(-1)[torch.arange(4), labels]
        for ratio in (0.5, 0.75, 1.0, 1.25, 1.5):
            for adv in (1.0, -1.0, 0.0):
                old = (logp - math.log(ratio)).clamp(max=0.0)
                loss, grad = engine.token_loss(
                    logits, labels, old_logp=old, advantages=torch.tensor(adv), clip=0.2
                )
                xr = logits.clone().requires_grad_(True)
                lr = xr.log_softmax(-1)[torch.arange(4), labels]
                r = (lr - old).exp()
                ref = -torch.minimum(r * adv, r.clamp(0.8, 1.2) * adv).mean()
                (ref_grad,) = torch.autograd.grad(ref, xr)
                torch.testing.assert_close(loss, ref.detach(), atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(grad, ref_grad, atol=2e-5, rtol=2e-5)

        # Saturated clipped branches stay finite when exp overflows or the raw
        # product overflows, and zero advantage cannot leak NaN.
        ones = torch.zeros(2, 4)
        labels = torch.tensor([0, 3])
        for adv, expected in [(1.0, -1.2), (2.0, -2.4), (0.0, 0.0), (-1.0, None)]:
            kwargs = {"old_logp": torch.full((2,), -1000.0), "advantages": torch.tensor(adv)}
            if expected is None:
                with pytest.raises(RuntimeError, match="overflow"):
                    engine.token_loss(ones, labels, **kwargs)
                continue
            loss, grad = engine.token_loss(ones, labels, **kwargs)
            torch.testing.assert_close(loss, torch.tensor(expected), atol=1e-5, rtol=1e-5)
            assert torch.equal(grad, torch.zeros_like(grad))
        # Finite huge ratio whose raw product overflows remains on the clipped branch.
        tiny = torch.zeros(1, 2)
        old = torch.tensor([-math.log(2.0) - 88.5])
        loss, grad = engine.token_loss(
            tiny, torch.tensor([0]), old_logp=old, advantages=torch.tensor(2.0), clip=0.2
        )
        torch.testing.assert_close(loss, torch.tensor(-2.4), atol=1e-4, rtol=1e-4)
        assert torch.equal(grad, torch.zeros_like(grad))
        # Zero advantage with a moderate ratio and invalid policy inputs.
        loss, grad = engine.token_loss(
            tiny, torch.tensor([0]), old_logp=torch.tensor([-1.0]), advantages=torch.tensor(0.0)
        )
        assert loss.item() == 0.0 and torch.equal(grad, torch.zeros_like(grad))
        for kwargs in [
            {"old_logp": torch.tensor([0.1]), "advantages": torch.tensor(1.0)},
            {"old_logp": torch.tensor([float("nan")]), "advantages": torch.tensor(1.0)},
            {"old_logp": torch.tensor([-1.0]), "advantages": torch.tensor(float("nan"))},
            {"old_logp": torch.tensor([-1.0]), "advantages": torch.tensor(1.0), "clip": 1.0},
        ]:
            with pytest.raises(RuntimeError):
                engine.token_loss(tiny, torch.tensor([0]), **kwargs)


def _shared_reference(model, state, ranks, shapes, scale, calls, x, upstream):
    params = []
    layers = []
    for i, (d, o) in enumerate(shapes):
        r = ranks[i]
        w = state[f"site.{i}"][0]
        a = w[: r * d].view(r, d).clone().requires_grad_(True)
        b = w[r * d : r * d + r * o].view(r, o).clone().requires_grad_(True)
        e = w[r * d + r * o :].clone().requires_grad_(True)
        params.append((a, b, e))
        layers.append((d, o))

    def add_delta(inp, site, base):
        a, b, e = params[site]
        return base + (((inp @ a.T) * (scale * e)) @ b).to(base.dtype)

    h = nn.functional.linear(x, model.l1.weight)
    h = add_delta(x, 0, h)
    h = torch.tanh(h)
    for _ in range(calls):
        inner = torch.tanh(h)
        base = nn.functional.linear(inner, model.l2.weight)
        h = h + 0.1 * add_delta(inner, 1, base)
    out = nn.functional.linear(h, model.l3.weight)
    out = add_delta(h, 2, out)
    loss = (out**2 * upstream).sum()
    return out, loss, params


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("calls", [1, 3])
def test_bridge_gradients_shared_layers_nonlinear_loss(cache, calls, tmp_path):
    torch.manual_seed(5)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(6, 8, bias=False)
            self.l2 = nn.Linear(8, 8, bias=False)
            self.l3 = nn.Linear(8, 5, bias=False)

        def forward(self, x):
            h = torch.tanh(self.l1(x))
            for _ in range(calls):
                h = h + 0.1 * self.l2(torch.tanh(h))
            return self.l3(h)

    model = Model()
    # Mixed original requires_grad flags must be restored exactly on exit.
    original_flags = {name: p.requires_grad for name, p in model.named_parameters()}
    model.l2.weight.requires_grad_(False)
    original_flags["l2.weight"] = False
    original_weights = {name: p.detach().clone() for name, p in model.named_parameters()}
    # Non-contiguous 3D input.
    x = torch.randn(3, 2, 6).transpose(0, 1).detach().requires_grad_(True)
    assert not x.is_contiguous()
    upstream = torch.randn(2, 3, 5)
    cfg = {
        "task": "test",
        "initial_rank": 4,
        "alpha": 3.0,
        "steps": 5,
        "warmup": 2,
        "final_steps": 1,
        "interval": 1,
        "orthogonal": 0.0,
        "max_sites": 3,
        "cache": cache,
    }
    with Blaze(model, **cfg) as blaze:
        with blaze.probe("target"):
            (model(x) ** 2).sum().backward()
        blaze.select()
        assert blaze.ranks == (4, 4, 4)
        path = tmp_path / "state.safetensors"
        blaze.save(path)
        state = load_file(path)
        shapes = [(6, 8), (8, 8), (8, 5)]
        xr = x.detach().clone().requires_grad_(True)
        yref, lref, params = _shared_reference(
            model, state, blaze.ranks, shapes, 3.0 / 4, calls, xr, upstream
        )
        x.grad = None
        y = model(x)
        assert y.shape == (2, 3, 5)
        loss = (y**2 * upstream).sum()
        loss.backward()
        torch.testing.assert_close(y, yref, atol=2e-5, rtol=2e-4)
        flat = [t for triple in params for t in triple]
        grads = torch.autograd.grad(lref, [xr] + flat)
        torch.testing.assert_close(x.grad, grads[0], atol=2e-5, rtol=2e-4)
        packet, used = blaze.gradient_packet()
        assert used.tolist() == [1, 1, 1]
        refs = grads[1:]
        offset = 0
        for ref, tensor in zip(refs, [t for triple in params for t in triple]):
            got = packet[offset : offset + tensor.numel()].view_as(tensor)
            offset += tensor.numel()
            torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-4)
        assert offset == len(packet)
        blaze.step()
    for name, p in model.named_parameters():
        assert p.requires_grad == original_flags[name]
        torch.testing.assert_close(p, original_weights[name], rtol=0, atol=0)
    assert not model.l1._forward_hooks and not model.l2._forward_hooks


def test_probe_cleanup_shared_and_dormant_sites():
    print_rank = None
    torch.manual_seed(7)

    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4, bias=False)
            self.b = nn.Linear(4, 4, bias=False)
            self.c = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            first = self.a(x) + self.a(0.5 * x)
            return first, self.b(x), self.c(x)

    model = Branch()
    x = torch.randn(3, 4)
    with Blaze(
        model,
        task="test",
        max_sites=3,
        initial_rank=3,
        steps=4,
        warmup=1,
        final_steps=1,
        interval=1,
        lr=0.01,
    ) as blaze:
        # Exceptions and nested probes leave the outer probe state intact.
        with pytest.raises(ValueError, match="boom"), blaze.probe("target"):
            raise ValueError("boom")
        assert blaze.reference is None
        with blaze.probe("target"):
            with pytest.raises(RuntimeError, match="one batch"), blaze.probe("target"):
                pass
            ya, yb, yc = model(x)
            (ya.sum() + yb.sum() + yc.sum()).backward()
        assert blaze.reference is None
        assert blaze.info()["report"]["allocations"][0]["target_calls"] == 2
        # Select before probing fails and leaves the engine unselected.
        with Blaze(nn.Sequential(nn.Linear(4, 3)), task="test") as fresh:
            with pytest.raises(RuntimeError, match="no nonzero target"):
                fresh.select()
            assert not fresh.selected
        blaze.select()
        assert all(blaze.ranks)
        print_rank = tuple(blaze.ranks)
        # Only branch a's output is used: b and c run forward hooks but never backward.
        ya, yb, yc = model(x)
        ya.square().sum().backward()
        blaze.step()
        allocations = blaze.info()["report"]["allocations"]
        steps = [a["optimizer_steps"] for a in allocations]
        assert steps[0] == 1 and steps[1] == 0 and steps[2] == 0, steps
        with pytest.raises(RuntimeError, match="successful backward"):
            blaze.step()
        ya, yb, yc = eval_no_grad(model, x, blaze)
        base_b = model.b(x).detach()
        torch.testing.assert_close(yb, base_b)
        torch.testing.assert_close(yc, model.c(x).detach())
    assert not model.a._forward_hooks and not model.b._forward_hooks
    assert all(p.requires_grad for p in model.parameters())
    assert print_rank == (3, 3, 3)


@torch.no_grad()
def eval_no_grad(model, x, blaze):
    return model(x)


def test_probe_allows_inplace_residual_updates():
    class InPlace(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)
            self.b = nn.Linear(4, 4)

        def forward(self, x):
            h = self.a(x)
            h += 0.1
            h = self.b(h)
            h += 1.0
            return h

    torch.manual_seed(4)
    model = InPlace()
    x = torch.randn(2, 4)
    with Blaze(
        model,
        task="target",
        max_sites=2,
        initial_rank=2,
        steps=3,
        warmup=1,
        final_steps=1,
        interval=1,
    ) as blaze:
        with blaze.probe("target"):
            loss = model(x).square().sum()
            loss.backward()
        rms = []
        h = nn.functional.linear(x, model.a.weight, model.a.bias) + 0.1
        out = nn.functional.linear(h, model.b.weight, model.b.bias) + 1.0
        g_b = 2 * out
        g_a = g_b @ model.b.weight
        for inp, grad in [(x, g_a), (h, g_b)]:
            rms.append((inp.square().mean(-1) * grad.square().mean(-1)).mean().sqrt().item())
        report = blaze.select()
        torch.testing.assert_close(
            [a["target_rms"] for a in report["allocations"]], rms, rtol=1e-5, atol=1e-6
        )
        assert [a["target_calls"] for a in report["allocations"]] == [1, 1]
        model(x).square().sum().backward()
        blaze.step()
    assert all(p.requires_grad for p in model.parameters())

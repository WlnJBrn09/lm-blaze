"""Optional host bridge for PyTorch models. Blaze owns all adapter state."""

import ctypes as C
import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.autograd.function import once_differentiable


class _Tokens(C.Structure):
    _fields_ = [
        ("rows", C.c_size_t),
        ("vocab", C.c_size_t),
        ("logits", C.c_void_p),
        ("labels", C.c_void_p),
        ("old_logp", C.c_void_p),
        ("advantages", C.c_void_p),
        ("clip", C.c_float),
        ("weight", C.c_float),
        ("loss", C.c_void_p),
        ("grad", C.c_void_p),
    ]


def _library():
    path = Path(__file__).resolve().parents[1] / "target/release/liblm_blaze.so"
    # Hold the GIL across calls. A native handle cannot execute concurrently.
    lib = C.PyDLL(os.environ.get("BLAZE_LIB", path))
    p, s, i, z = C.c_void_p, C.c_char_p, C.c_int32, C.c_size_t
    for name, ret, args in [
        ("error", s, []),
        ("new", p, [s, p]),
        ("load", p, [s, i, p]),
        ("free", None, [p]),
        ("info", s, [p]),
        ("is_target", i, [p, s]),
        ("rank", i, [p, z]),
        ("observe", i, [p, z, i, z, p, p]),
        ("select", i, [p]),
        ("calibration", s, [p]),
        ("select_from", i, [p, s]),
        ("select_pooled", i, [p, s]),
        ("gradient_len", C.c_int64, [p]),
        ("pack_gradients", i, [p, p, z, p, z]),
        ("replace_gradients", i, [p, p, z, p, z]),
        ("token_loss", i, [p, C.POINTER(_Tokens)]),
        ("forward", i, [p, z, z, p, p, p]),
        ("backward", i, [p, z, z, p, p, p, p]),
        ("step", i, [p]),
        ("sync", i, [p]),
        ("save", i, [p, s]),
        ("export", i, [p, s, s]),
    ]:
        f = getattr(lib, "blaze_" + name)
        f.argtypes, f.restype = args, ret
    return lib


_lib = _library()


def _check(result):
    if result == -1 or result is None:
        raise RuntimeError(_lib.blaze_error().decode())
    return result


def _bytes(text):
    data = str(text).encode()
    if b"\0" in data:
        raise ValueError("embedded NUL")
    return data


def _conv1d(module):
    return type(module).__name__ == "Conv1D" and type(module).__module__.startswith(
        "transformers."
    )


def discover(model, *, peft_compatible=True):
    """Return {path: (input,output)}. Pass a custom mapping for other projections."""
    sites = {}
    model_type = getattr(getattr(model, "config", None), "model_type", "")
    mamba = model_type in {"mamba", "mamba2", "falcon_mamba", "falcon_h1", "nemotron_h"}
    for name, module in model.named_modules():
        if not name:
            continue
        # PEFT refuses these sites for Mamba, whose fused paths can bypass them.
        if peft_compatible and mamba and name.split(".")[-1] in {"out_proj", "conv1d"}:
            continue
        if isinstance(module, nn.Linear):
            sites[name] = module.in_features, module.out_features
        elif _conv1d(module):
            sites[name] = tuple(module.weight.shape)
    return sites


def _layout(sites, splits):
    if not isinstance(splits, dict) or splits.keys() - sites.keys():
        raise ValueError("splits must map existing module paths to output widths")
    layout = []
    for name, (d, o) in sites.items():
        if name not in splits:
            layout.append({"name": name, "input": d, "output": o})
            continue
        widths = splits[name]
        if (
            not isinstance(widths, (list, tuple))
            or not widths
            or not all(type(w) is int and w > 0 for w in widths)
            or sum(widths) != o
        ):
            raise ValueError(f"split widths must partition the output of {name}")
        start = 0
        for width in widths:
            layout.append(
                {
                    "name": f"{name}[{start}..{start + width}]",
                    "input": d,
                    "output": width,
                    "slice": {"module": name, "start": start, "total": o},
                }
            )
            start += width
    return layout


class _Probe(torch.autograd.Function):
    """Make a frozen output non-leaf so downstream in-place updates work during probes."""

    @staticmethod
    def forward(ctx, y, anchor):
        return y.clone()

    @staticmethod
    def backward(ctx, dy):
        return None, None


class _Delta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, anchor, engine, site):
        ctx.engine, ctx.site, ctx.version = engine, site, engine.version
        tape = None
        if engine.cache and engine.version < engine.config["steps"]:
            tape = x.new_empty((x.numel() // x.size(-1), engine.ranks[site]))
        ctx.save_for_backward(x, tape)
        out = x.new_empty((*x.shape[:-1], engine.shapes[site][1]))
        engine._check_stream()
        _check(
            _lib.blaze_forward(
                engine.handle,
                site,
                x.numel() // x.size(-1),
                x.data_ptr(),
                out.data_ptr(),
                None if tape is None else tape.data_ptr(),
            )
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        b, site = ctx.engine, ctx.site
        if b.version != ctx.version:
            raise RuntimeError("cannot reuse a graph after a Blaze optimizer step")
        b._check_stream()
        x, tape = ctx.saved_tensors
        dy = b._tensor(dy)
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        _check(
            _lib.blaze_backward(
                b.handle,
                site,
                x.numel() // x.size(-1),
                x.data_ptr(),
                dy.data_ptr(),
                None if dx is None else dx.data_ptr(),
                None if tape is None else tape.data_ptr(),
            )
        )
        return dx, None, None, None


class Blaze:
    """Attach to one model and one device. Use as a context manager."""

    def __init__(
        self, model, *, sites=None, splits=None, checkpoint=None, cache=True, manual=False, **config
    ):
        self.handle = None
        self.hooks = []
        self.manual = manual
        self.attached = {}
        self.previous = []
        self.reference = None
        self.cache = cache
        first = next(model.parameters(), None)
        if first is None:
            first = next(model.buffers(), None)
        if first is None:
            self.device = (
                torch.device("cuda", torch.cuda.current_device())
                if config.get("device", "cpu").startswith("cuda")
                else torch.device("cpu")
            )
        else:
            self.device = first.device
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("expected CPU or CUDA")
        self.stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self._check_stream()
        default = "cuda-bf16" if self.stream is not None else "cpu"
        backend = config.pop("device", default)
        devices = ("cpu", "cuda-f32", "cuda-bf16")
        if backend not in devices or (backend == "cpu") != (self.device.type == "cpu"):
            raise ValueError("device must match the host model")
        self.dtype = torch.bfloat16 if backend == "cuda-bf16" else torch.float32
        self.anchor = torch.empty((), device=self.device, requires_grad=True)
        self.model = model
        sites = discover(model) if sites is None else sites
        layout = _layout(sites, {} if splits is None else splits)
        stream = self.stream.cuda_stream if self.stream is not None else None
        if checkpoint is None:
            spec = dict(config, sites=layout, device=backend)
            self.handle = _check(_lib.blaze_new(json.dumps(spec).encode(), stream))
        else:
            if config:
                raise ValueError("resume restores hyperparameters from the checkpoint")
            self.handle = _check(
                _lib.blaze_load(_bytes(checkpoint), devices.index(backend), stream)
            )
        try:
            meta = self.info()
            self.config = meta["config"]
            if checkpoint is not None:
                # Verify every restored site against the host modules, including
                # partition widths. Extra frozen projections (such as an output
                # head excluded during training) are allowed to remain unadapted.
                host_sites = layout
                if splits is None:
                    restored = {}
                    for entry in self.config["sites"]:
                        if "slice" in entry:
                            module = entry["slice"]["module"]
                            restored.setdefault(module, []).append(entry["output"])
                    host_sites = _layout(sites, restored)
                position = 0
                for entry in self.config["sites"]:
                    try:
                        position = host_sites.index(entry, position) + 1
                    except ValueError:
                        raise ValueError("checkpoint site layout differs from model") from None
                layout = self.config["sites"]
            self.names = [entry["name"] for entry in layout]
            self.shapes = tuple((entry["input"], entry["output"]) for entry in layout)
            self.modules = {}
            for i, entry in enumerate(layout):
                name = entry.get("slice", {}).get("module", entry["name"])
                self.modules.setdefault(name, []).append(i)
            self.version = meta["report"]["step"]
            self.previous = [(p, p.requires_grad) for p in model.parameters()]
            model.requires_grad_(False)
            self.selected = checkpoint is not None
            self._install()
        except BaseException:
            self.close()
            raise

    def _check_stream(self):
        if self.stream is not None and (
            torch.cuda.current_device() != self.device.index
            or torch.cuda.current_stream() != self.stream
        ):
            raise RuntimeError("use the same CUDA device and stream for the entire session")

    def _tensor(self, x):
        if x.device != self.device or not x.is_floating_point() or x.layout != torch.strided:
            raise ValueError("expected a floating-point strided tensor on the model device")
        return x.to(self.dtype).resolve_neg().contiguous()

    def info(self):
        return json.loads(_check(_lib.blaze_info(self.handle)))

    def is_target(self, label):
        return bool(_check(_lib.blaze_is_target(self.handle, _bytes(label))))

    @contextmanager
    def probe(self, label):
        """Run forward and backward inside this context. Other labels form the reference."""
        if self.selected or self.reference is not None:
            raise RuntimeError("probe before selecting, one batch at a time")
        self.reference = not self.is_target(label)
        try:
            yield
        finally:
            self.reference = None

    def _install(self):
        shared = {}
        if not self.manual:
            for name in self.modules:
                module = self.model.get_submodule(name)
                if id(module) in shared:
                    raise ValueError(
                        f"sites {shared[id(module)]!r} and {name!r} refer to the same "
                        "shared module; list each shared module once"
                    )
                shared[id(module)] = name
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.attached.clear()
        self.ranks = tuple(_check(_lib.blaze_rank(self.handle, i)) for i in range(len(self.names)))
        for name, ids in self.modules.items():
            if self.selected and not any(self.ranks[i] for i in ids):
                continue
            if self.manual:
                self.attached[name] = self._wrap(name, ids)
                continue
            module = self.model.get_submodule(name)
            self.hooks.append(module.register_forward_hook(self._wrap(name, ids), with_kwargs=True))

    def adapt(self, name, x, base):
        """Instrument a functional projection, including packed or routed experts.

        With manual=True, call immediately after computing the frozen base output.
        A module name is only a stable identifier and need not exist on the host.
        """
        if not self.manual or not self.handle:
            raise RuntimeError("adapt requires a live manual=True host")
        if name not in self.modules:
            raise KeyError(name)
        fn = self.attached.get(name)
        return base if fn is None else fn(None, (x,), {}, base)

    def _wrap(self, name, ids):
        d = self.shapes[ids[0]][0]
        widths = tuple(self.shapes[i][1] for i in ids)
        o = sum(widths)
        active = tuple(self.ranks[i] > 0 for i in ids)

        def hook(module, args, kwargs, y):
            if not self.selected and self.reference is None:
                return y
            x = args[0] if args else kwargs.get("input", kwargs.get("hidden_states"))
            if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
                raise TypeError(f"{name} requires a tensor input and tensor output")
            if (
                x.ndim < 1
                or x.size(-1) != d
                or y.shape != (*x.shape[:-1], o)
                or y.device != self.device
                or not y.is_floating_point()
            ):
                raise ValueError(f"incompatible affine site {name}")
            if x.numel() == 0:
                return y
            if self.selected:
                a = self._tensor(x)
                if len(ids) == 1:
                    return y + _Delta.apply(a, self.anchor, self, ids[0]).to(y.dtype)
                parts = []
                for i, use, part in zip(ids, active, y.split(widths, dim=-1)):
                    if use:
                        part = part + _Delta.apply(a, self.anchor, self, i).to(y.dtype)
                    parts.append(part)
                return torch.cat(parts, dim=-1)
            if not torch.is_grad_enabled():
                raise RuntimeError("calibration needs autograd, disable activation checkpointing")
            if not y.requires_grad:
                # A requiring leaf rejects in-place residual updates used by some hosts.
                y = _Probe.apply(y, self.anchor)
            ref = self.reference
            x = x.detach()

            def observe(dy):
                self._check_stream()
                a = self._tensor(x)
                parts = (dy,) if len(ids) == 1 else dy.split(widths, dim=-1)
                for i, part in zip(ids, parts):
                    g = self._tensor(part)
                    _check(
                        _lib.blaze_observe(
                            self.handle, i, ref, a.numel() // d, a.data_ptr(), g.data_ptr()
                        )
                    )

            y.register_hook(observe)
            return y

        return hook

    def calibration(self):
        """Return aggregate site measurements before choosing an allocation."""
        self._check_stream()
        return json.loads(_check(_lib.blaze_calibration(self.handle)))

    def select(self, profile=None, *, pooled=False):
        self._check_stream()
        if profile is None:
            _check(_lib.blaze_select(self.handle))
        else:
            select = _lib.blaze_select_pooled if pooled else _lib.blaze_select_from
            _check(select(self.handle, json.dumps(profile, allow_nan=False).encode()))
        self.selected = True
        self._install()
        return self.info()["report"]

    def gradient_packet(self):
        """Pack FP32 gradients on-device and return a CPU participation mask."""
        self._check_stream()
        size = _check(_lib.blaze_gradient_len(self.handle))
        data = torch.empty(size, dtype=torch.float32, device=self.device)
        flags = torch.empty(len(self.names), dtype=torch.uint8, device="cpu")
        _check(
            _lib.blaze_pack_gradients(
                self.handle, data.data_ptr(), size, flags.data_ptr(), len(flags)
            )
        )
        return data, flags

    def replace_gradients(self, data, flags):
        """Import a mean gradient and elementwise maximum participation flags."""
        self._check_stream()
        if (
            data.device != self.device
            or data.dtype != torch.float32
            or data.ndim != 1
            or flags.device.type != "cpu"
            or flags.dtype != torch.uint8
            or flags.shape != (len(self.names),)
            or data.layout != torch.strided
            or flags.layout != torch.strided
        ):
            raise ValueError("expected a device FP32 vector and CPU uint8 flags")
        data = data.resolve_neg().contiguous()
        flags = flags.resolve_neg().contiguous()
        _check(
            _lib.blaze_replace_gradients(
                self.handle, data.data_ptr(), len(data), flags.data_ptr(), len(flags)
            )
        )

    def step(self):
        self._check_stream()
        _check(_lib.blaze_step(self.handle))
        self.version += 1
        cfg = self.config
        end = cfg["steps"] - cfg["final_steps"]
        if self.version == end or (
            not cfg["regrow"]
            and cfg["warmup"] < self.version < end
            and (self.version - cfg["warmup"]) % cfg["interval"] == 0
        ):
            self._install()

    @torch.no_grad()
    def token_loss(self, logits, labels, *, old_logp=None, advantages=None, clip=0.2, weight=None):
        """Return detached loss and logit gradient, ready for logits.backward(grad).

        Use weight=1 to sum, or omit weight for a mean over shifted labels.
        """
        self._check_stream()
        if logits.ndim != 2 or not logits.numel() or logits.dtype != self.dtype:
            raise ValueError("expected a nonempty [tokens,vocab] matrix of the engine dtype")
        n, vocab = logits.shape
        if labels.shape != (n,) or labels.dtype != torch.long or labels.layout != torch.strided:
            raise ValueError("labels must be a vector of token IDs with dtype int64")
        x = self._tensor(logits)
        labels = labels.to(self.device).resolve_neg().contiguous()
        if self.config["objective"] == "rl":
            if (
                old_logp is None
                or advantages is None
                or old_logp.shape != (n,)
                or advantages.shape not in [(), (n,)]
            ):
                raise ValueError("expected old_logp and scalar or per-token advantages")
            old_logp = old_logp.to(self.device, torch.float32).resolve_neg().contiguous()
            advantages = (
                advantages.to(self.device, torch.float32).expand(n).resolve_neg().contiguous()
            )
        elif old_logp is not None or advantages is not None:
            raise ValueError("SFT does not take policy buffers")
        grad = torch.empty_like(x)
        loss = torch.empty((), device=self.device, dtype=torch.float32)
        batch = _Tokens(
            n,
            vocab,
            x.data_ptr(),
            labels.data_ptr(),
            None if old_logp is None else old_logp.data_ptr(),
            None if advantages is None else advantages.data_ptr(),
            clip,
            1 / n if weight is None else weight,
            loss.data_ptr(),
            grad.data_ptr(),
        )
        _check(_lib.blaze_token_loss(self.handle, C.byref(batch)))
        return loss, grad

    def synchronize(self):
        """Surface asynchronous CUDA errors, including nonfinite optimizer updates."""
        self._check_stream()
        _check(_lib.blaze_sync(self.handle))

    def save(self, path):
        self._check_stream()
        _check(_lib.blaze_save(self.handle, _bytes(path)))

    def export(self, path, base_model=""):
        self._check_stream()
        conv1d = False
        if not self.manual:
            report = self.info()["report"]
            ranks = [a["rank"] for a in report["allocations"]]
            active = [name for name, ids in self.modules.items() if any(ranks[i] for i in ids)]
            paths = {}
            for module_name, module in self.model.named_modules(remove_duplicate=False):
                if module_name:
                    paths.setdefault(id(module), []).append(module_name)
            flags = []
            for name in active:
                module = self.model.get_submodule(name)
                shared = paths.get(id(module), [])
                if len(shared) > 1:
                    raise ValueError(
                        f"cannot export a PEFT adapter for shared module {name!r} "
                        f"reachable at {shared}; use a native checkpoint"
                    )
                flags.append(
                    bool(getattr(module, "fan_in_fan_out", False)) or _conv1d(module)
                )
            conv1d = bool(flags) and all(flags)
        _check(_lib.blaze_export(self.handle, _bytes(path), _bytes(base_model)))
        if conv1d:
            config_path = Path(path) / "adapter_config.json"
            adapter = json.loads(config_path.read_text())
            adapter["fan_in_fan_out"] = True
            config_path.write_text(json.dumps(adapter, indent=2) + "\n")

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.attached.clear()
        for param, flag in self.previous:
            param.requires_grad_(flag)
        self.previous.clear()
        if self.handle:
            if self.stream is not None:
                with torch.cuda.device(self.device):
                    _lib.blaze_free(self.handle)
            else:
                _lib.blaze_free(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

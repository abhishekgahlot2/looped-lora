"""LoRA loop architectures for Qwen3.5-9B, within the all-layer adapter's budget of 3,670,016 trainable parameters.
Adapters sit on every layer around a looped block. Each pass gets its own rank-mixing matrix and pass embedding.
Re-injection and damped writes are learned, and a tail runner gives a loss after every pass."""
import copy
import math
from dataclasses import dataclass, field

import torch
from torch import nn

TARGETS = {"mlp": ("gate_proj", "up_proj", "down_proj"), "linear_attn": ("out_proj",), "self_attn": ("o_proj",)}
MIXERS = ("linear_attn", "self_attn")
MAX_TRAINABLE = 3_670_016
SCALE = 2.0


def text_stack(model: nn.Module) -> nn.Module:
    return getattr(model.model, "language_model", model.model)


def mixer_of(layer: nn.Module) -> nn.Module:
    return layer._modules.get("linear_attn") or layer._modules.get("self_attn")


def shallow_copy_layer(layer: nn.Module, idx: int) -> nn.Module:
    new = copy.copy(layer)
    new._modules = dict(layer._modules)
    for name in ("self_attn", "linear_attn"):
        if hasattr(layer, name):
            sub = copy.copy(getattr(layer, name))
            sub._modules = dict(getattr(layer, name)._modules)
            sub.layer_idx = idx
            new._modules[name] = sub
    if hasattr(layer, "layer_idx"):
        new.layer_idx = idx
    return new


class LoRALinear(nn.Module):
    """Standard FP32 LoRA, optionally with per-pass rank-mixing matrices M (P, r, r) initialized to I_r."""

    def __init__(self, base: nn.Linear, r: int, scale: float, max_passes: int = 1, pass_mix: bool = False):
        super().__init__()
        self.base, self.r, self.scale = base, r, scale
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        if pass_mix and max_passes > 1:
            eye = torch.eye(r, device=dev, dtype=torch.float32).unsqueeze(0).repeat(max_passes, 1, 1)
            self.M = nn.Parameter(eye)
        else:
            self.M = None

    def forward_pass(self, x: torch.Tensor, pass_idx: int) -> torch.Tensor:
        h = x.float() @ self.A.t()
        if self.M is not None:
            h = h @ self.M[pass_idx]
        return self.base(x) + (h @ self.B.t() * self.scale).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_pass(x, 0)


class PassLoRAView(nn.Module):
    """Lightweight view selecting pass_idx on a shared LoRALinear without duplicating parameters."""

    def __init__(self, shared: LoRALinear, pass_idx: int):
        super().__init__()
        self.shared = shared
        self.pass_idx = pass_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared.forward_pass(x, self.pass_idx)


def wrap_layer_lora(base_layer: nn.Module, pos: int, r: int, scale: float, max_passes: int = 1,
                    pass_mix: bool = False, extra_attn_qkv_r: int = 0) -> tuple[nn.Module, dict]:
    """Create visit 1 of `base_layer` with LoRA; returns (visit_layer, shared_lora_map)."""
    v = shallow_copy_layer(base_layer, pos)
    shared = {}
    if r > 0:
        mlp = copy.copy(base_layer.mlp)
        mlp._modules = dict(base_layer.mlp._modules)
        for n in TARGETS["mlp"]:
            mod = LoRALinear(base_layer.mlp._modules[n], r, scale, max_passes=max_passes, pass_mix=pass_mix)
            mlp._modules[n] = PassLoRAView(mod, 0) if (pass_mix and max_passes > 1) else mod
            shared[("mlp", n)] = mod
        v._modules["mlp"] = mlp
        for name in MIXERS:
            if name in v._modules:
                for n in TARGETS[name]:
                    mod = LoRALinear(v._modules[name]._modules[n], r, scale, max_passes=max_passes, pass_mix=pass_mix)
                    v._modules[name]._modules[n] = PassLoRAView(mod, 0) if (pass_mix and max_passes > 1) else mod
                    shared[(name, n)] = mod
    if extra_attn_qkv_r > 0 and "self_attn" in v._modules:
        for n in ("q_proj", "k_proj", "v_proj"):
            mod = LoRALinear(v._modules["self_attn"]._modules[n], extra_attn_qkv_r, scale,
                             max_passes=max_passes, pass_mix=pass_mix)
            v._modules["self_attn"]._modules[n] = PassLoRAView(mod, 0) if (pass_mix and max_passes > 1) else mod
            shared[("self_attn", n)] = mod
    return v, shared


def wrap_layer_shared(base_layer: nn.Module, pos: int, shared: dict, pass_idx: int, pass_mix: bool = False) -> nn.Module:
    """Create repeat visit `pass_idx` (>=1) sharing LoRALinear modules from visit 1, with own cache slot `pos`."""
    v = shallow_copy_layer(base_layer, pos)
    if any(k[0] == "mlp" for k in shared):
        mlp = copy.copy(base_layer.mlp)
        mlp._modules = dict(base_layer.mlp._modules)
        for (sec, n), mod in shared.items():
            if sec == "mlp":
                mlp._modules[n] = PassLoRAView(mod, pass_idx) if pass_mix else mod
        v._modules["mlp"] = mlp
    for (sec, n), mod in shared.items():
        if sec in MIXERS and sec in v._modules:
            v._modules[sec]._modules[n] = PassLoRAView(mod, pass_idx) if pass_mix else mod
    return v


# --- Marker / Mixing Modules (all FP32 math, skip cleanly when rep > holder["depth"]) ---

class CondVisit(nn.Module):
    """Run inner layer only when rep <= holder['depth']; skips unused passes & cache slots completely."""

    def __init__(self, inner: nn.Module, holder: dict, rep: int):
        super().__init__()
        self.inner, self.holder, self.rep = inner, holder, rep

    def forward(self, hidden_states, *a, **k):
        if self.rep > self.holder["depth"]:
            return hidden_states
        return self.inner(hidden_states, *a, **k)


class SaveState(nn.Module):
    def __init__(self, holder: dict, key: str, rep: int = 1):
        super().__init__()
        self.holder, self.key, self.rep = holder, key, rep

    def forward(self, hidden_states, *a, **k):
        if self.rep <= self.holder["depth"]:
            self.holder[self.key] = hidden_states
        return hidden_states


class PassEmbed(nn.Module):
    """Zero-initialized learned vector added before pass `rep`, so each pass knows its step."""

    def __init__(self, holder: dict, rep: int, hidden: int, dev: torch.device):
        super().__init__()
        self.holder, self.rep = holder, rep
        self.e = nn.Parameter(torch.zeros(hidden, device=dev, dtype=torch.float32))

    def forward(self, hidden_states, *a, **k):
        if self.rep > self.holder["depth"]:
            return hidden_states
        return (hidden_states.float() + self.e).to(hidden_states.dtype)


class FixedReinject(nn.Module):
    def __init__(self, holder: dict, rep: int, w: float = 0.5):
        super().__init__()
        self.holder, self.rep, self.w = holder, rep, w

    def forward(self, hidden_states, *a, **k):
        if self.rep > self.holder["depth"]:
            return hidden_states
        h0 = self.holder["h0"].float()
        return ((1.0 - self.w) * hidden_states.float() + self.w * h0).to(hidden_states.dtype)


class LearnedReinject(nn.Module):
    """Per-channel learned re-injection weight w = sigmoid(gate_scale * g) between h_{rep-1} and h_0, in FP32."""

    def __init__(self, holder: dict, rep: int, hidden: int, dev: torch.device, w_init: float = 0.25,
                 gate_scale: float = 1.0):
        super().__init__()
        self.holder, self.rep, self.gate_scale = holder, rep, gate_scale
        logit = math.log(w_init / (1.0 - w_init)) / gate_scale
        self.g_ri = nn.Parameter(torch.full((hidden,), logit, device=dev, dtype=torch.float32))

    def forward(self, hidden_states, *a, **k):
        if self.rep > self.holder["depth"]:
            return hidden_states
        w = torch.sigmoid(self.gate_scale * self.g_ri)
        h0 = self.holder["h0"].float()
        x = (1.0 - w) * hidden_states.float() + w * h0
        self.holder[f"x{self.rep}"] = x.to(hidden_states.dtype)
        return self.holder[f"x{self.rep}"]


class DampedWrite(nn.Module):
    """Residual-delta step: h_rep = h_{rep-1} + alpha * (y_rep - x_rep), alpha = sigmoid(gate_scale * g_alpha) in FP32.
    Preserves accumulated state h_{rep-1} and writes a learned damped increment from visit `rep`."""

    def __init__(self, holder: dict, rep: int, hidden: int, dev: torch.device, alpha_init: float = 0.25,
                 use_x_ref: bool = False, gate_scale: float = 1.0):
        super().__init__()
        self.holder, self.rep, self.use_x_ref, self.gate_scale = holder, rep, use_x_ref, gate_scale
        logit = math.log(alpha_init / (1.0 - alpha_init)) / gate_scale
        self.g_alpha = nn.Parameter(torch.full((hidden,), logit, device=dev, dtype=torch.float32))

    def forward(self, hidden_states, *a, **k):
        if self.rep > self.holder["depth"]:
            return hidden_states
        prev = self.holder[f"h{self.rep - 1}"].float()
        ref = self.holder[f"x{self.rep}"].float() if (self.use_x_ref and f"x{self.rep}" in self.holder) else prev
        alpha = torch.sigmoid(self.gate_scale * self.g_alpha)
        out = prev + alpha * (hidden_states.float() - ref)
        return out.to(hidden_states.dtype)


class LoopResEntry(nn.Module):
    """LoopRes-style token-adaptive attention over all prior loop states [h_0, h_1, ..., h_{rep-1}] in FP32."""

    def __init__(self, holder: dict, rep: int, hidden: int, dev: torch.device):
        super().__init__()
        self.holder, self.rep, self.hidden = holder, rep, hidden
        self.q_loop = nn.Parameter(torch.zeros(hidden, device=dev, dtype=torch.float32))
        # Initialize bias to favor prev state (~0.70) and anchor h_0 (~0.20) smoothly
        b = torch.full((rep,), -1.5, device=dev, dtype=torch.float32)
        b[0] = 0.0
        b[rep - 1] = 1.2
        self.b_loop = nn.Parameter(b)

    def forward(self, hidden_states, *a, **k):
        if self.rep > self.holder["depth"]:
            return hidden_states
        states = torch.stack([self.holder[f"h{j}"].float() for j in range(self.rep)], dim=-2)  # (B, T, rep, H)
        normed = states * torch.rsqrt(states.pow(2).mean(-1, keepdim=True) + 1e-6)
        logits = (normed * self.q_loop).sum(-1) / math.sqrt(self.hidden) + self.b_loop  # (B, T, rep)
        w = torch.softmax(logits, dim=-1).unsqueeze(-1)
        out = (w * states).sum(dim=-2).to(hidden_states.dtype)
        self.holder[f"x{self.rep}"] = out
        return out


class ExitGate(nn.Module):
    """Reads the final output of the looped block. 'ramp' gives h_1 + a (h_P - h_1), with a ramped from 0 to 1 in
    training. 'direct' gives h_P. 'loopres' attends over [h_1..h_P], initialized to favor h_P."""

    def __init__(self, holder: dict, exit_mode: str = "direct", max_passes: int = 4,
                 hidden: int = 4096, dev: torch.device | None = None):
        super().__init__()
        self.holder = holder
        self.exit_mode = exit_mode
        self.a = 1.0
        self.hidden = hidden
        if exit_mode == "loopres":
            self.q_exit = nn.Parameter(torch.zeros(hidden, device=dev, dtype=torch.float32))
            # Favor the latest pass strongly at init, while still differentiable for earlier passes
            b = torch.linspace(-2.0, 1.0, max_passes, device=dev, dtype=torch.float32)
            self.b_exit = nn.Parameter(b)

    def forward(self, hidden_states, *a, **k):
        P = self.holder["depth"]
        if P == 1:
            return self.holder["h1"]
        if self.exit_mode == "direct":
            return self.holder[f"h{P}"]
        if self.exit_mode == "ramp":
            h1, hp = self.holder["h1"].float(), self.holder[f"h{P}"].float()
            return (h1 + self.a * (hp - h1)).to(hidden_states.dtype)
        if self.exit_mode == "loopres":
            states = torch.stack([self.holder[f"h{j}"].float() for j in range(1, P + 1)], dim=-2)
            normed = states * torch.rsqrt(states.pow(2).mean(-1, keepdim=True) + 1e-6)
            logits = (normed * self.q_exit).sum(-1) / math.sqrt(self.hidden) + self.b_exit[:P]
            w = torch.softmax(logits, dim=-1).unsqueeze(-1)
            return (w * states).sum(dim=-2).to(hidden_states.dtype)
        raise ValueError(self.exit_mode)


@dataclass
class LoopConfig:
    name: str
    start: int                          # loop block start (ignored if max_passes == 1)
    end: int                            # loop block end
    max_passes: int                     # 1 for non-looped baseline, else 2..6
    ranks: list[int]                    # length 32: LoRA rank per source layer
    mix_mode: str = "damped_channel"    # none | reinject_fixed | damped_channel | reinject_damped | loopres
    exit_mode: str = "direct"           # direct | ramp | loopres
    pass_mix: bool = True               # per-pass r x r M_k on looped layers
    pass_embed: bool = True             # per-pass residual embedding e_k before each pass
    alpha_init: float = 0.25            # initial damping sigmoid(g_alpha)
    reinject_w: float = 0.5             # fixed or initial re-injection weight
    ramp: float = 0.0                   # exit-gate ramp fraction (for exit_mode=='ramp')
    deep_sup_weights: list[float] = field(default_factory=list)  # length max_passes if deep sup on
    gate_lr: float = 1e-3               # LR for gates / embeddings / pass mixing matrices
    gate_scale: float = 1.0             # sharpness inside sigmoid(gate_scale * g)
    extra_attn_qkv_r: int = 0           # optional extra LoRA rank on full-attention q/k/v inside loop


def is_gate_param(name: str) -> bool:
    return any(name.endswith(s) for s in (".e", ".g_ri", ".g_alpha", ".q_loop", ".b_loop", ".q_exit", ".b_exit", ".M")) or \
           name in ("e", "g_ri", "g_alpha", "q_loop", "b_loop", "q_exit", "b_exit", "M")


def is_trainable_param(name: str) -> bool:
    return name.endswith((".A", ".B")) or is_gate_param(name)


def build_loop(model: nn.Module, cfg: LoopConfig, seed: int) -> dict:
    """Install `cfg` onto Qwen3.5-9B in place; returns metadata dict with holder, trainable, tail_start_pos, ctx."""
    lm = text_stack(model)
    base, base_types, cfgs = model._parent
    assert len(cfg.ranks) == len(base)
    pseudo = "linear_attention" if "linear_attention" in base_types else base_types[0]
    dev = base[0].mlp.down_proj.weight.device
    hidden = base[0].mlp.down_proj.weight.shape[0]

    torch.manual_seed(seed)
    holder, mods, types, layout = {"depth": cfg.max_passes}, [], [], []
    shared_by_layer = {}
    tail_start_pos = None

    def add(m: nn.Module, what: str, s: int | None, typ: str):
        mods.append(m)
        types.append(typ)
        layout.append((what, s))

    looped = cfg.max_passes > 1
    for s in range(len(base)):
        inside = looped and (cfg.start <= s < cfg.end)
        r = cfg.ranks[s]
        qkv_r = cfg.extra_attn_qkv_r if inside else 0

        if inside and s == cfg.start:
            add(SaveState(holder, "h0", rep=1), "save_h0", None, pseudo)
            if cfg.pass_embed:
                add(PassEmbed(holder, 1, hidden, dev), "pass_embed_1", None, pseudo)

        if r > 0 or qkv_r > 0:
            v, sh = wrap_layer_lora(
                base[s], len(mods), r, SCALE,
                max_passes=(cfg.max_passes if inside else 1),
                pass_mix=(cfg.pass_mix and inside),
                extra_attn_qkv_r=qkv_r,
            )
            add(v, "lora", s, base_types[s])
            if inside:
                shared_by_layer[s] = sh
        else:
            add(shallow_copy_layer(base[s], len(mods)), "plain", s, base_types[s])

        if inside and s == cfg.end - 1:
            add(SaveState(holder, "h1", rep=1), "save_h1", None, pseudo)
            for rep in range(2, cfg.max_passes + 1):
                if cfg.mix_mode == "reinject_fixed":
                    add(FixedReinject(holder, rep, cfg.reinject_w), f"reinject_{rep}", None, pseudo)
                elif cfg.mix_mode == "reinject_damped":
                    add(LearnedReinject(holder, rep, hidden, dev, w_init=cfg.reinject_w, gate_scale=cfg.gate_scale),
                        f"lreinject_{rep}", None, pseudo)
                elif cfg.mix_mode == "loopres":
                    add(LoopResEntry(holder, rep, hidden, dev), f"loopres_entry_{rep}", None, pseudo)
                elif cfg.mix_mode == "damped_channel":
                    pass
                else:
                    raise ValueError(cfg.mix_mode)

                if cfg.pass_embed:
                    add(PassEmbed(holder, rep, hidden, dev), f"pass_embed_{rep}", None, pseudo)

                for t in range(cfg.start, cfg.end):
                    if t in shared_by_layer:
                        vt = wrap_layer_shared(base[t], len(mods), shared_by_layer[t], pass_idx=rep - 1, pass_mix=cfg.pass_mix)
                    else:
                        vt = shallow_copy_layer(base[t], len(mods))
                    add(CondVisit(vt, holder, rep), f"lora_rep{rep}", t, base_types[t])

                if cfg.mix_mode in ("damped_channel", "reinject_damped", "loopres"):
                    add(DampedWrite(holder, rep, hidden, dev, alpha_init=cfg.alpha_init,
                                    use_x_ref=(cfg.mix_mode != "damped_channel"), gate_scale=cfg.gate_scale),
                        f"damped_{rep}", None, pseudo)
                add(SaveState(holder, f"h{rep}", rep=rep), f"save_h{rep}", None, pseudo)

            add(ExitGate(holder, exit_mode=cfg.exit_mode, max_passes=cfg.max_passes, hidden=hidden, dev=dev),
                "exit_gate", None, pseudo)
            tail_start_pos = len(mods)

    lm.layers = nn.ModuleList(mods)
    for c in cfgs:
        c.num_hidden_layers, c.layer_types = len(mods), types

    # Freeze everything first, then enable only declared trainable parameters (deduplicated by tensor id)
    for p in model.parameters():
        p.requires_grad_(False)
    trainable, seen = {}, set()
    for pos, m in enumerate(lm.layers):
        for n, p in m.named_parameters():
            if is_trainable_param(n) and id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                trainable[f"{pos}.{n}"] = p

    # Strict assertions
    n_trainable = sum(p.numel() for p in trainable.values())
    n_req = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_trainable == n_req, f"trainable mismatch: {n_trainable} vs {n_req}"
    assert n_trainable <= MAX_TRAINABLE, f"OVER BUDGET: {n_trainable} > {MAX_TRAINABLE}"

    # Capture context (RoPE + masks) during training forward pass for exact deep supervision on tail layers
    ctx = {}
    hooks = []
    # Find first linear_attention and first full_attention layer in lm.layers (layers 0 and 3)
    for target_type in ("linear_attention", "full_attention"):
        idx = next((i for i, (what, s) in enumerate(layout) if s is not None and types[i] == target_type), None)
        if idx is not None:
            def _make_hook(tt):
                def _hook(mod, args, kwargs):
                    ctx[tt] = kwargs.get("attention_mask")
                    if "position_embeddings" in kwargs:
                        ctx["position_embeddings"] = kwargs["position_embeddings"]
                    if "position_ids" in kwargs:
                        ctx["position_ids"] = kwargs["position_ids"]
                return _hook
            hooks.append(lm.layers[idx].register_forward_pre_hook(_make_hook(target_type), with_kwargs=True))

    egates = [m for m in lm.layers if isinstance(m, ExitGate)]
    return {
        "holder": holder,
        "trainable": trainable,
        "n_trainable": n_trainable,
        "layout": layout,
        "tail_start_pos": tail_start_pos,
        "ctx": ctx,
        "hooks": hooks,
        "egates": egates,
    }


def run_tail(lm: nn.Module, tail_start_pos: int, h_in: torch.Tensor, ctx: dict) -> torch.Tensor:
    """Run exact tail layers [tail_start_pos, end) + final RMSNorm (training/uncached only)."""
    h = h_in
    types = lm.config.layer_types
    for pos in range(tail_start_pos, len(lm.layers)):
        h = lm.layers[pos](
            h,
            position_embeddings=ctx["position_embeddings"],
            attention_mask=ctx[types[pos]],
            position_ids=ctx["position_ids"],
            use_cache=False,
        )
    return lm.norm(h)


def set_depth(info: dict, depth: int, a: float = 1.0) -> None:
    info["holder"]["depth"] = depth
    for g in info["egates"]:
        g.a = a


def remove_hooks(info: dict) -> None:
    for h in info["hooks"]:
        h.remove()
    info["hooks"].clear()


# --- Preset Architectures ---

def get_preset(preset: str) -> LoopConfig:
    if preset == "all_layer_baseline":
        return LoopConfig(
            name=preset, start=0, end=32, max_passes=1, ranks=[2] * 32,
            mix_mode="reinject_fixed", exit_mode="direct", pass_mix=False, pass_embed=False,
        )
    if preset == "s1_all_loop9_17_ri":
        # Ablation: the plain loop8 recipe with rank 2 on all 32 layers (3,670,016 params)
        return LoopConfig(
            name=preset, start=9, end=17, max_passes=4, ranks=[2] * 32,
            mix_mode="reinject_fixed", exit_mode="ramp", pass_mix=False, pass_embed=False,
            reinject_w=0.5, ramp=0.3,
        )
    if preset == "s1_all_damped_8_20":
        # #1 probe window [8, 20) (3 full periods), damped residual, pass M_k + pass embed, deep supervision
        return LoopConfig(
            name=preset, start=8, end=20, max_passes=4, ranks=[1] + [2] * 31,
            mix_mode="damped_channel", exit_mode="direct", pass_mix=True, pass_embed=True,
            alpha_init=0.25, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    if preset == "s1_all_damped_12_28":
        # Wide late 16-layer core [12, 28) (4 periods, only 4 tail layers), damped residual, pass M_k + embed, deep sup
        return LoopConfig(
            name=preset, start=12, end=28, max_passes=4, ranks=[1] + [2] * 31,
            mix_mode="damped_channel", exit_mode="direct", pass_mix=True, pass_embed=True,
            alpha_init=0.25, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    if preset == "s1_all_loopres_8_20":
        # LoopRes-style token-adaptive attention over [h_0..h_{k-1}] + exit attention over [h_1..h_P] on [8, 20)
        return LoopConfig(
            name=preset, start=8, end=20, max_passes=4, ranks=[1] + [2] * 31,
            mix_mode="loopres", exit_mode="loopres", pass_mix=True, pass_embed=True,
            alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    if preset == "s1_nonunif_loop9_17":
        # Boosted loop capacity (r4/r5 on [9, 17)) + r1 on all 24 outer layers + learned reinject & damped + 5x5 M_k
        ranks = [1] * 32
        ranks[9] = 4
        for s in range(10, 17):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=9, end=17, max_passes=4, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    if preset == "s1_all_damped_4_28_p3":
        # Whole-core 24-layer Ouro-style loop [4, 28) at 3 passes (80 effective layers; #1 first-digit NLL window)
        return LoopConfig(
            name=preset, start=4, end=28, max_passes=3, ranks=[1] + [2] * 31,
            mix_mode="damped_channel", exit_mode="direct", pass_mix=True, pass_embed=True,
            alpha_init=0.25, deep_sup_weights=[0.20, 0.30, 0.50], gate_lr=1e-3,
        )
    # --- Presets built on s1_nonunif_loop9_17 and s1_all_loopres_8_20 ---
    if preset == "s2_ctrl_nonunif_1pass":
        # Same non-uniform ranks as s1_nonunif_loop9_17 with no loop (one pass)
        ranks = [1] * 32
        ranks[9] = 4
        for s in range(10, 17):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=0, end=32, max_passes=1, ranks=ranks,
            mix_mode="reinject_fixed", exit_mode="direct", pass_mix=False, pass_embed=False,
        )
    if preset == "s2_nonunif_loopres_9_17":
        # Non-uniform ranks (r1 outside, r4/r5 on [9,17), 5x5 M_k) plus LoopRes entry and exit attention
        ranks = [1] * 32
        ranks[9] = 4
        for s in range(10, 17):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=9, end=17, max_passes=4, ranks=ranks,
            mix_mode="loopres", exit_mode="loopres", pass_mix=True, pass_embed=True,
            alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    if preset == "s2_nonunif_loopres_8_20":
        # Period-4 aligned [8, 20) (12 layers) with non-uniform r1 outer (20) + r3/r4 inside (5*3 + 7*4 = 43 -> 63 total) + LoopRes
        ranks = [1] * 32
        for s in range(8, 20):
            ranks[s] = 4 if s >= 13 else 3
        return LoopConfig(
            name=preset, start=8, end=20, max_passes=4, ranks=ranks,
            mix_mode="loopres", exit_mode="loopres", pass_mix=True, pass_embed=True,
            alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    if preset == "s2_nonunif_9_17_bigstep":
        # s1_nonunif_loop9_17 with sharper gates (gate_scale=4, gate_lr=2e-3), a larger step (alpha_init=0.45) and more weight on the last pass
        ranks = [1] * 32
        ranks[9] = 4
        for s in range(10, 17):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=9, end=17, max_passes=4, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.45, deep_sup_weights=[0.10, 0.15, 0.25, 0.50],
            gate_lr=2e-3, gate_scale=4.0,
        )
    if preset == "s2_nonunif_9_17_qkv":
        # s1_nonunif_loop9_17 plus Q/K/V LoRA on attention layers 11 and 15 (r=2: 90,112 + M_k params), so passes can re-query the prompt
        ranks = [1] * 32
        ranks[9] = 3
        ranks[10] = 4
        for s in range(11, 17):
            ranks[s] = 5
        # sum(ranks) = 24 + 3 + 4 + 30 = 61 -> 3,497,984 LoRA + 90,112 QKV = 3,588,096 + ~44k gates/M/emb = ~3,632k <= 3,670,016
        return LoopConfig(
            name=preset, start=9, end=17, max_passes=4, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40],
            gate_lr=1e-3, extra_attn_qkv_r=2,
        )
    # --- Ablations around s1_nonunif_loop9_17 ---
    if preset == "s3_nonunif_9_17_p3":
        ranks = [1] * 32
        ranks[9] = 4
        for s in range(10, 17):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=9, end=17, max_passes=3, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.30, 0.55], gate_lr=1e-3,
        )
    if preset == "s3_nonunif_8_16_p3":
        ranks = [1] * 32
        ranks[8] = 4
        for s in range(9, 16):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=8, end=16, max_passes=3, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.30, 0.55], gate_lr=1e-3,
        )
    if preset == "s3_nonunif_12_20_p3":
        ranks = [1] * 32
        ranks[12] = 4
        for s in range(13, 20):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=12, end=20, max_passes=3, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.30, 0.55], gate_lr=1e-3,
        )
    if preset == "s3_nonunif_8_20_rd_p3":
        ranks = [1] * 32
        for s in range(8, 20):
            ranks[s] = 4 if s >= 13 else 3
        return LoopConfig(
            name=preset, start=8, end=20, max_passes=3, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.30, 0.55], gate_lr=1e-3,
        )
    if preset == "s3_nonunif_9_17_a25_p4":
        ranks = [1] * 32
        ranks[9] = 4
        for s in range(10, 17):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=9, end=17, max_passes=4, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.25, deep_sup_weights=[0.10, 0.20, 0.30, 0.40], gate_lr=1e-3,
        )
    if preset == "s3_nonunif_9_17_noM":
        ranks = [1] * 32
        ranks[9] = 4
        for s in range(10, 17):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=9, end=17, max_passes=4, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=False, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    # --- Final presets (lr 1e-4, 1,465 steps, one epoch) ---
    if preset == "s4_nonunif_loop8_16_p4":
        # Block [8, 16), aligned to the 4-layer period, with the P=4 recipe of s1_nonunif_loop9_17 (3,656,688 params)
        ranks = [1] * 32
        ranks[8] = 4
        for s in range(9, 16):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=8, end=16, max_passes=4, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    if preset == "s4_nonunif_loop8_16_p5":
        # Period-4 aligned [8, 16) trained at max_passes=5 (alpha=0.30, 5 passes -> tests if P=5 boosts @3/@4)
        ranks = [1] * 32
        ranks[8] = 4
        for s in range(9, 16):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=8, end=16, max_passes=5, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.30, deep_sup_weights=[0.10, 0.15, 0.20, 0.25, 0.30], gate_lr=1e-3,
        )
    if preset == "s4_superloop_8_16_r6":
        # Drop r=0 on earliest 4 syntax layers [0,4), boost [8,16) to r4/5/6 (63 rank-layers = 3,612,672 + ~45k <= 3,670,016)
        ranks = [0] * 4 + [1] * 4 + [4, 5, 5, 5, 6, 6, 6, 6] + [1] * 16
        return LoopConfig(
            name=preset, start=8, end=16, max_passes=4, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    if preset == "s4_nonunif_loop7_15_p4":
        # Bracket block position: [7, 15) vs [8, 16) vs [9, 17)
        ranks = [1] * 32
        ranks[7] = 4
        for s in range(8, 15):
            ranks[s] = 5
        return LoopConfig(
            name=preset, start=7, end=15, max_passes=4, ranks=ranks,
            mix_mode="reinject_damped", exit_mode="direct", pass_mix=True, pass_embed=True,
            reinject_w=0.25, alpha_init=0.35, deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )
    raise ValueError(f"Unknown preset: {preset}")

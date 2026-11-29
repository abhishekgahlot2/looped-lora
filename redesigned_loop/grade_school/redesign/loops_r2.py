"""LoRA loop architectures for the redesign on Qwen3.5-9B, with at most 3,670,016 trainable parameters. They add
token-adaptive damped writes, an optional second loop and output-only adapters outside the loop. Inside the loop
they add LoRA on the GDN and attention K/V, and per-pass layer scales. The multi-depth tail for the readout is built
here too."""
import copy
import math
from dataclasses import dataclass, field

import torch
from torch import nn

TARGETS = {"mlp": ("gate_proj", "up_proj", "down_proj"), "linear_attn": ("out_proj",), "self_attn": ("o_proj",)}
OUT_ONLY_TARGETS = {"mlp": ("down_proj",), "linear_attn": ("out_proj",), "self_attn": ("o_proj",)}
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


class ScalarBranchScale(nn.Module):
    """Tiny per-layer, per-pass scalar multiplier (1 + 0.5 * tanh(s_br)) on a layer's residual output projection."""

    def __init__(self, inner: nn.Module, dev: torch.device):
        super().__init__()
        self.inner = inner
        self.s_br = nn.Parameter(torch.zeros((), device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x)
        scale = 1.0 + 0.5 * torch.tanh(self.s_br)
        return (y.float() * scale).to(y.dtype)


def wrap_layer_lora(
    base_layer: nn.Module,
    pos: int,
    r: int,
    scale: float,
    max_passes: int = 1,
    pass_mix: bool = False,
    targets_mode: str = "all",
    extra_attn_kv_r: int = 0,
    extra_attn_qkv_r: int = 0,
    extra_gdn_r: int = 0,
    pass_layer_scales: bool = False,
) -> tuple[nn.Module, dict]:
    """Create visit 1 of `base_layer` with LoRA; returns (visit_layer, shared_lora_map)."""
    v = shallow_copy_layer(base_layer, pos)
    dev = base_layer.mlp.down_proj.weight.device
    tmap = OUT_ONLY_TARGETS if targets_mode == "out_only" else TARGETS
    shared = {}

    if r > 0:
        mlp = copy.copy(base_layer.mlp)
        mlp._modules = dict(base_layer.mlp._modules)
        for n in tmap["mlp"]:
            mod = LoRALinear(base_layer.mlp._modules[n], r, scale, max_passes=max_passes, pass_mix=pass_mix)
            view = PassLoRAView(mod, 0) if (pass_mix and max_passes > 1) else mod
            mlp._modules[n] = ScalarBranchScale(view, dev) if (pass_layer_scales and n == "down_proj") else view
            shared[("mlp", n)] = mod
        v._modules["mlp"] = mlp
        for name in MIXERS:
            if name in v._modules:
                for n in tmap[name]:
                    mod = LoRALinear(v._modules[name]._modules[n], r, scale, max_passes=max_passes, pass_mix=pass_mix)
                    view = PassLoRAView(mod, 0) if (pass_mix and max_passes > 1) else mod
                    v._modules[name]._modules[n] = ScalarBranchScale(view, dev) if pass_layer_scales else view
                    shared[(name, n)] = mod
    elif pass_layer_scales:
        mlp = copy.copy(base_layer.mlp)
        mlp._modules = dict(base_layer.mlp._modules)
        mlp._modules["down_proj"] = ScalarBranchScale(mlp._modules["down_proj"], dev)
        v._modules["mlp"] = mlp
        for name in MIXERS:
            if name in v._modules:
                n = TARGETS[name][0]
                v._modules[name]._modules[n] = ScalarBranchScale(v._modules[name]._modules[n], dev)

    if extra_attn_qkv_r > 0 and "self_attn" in v._modules:
        for n in ("q_proj", "k_proj", "v_proj"):
            mod = LoRALinear(v._modules["self_attn"]._modules[n], extra_attn_qkv_r, scale,
                             max_passes=max_passes, pass_mix=pass_mix)
            v._modules["self_attn"]._modules[n] = PassLoRAView(mod, 0) if (pass_mix and max_passes > 1) else mod
            shared[("self_attn", n)] = mod
    elif extra_attn_kv_r > 0 and "self_attn" in v._modules:
        for n in ("k_proj", "v_proj"):
            mod = LoRALinear(v._modules["self_attn"]._modules[n], extra_attn_kv_r, scale,
                             max_passes=max_passes, pass_mix=pass_mix)
            v._modules["self_attn"]._modules[n] = PassLoRAView(mod, 0) if (pass_mix and max_passes > 1) else mod
            shared[("self_attn", n)] = mod

    if extra_gdn_r > 0 and "linear_attn" in v._modules:
        for n in ("in_proj_qkv", "in_proj_a", "in_proj_b"):
            mod = LoRALinear(v._modules["linear_attn"]._modules[n], extra_gdn_r, scale,
                             max_passes=max_passes, pass_mix=pass_mix)
            v._modules["linear_attn"]._modules[n] = PassLoRAView(mod, 0) if (pass_mix and max_passes > 1) else mod
            shared[("linear_attn", n)] = mod

    return v, shared


def wrap_layer_shared(
    base_layer: nn.Module,
    pos: int,
    shared: dict,
    pass_idx: int,
    pass_mix: bool = False,
    pass_layer_scales: bool = False,
) -> nn.Module:
    """Create repeat visit `pass_idx` (>=1) sharing LoRALinear modules from visit 1, with own cache slot `pos`."""
    v = shallow_copy_layer(base_layer, pos)
    dev = base_layer.mlp.down_proj.weight.device
    if any(k[0] == "mlp" for k in shared) or pass_layer_scales:
        mlp = copy.copy(base_layer.mlp)
        mlp._modules = dict(base_layer.mlp._modules)
        for (sec, n), mod in shared.items():
            if sec == "mlp":
                view = PassLoRAView(mod, pass_idx) if pass_mix else mod
                mlp._modules[n] = ScalarBranchScale(view, dev) if (pass_layer_scales and n == "down_proj") else view
        if pass_layer_scales and ("mlp", "down_proj") not in shared:
            mlp._modules["down_proj"] = ScalarBranchScale(mlp._modules["down_proj"], dev)
        v._modules["mlp"] = mlp
    for (sec, n), mod in shared.items():
        if sec in MIXERS and sec in v._modules:
            view = PassLoRAView(mod, pass_idx) if pass_mix else mod
            is_out = (n in ("out_proj", "o_proj"))
            v._modules[sec]._modules[n] = ScalarBranchScale(view, dev) if (pass_layer_scales and is_out) else view
    return v


# --- Marker / Mixing Modules (all FP32 math, zero-waste skipping when rep > holder["depth"]) ---

class CondVisit(nn.Module):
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


class LoadState(nn.Module):
    """Loads holder[key] as the hidden state entering a parallel tail copy (for exact cached multi-depth readout)."""

    def __init__(self, holder: dict, key: str):
        super().__init__()
        self.holder, self.key = holder, key

    def forward(self, hidden_states, *a, **k):
        return self.holder[self.key]


class PassEmbed(nn.Module):
    def __init__(self, holder: dict, rep: int, hidden: int, dev: torch.device):
        super().__init__()
        self.holder, self.rep = holder, rep
        self.e = nn.Parameter(torch.zeros(hidden, device=dev, dtype=torch.float32))

    def forward(self, hidden_states, *a, **k):
        if self.rep > self.holder["depth"]:
            return hidden_states
        return (hidden_states.float() + self.e).to(hidden_states.dtype)


class LearnedReinject(nn.Module):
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
    """Un-erased damped residual write: h_k = h_{k-1} + alpha * (y_k - x_k) in FP32.
    Optionally adds a token-conditioned scalar modulation u_alpha . rms(h_{k-1}) / sqrt(H) so solved tokens stay identity."""

    def __init__(self, holder: dict, rep: int, hidden: int, dev: torch.device, alpha_init: float = 0.35,
                 use_x_ref: bool = True, gate_scale: float = 1.0, token_adaptive: bool = False, tok_scale: float = 4.0):
        super().__init__()
        self.holder, self.rep, self.hidden = holder, rep, hidden
        self.use_x_ref, self.gate_scale, self.token_adaptive, self.tok_scale = use_x_ref, gate_scale, token_adaptive, tok_scale
        logit = math.log(alpha_init / (1.0 - alpha_init)) / gate_scale
        self.g_alpha = nn.Parameter(torch.full((hidden,), logit, device=dev, dtype=torch.float32))
        if token_adaptive:
            self.u_alpha = nn.Parameter(torch.zeros(hidden, device=dev, dtype=torch.float32))
        else:
            self.u_alpha = None

    def forward(self, hidden_states, *a, **k):
        if self.rep > self.holder["depth"]:
            return hidden_states
        prev = self.holder[f"h{self.rep - 1}"].float()
        ref = self.holder[f"x{self.rep}"].float() if (self.use_x_ref and f"x{self.rep}" in self.holder) else prev
        logits = self.gate_scale * self.g_alpha
        if self.u_alpha is not None:
            normed = prev * torch.rsqrt(prev.pow(2).mean(-1, keepdim=True) + 1e-6)
            tok_bias = self.tok_scale * (normed * self.u_alpha).sum(-1, keepdim=True) / math.sqrt(self.hidden)
            logits = logits + tok_bias
        alpha = torch.sigmoid(logits)
        out = prev + alpha * (hidden_states.float() - ref)
        return out.to(hidden_states.dtype)


class ExitGate(nn.Module):
    def __init__(self, holder: dict):
        super().__init__()
        self.holder = holder
        self.a = 1.0

    def forward(self, hidden_states, *a, **k):
        P = self.holder["depth"]
        return self.holder[f"h{P}"]


@dataclass
class BlockSpec:
    start: int
    end: int
    max_passes: int
    alpha_inits: list[float]            # length max_passes - 1 (for repeats 2..P)
    reinject_w: float = 0.25
    pass_mix: bool = True
    pass_embed: bool = True
    pass1_embed: bool = True
    token_adaptive: bool = False
    tok_scale: float = 4.0
    gate_scale: float = 1.0
    pass_layer_scales: bool = False
    extra_attn_kv_r: int = 0
    extra_attn_qkv_r: int = 0
    extra_gdn_r: int = 0


@dataclass
class LoopConfigR2:
    name: str
    ranks: list[int]                    # length 32: LoRA rank per source layer
    blocks: list[BlockSpec]             # 0 blocks for 1-pass baseline, 1 block for single loop, 2 for dual serial loop
    outer_targets: str = "all"          # "all" | "out_only"
    deep_sup_weights: list[float] = field(default_factory=list)  # length blocks[-1].max_passes
    gate_lr: float = 1e-3


def is_gate_param(name: str) -> bool:
    return any(name.endswith(s) for s in (".e", ".g_ri", ".g_alpha", ".u_alpha", ".s_br", ".M")) or \
           name in ("e", "g_ri", "g_alpha", "u_alpha", "s_br", "M")


def is_trainable_param(name: str) -> bool:
    return name.endswith((".A", ".B")) or is_gate_param(name)


def build_loop_r2(model: nn.Module, cfg: LoopConfigR2, seed: int) -> dict:
    """Install `cfg` onto Qwen3.5-9B in place; supports 0, 1, or 2 disjoint serial loop blocks."""
    lm = text_stack(model)
    base, base_types, cfgs = model._parent
    assert len(cfg.ranks) == len(base)
    # Check disjoint ordered blocks
    for i in range(len(cfg.blocks) - 1):
        assert cfg.blocks[i].end <= cfg.blocks[i + 1].start, "Blocks must be disjoint and ordered"

    pseudo = "linear_attention" if "linear_attention" in base_types else base_types[0]
    dev = base[0].mlp.down_proj.weight.device
    hidden = base[0].mlp.down_proj.weight.shape[0]

    torch.manual_seed(seed)
    mods, types, layout = [], [], []
    holders = [{"depth": blk.max_passes} for blk in cfg.blocks]
    shared_by_layer = {}
    tail_start_pos = None

    def add(m: nn.Module, what: str, s: int | None, typ: str):
        mods.append(m)
        types.append(typ)
        layout.append((what, s))

    def block_for(s: int) -> tuple[int, BlockSpec] | tuple[None, None]:
        for bi, blk in enumerate(cfg.blocks):
            if blk.start <= s < blk.end:
                return bi, blk
        return None, None

    for s in range(len(base)):
        bi, blk = block_for(s)
        inside = blk is not None and blk.max_passes > 1
        r = cfg.ranks[s]

        if inside and s == blk.start:
            add(SaveState(holders[bi], "h0", rep=1), f"b{bi}_save_h0", None, pseudo)
            if blk.pass_embed and blk.pass1_embed:
                add(PassEmbed(holders[bi], 1, hidden, dev), f"b{bi}_pass_embed_1", None, pseudo)

        if inside:
            if r > 0 or blk.extra_attn_kv_r > 0 or blk.extra_attn_qkv_r > 0 or blk.extra_gdn_r > 0 or blk.pass_layer_scales:
                v, sh = wrap_layer_lora(
                    base[s], len(mods), r, SCALE,
                    max_passes=blk.max_passes,
                    pass_mix=blk.pass_mix,
                    targets_mode="all",
                    extra_attn_kv_r=blk.extra_attn_kv_r,
                    extra_attn_qkv_r=blk.extra_attn_qkv_r,
                    extra_gdn_r=blk.extra_gdn_r,
                    pass_layer_scales=blk.pass_layer_scales,
                )
                add(v, f"b{bi}_lora", s, base_types[s])
                shared_by_layer[s] = sh
            else:
                add(shallow_copy_layer(base[s], len(mods)), f"b{bi}_plain", s, base_types[s])
        else:
            if r > 0:
                v, _ = wrap_layer_lora(base[s], len(mods), r, SCALE, max_passes=1, pass_mix=False,
                                       targets_mode=cfg.outer_targets)
                add(v, "outer_lora", s, base_types[s])
            else:
                add(shallow_copy_layer(base[s], len(mods)), "outer_plain", s, base_types[s])

        if inside and s == blk.end - 1:
            add(SaveState(holders[bi], "h1", rep=1), f"b{bi}_save_h1", None, pseudo)
            assert len(blk.alpha_inits) == blk.max_passes - 1
            for rep in range(2, blk.max_passes + 1):
                add(LearnedReinject(holders[bi], rep, hidden, dev, w_init=blk.reinject_w, gate_scale=blk.gate_scale),
                    f"b{bi}_lreinject_{rep}", None, pseudo)
                if blk.pass_embed:
                    add(PassEmbed(holders[bi], rep, hidden, dev), f"b{bi}_pass_embed_{rep}", None, pseudo)
                for t in range(blk.start, blk.end):
                    if t in shared_by_layer or blk.pass_layer_scales:
                        vt = wrap_layer_shared(base[t], len(mods), shared_by_layer.get(t, {}), pass_idx=rep - 1,
                                               pass_mix=blk.pass_mix, pass_layer_scales=blk.pass_layer_scales)
                    else:
                        vt = shallow_copy_layer(base[t], len(mods))
                    add(CondVisit(vt, holders[bi], rep), f"b{bi}_lora_rep{rep}", t, base_types[t])
                add(DampedWrite(holders[bi], rep, hidden, dev, alpha_init=blk.alpha_inits[rep - 2],
                                use_x_ref=True, gate_scale=blk.gate_scale,
                                token_adaptive=blk.token_adaptive, tok_scale=blk.tok_scale),
                    f"b{bi}_damped_{rep}", None, pseudo)
                add(SaveState(holders[bi], f"h{rep}", rep=rep), f"b{bi}_save_h{rep}", None, pseudo)
            add(ExitGate(holders[bi]), f"b{bi}_exit_gate", None, pseudo)
            if bi == len(cfg.blocks) - 1:
                tail_start_pos = len(mods)

    lm.layers = nn.ModuleList(mods)
    for c in cfgs:
        c.num_hidden_layers, c.layer_types = len(mods), types

    for p in model.parameters():
        p.requires_grad_(False)
    trainable, seen = {}, set()
    for pos, m in enumerate(lm.layers):
        for n, p in m.named_parameters():
            if is_trainable_param(n) and id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                trainable[f"{pos}.{n}"] = p

    n_trainable = sum(p.numel() for p in trainable.values())
    n_req = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_trainable == n_req, f"trainable mismatch: {n_trainable} vs {n_req}"
    assert n_trainable <= MAX_TRAINABLE, f"OVER BUDGET: {n_trainable} > {MAX_TRAINABLE}"

    # Context capture hooks for exact deep supervision on final tail
    ctx = {}
    hooks = []
    for target_type in ("linear_attention", "full_attention"):
        idx = next((i for i, (_, s) in enumerate(layout) if s is not None and types[i] == target_type), None)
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

    return {
        "holders": holders,
        "holder": holders[-1] if holders else {},
        "trainable": trainable,
        "n_trainable": n_trainable,
        "layout": layout,
        "tail_start_pos": tail_start_pos,
        "ctx": ctx,
        "hooks": hooks,
    }


def run_tail(lm: nn.Module, tail_start_pos: int, h_in: torch.Tensor, ctx: dict) -> torch.Tensor:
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


def set_depths(info: dict, depths: list[int]) -> None:
    assert len(depths) == len(info["holders"])
    for h, d in zip(info["holders"], depths):
        h["depth"] = d


def remove_hooks(info: dict) -> None:
    for h in info["hooks"]:
        h.remove()
    info["hooks"].clear()


# --- Presets ---

def get_preset_r2(preset: str) -> LoopConfigR2:
    if preset == "all_layer_baseline":
        return LoopConfigR2(name=preset, ranks=[2] * 32, blocks=[])

    if preset == "s4_nonunif_loop8_16_p4":
        # The initial design's arm (3,656,688 params), trained at lr 2e-4
        ranks = [1] * 8 + [4] + [5] * 7 + [1] * 16
        return LoopConfigR2(
            name=preset, ranks=ranks,
            blocks=[BlockSpec(start=8, end=16, max_passes=4, alpha_inits=[0.35, 0.35, 0.35], reinject_w=0.25)],
            deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )

    if preset == "r2_adapt_loop8_16_p4":
        # Token-adaptive damped residual writes + decaying alpha schedule [0.40, 0.32, 0.24] + 3,668,976 params
        ranks = [1] * 8 + [4] + [5] * 7 + [1] * 16
        return LoopConfigR2(
            name=preset, ranks=ranks,
            blocks=[BlockSpec(
                start=8, end=16, max_passes=4, alpha_inits=[0.40, 0.32, 0.24], reinject_w=0.25,
                token_adaptive=True, tok_scale=4.0, gate_scale=1.0,
            )],
            deep_sup_weights=[0.10, 0.15, 0.30, 0.45], gate_lr=2e-3,
        )

    if preset == "r2_dual_loop_8_16_24":
        # Dual serial period-4 loops: [8, 16) x 3 + [16, 24) x 3 (64 eff. layers, 12 full-attn steps)
        # Ranks: 8*1 + (2 + 7*3) + (2 + 7*3) + 8*1 = 62 rank-layers (3,555,328) + gates/embeds/M = 3,614,280 <= 3,670,016
        ranks = [1] * 8 + [2] + [3] * 7 + [2] + [3] * 7 + [1] * 8
        return LoopConfigR2(
            name=preset, ranks=ranks,
            blocks=[
                BlockSpec(start=8, end=16, max_passes=3, alpha_inits=[0.35, 0.30], reinject_w=0.25),
                BlockSpec(start=16, end=24, max_passes=3, alpha_inits=[0.35, 0.30], reinject_w=0.25),
            ],
            deep_sup_weights=[0.15, 0.30, 0.55], gate_lr=1e-3,
        )

    if preset == "r2_rank7_loop8_16_p4":
        # Residual-write-only outer adapters (r=1 on down_proj + out_proj of 24 outer layers) -> r=6/7 + 7x7 M_k on [8, 16)
        # 24 * 24,576 = 589,824 outer + 52 * 57,344 = 2,981,888 loop + 5,440 M_k + 16,384 e_k + 24,576 gates = 3,618,112
        ranks = [1] * 8 + [6, 6, 6, 6, 7, 7, 7, 7] + [1] * 16
        return LoopConfigR2(
            name=preset, ranks=ranks, outer_targets="out_only",
            blocks=[BlockSpec(start=8, end=16, max_passes=4, alpha_inits=[0.38, 0.32, 0.26], reinject_w=0.25)],
            deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )

    if preset == "r2_gdn_inproj_8_16_p4":
        # Full Gated DeltaNet memory (in_proj_qkv, in_proj_a, in_proj_b, r=2) + full-attn (k_proj, v_proj, r=2) w/ M_k inside [8, 16)
        # 24*1 + (6*4 + 2*5) = 58 std rank-layers (3,325,952) + 287,840 extra + 43,296 M/e/g = 3,657,088 <= 3,670,016
        ranks = [1] * 8 + [4, 4, 4, 4, 4, 4, 5, 5] + [1] * 16
        return LoopConfigR2(
            name=preset, ranks=ranks,
            blocks=[BlockSpec(
                start=8, end=16, max_passes=4, alpha_inits=[0.35, 0.35, 0.30], reinject_w=0.25,
                extra_gdn_r=2, extra_attn_kv_r=2,
            )],
            deep_sup_weights=[0.15, 0.20, 0.25, 0.40], gate_lr=1e-3,
        )

    if preset == "r2_deep6_film_8_16":
        # 6-pass deep iteration on [8, 16) (72 eff. layers) + per-layer per-pass scalar residual scales (96 params) + decaying alpha
        # 24*1 + (3 + 7*5) = 62 rank-layers (3,555,328) + 4,464 M_k + 24,576 e_k + 40,960 g_ri/g_alpha + 96 s_br = 3,625,424
        ranks = [1] * 8 + [3] + [5] * 7 + [1] * 16
        return LoopConfigR2(
            name=preset, ranks=ranks,
            blocks=[BlockSpec(
                start=8, end=16, max_passes=6, alpha_inits=[0.32, 0.28, 0.24, 0.20, 0.16], reinject_w=0.22,
                pass_layer_scales=True,
            )],
            deep_sup_weights=[0.05, 0.10, 0.15, 0.20, 0.25, 0.25], gate_lr=1e-3,
        )

    raise ValueError(f"Unknown preset: {preset}")

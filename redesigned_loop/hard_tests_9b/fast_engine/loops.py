"""LoRA loop and multi-depth readout for Qwen3.5-9B and Qwen3.8-27B. Checkpoint keys and math match
first_engine/loops_9b.py and hard_tests_27b/loops_27b.py. Layer counts, sizes and budgets are read from the loaded
model."""
import copy
import math
from dataclasses import dataclass, field

import torch
from torch import nn

TARGETS = {
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "linear_attn": ("out_proj",),
    "self_attn": ("o_proj",),
}
SCALE = 2.0

# Reference constants used by the checkpoint checks
NUM_LAYERS_9B = 32
HIDDEN_9B = 4096
PARAMS_PER_RANK_LAYER_9B = 57_344

NUM_LAYERS_27B = 64
HIDDEN_27B = 5120
PARAMS_PER_RANK_LAYER_27B = 78_848


def text_stack(model: nn.Module) -> nn.Module:
    return getattr(model.model, "language_model", model.model)


def get_text_config(model: nn.Module):
    if hasattr(model.config, "get_text_config"):
        return model.config.get_text_config()
    lm = text_stack(model)
    return getattr(lm, "config", model.config)


def infer_params_per_rank_layer(model: nn.Module) -> tuple[int, int, int]:
    """Dynamically infer (num_base_layers, hidden_size, params_per_rank_layer) from the model."""
    lm = text_stack(model)
    base = model._parent[0] if hasattr(model, "_parent") else list(lm.layers)
    num_layers = len(base)
    cfg = get_text_config(model)
    hidden = int(cfg.hidden_size)

    layer0 = base[0]
    p_per_rank = 0
    for parent_name, projs in TARGETS.items():
        if not hasattr(layer0, parent_name):
            continue
        parent = getattr(layer0, parent_name)
        for proj in projs:
            if hasattr(parent, proj):
                lin = getattr(parent, proj)
                if hasattr(lin, "base"):
                    lin = lin.base
                p_per_rank += int(lin.in_features) + int(lin.out_features)
    return num_layers, hidden, p_per_rank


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
    """FP32 LoRA with optional per-pass rank-mixing matrices M (P, r, r) initialized to I_r."""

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
        h = h * self.scale
        if self.training and x.ndim >= 2 and x.shape[1] > 8192:
            return self.base(x) + (h.to(x.dtype) @ self.B.to(x.dtype).t())
        return self.base(x) + (h @ self.B.t()).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_pass(x, 0)


class PassLoRAView(nn.Module):
    def __init__(self, shared: LoRALinear, pass_idx: int):
        super().__init__()
        self.shared = shared
        self.pass_idx = pass_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared.forward_pass(x, self.pass_idx)


def wrap_layer_lora(
    base_layer: nn.Module,
    pos: int,
    r: int,
    scale: float,
    max_passes: int = 1,
    pass_mix: bool = False,
) -> tuple[nn.Module, dict]:
    v = shallow_copy_layer(base_layer, pos)
    shared = {}
    if r > 0:
        for parent_name, projs in TARGETS.items():
            if not hasattr(v, parent_name):
                continue
            parent = copy.copy(getattr(v, parent_name))
            parent._modules = dict(getattr(v, parent_name)._modules)
            for proj in projs:
                if hasattr(parent, proj):
                    mod = LoRALinear(getattr(parent, proj), r, scale, max_passes=max_passes, pass_mix=pass_mix)
                    parent._modules[proj] = mod
                    shared[(parent_name, proj)] = mod
            v._modules[parent_name] = parent
    return v, shared


def make_repeat_visit(base_layer: nn.Module, pos: int, shared: dict, pass_idx: int) -> nn.Module:
    v = shallow_copy_layer(base_layer, pos)
    by_parent: dict[str, list[tuple[str, LoRALinear]]] = {}
    for (pn, proj), mod in shared.items():
        by_parent.setdefault(pn, []).append((proj, mod))
    for pn, items in by_parent.items():
        parent = copy.copy(getattr(v, pn))
        parent._modules = dict(getattr(v, pn)._modules)
        for proj, mod in items:
            parent._modules[proj] = PassLoRAView(mod, pass_idx)
        v._modules[pn] = parent
    return v


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


class SaveState(nn.Module):
    def __init__(self, holder: dict, key: str, rep: int = 1):
        super().__init__()
        self.holder, self.key, self.rep = holder, key, rep

    def forward(self, hidden_states: torch.Tensor, **kw) -> torch.Tensor:
        if self.rep <= self.holder.get("depth", 1):
            self.holder[self.key] = hidden_states
        return hidden_states


class LoadState(nn.Module):
    def __init__(self, holder: dict, key: str):
        super().__init__()
        self.holder, self.key = holder, key

    def forward(self, hidden_states: torch.Tensor, **kw) -> torch.Tensor:
        return self.holder[self.key]


class PassEmbed(nn.Module):
    def __init__(self, holder: dict, rep: int, hidden: int, dev: torch.device):
        super().__init__()
        self.holder, self.rep = holder, rep
        self.e = nn.Parameter(torch.zeros(hidden, device=dev, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, **kw) -> torch.Tensor:
        if self.rep > self.holder.get("depth", 1):
            return hidden_states
        return (hidden_states.float() + self.e).to(hidden_states.dtype)


class ReinjectMix(nn.Module):
    def __init__(self, holder: dict, rep: int, hidden: int, dev: torch.device, w_init: float = 0.25):
        super().__init__()
        self.holder, self.rep = holder, rep
        self.g_ri = nn.Parameter(torch.full((hidden,), _logit(w_init), device=dev, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, **kw) -> torch.Tensor:
        if self.rep > self.holder.get("depth", 1):
            return hidden_states
        h0 = self.holder["h0"]
        w = torch.sigmoid(self.g_ri)
        x = ((1.0 - w) * hidden_states.float() + w * h0.float()).to(hidden_states.dtype)
        self.holder[f"x{self.rep}"] = x
        return x


class CondVisit(nn.Module):
    def __init__(self, layer: nn.Module, holder: dict, rep: int):
        super().__init__()
        self.layer, self.holder, self.rep = layer, holder, rep

    def forward(self, hidden_states: torch.Tensor, **kw) -> torch.Tensor:
        if self.rep > self.holder.get("depth", 1):
            return hidden_states
        return self.layer(hidden_states, **kw)


class DampedWrite(nn.Module):
    """Un-erased damped residual write with alpha_min floor to prevent gate collapse."""

    def __init__(
        self,
        holder: dict,
        rep: int,
        hidden: int,
        dev: torch.device,
        alpha_init: float = 0.20,
        alpha_min: float = 0.05,
    ):
        super().__init__()
        self.holder, self.rep, self.alpha_min = holder, rep, alpha_min
        eff_p = (alpha_init - alpha_min) / max(1e-4, 1.0 - alpha_min)
        self.g_alpha = nn.Parameter(torch.full((hidden,), _logit(eff_p), device=dev, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, **kw) -> torch.Tensor:
        if self.rep > self.holder.get("depth", 1):
            return hidden_states
        h_prev = self.holder[f"h{self.rep - 1}"]
        x_ref = self.holder[f"x{self.rep}"]
        alpha = self.alpha_min + (1.0 - self.alpha_min) * torch.sigmoid(self.g_alpha)
        return (h_prev.float() + alpha * (hidden_states.float() - x_ref.float())).to(hidden_states.dtype)


class ExitDirect(nn.Module):
    def __init__(self, holder: dict):
        super().__init__()
        self.holder = holder

    def forward(self, hidden_states: torch.Tensor, **kw) -> torch.Tensor:
        return self.holder[f"h{self.holder.get('depth', 1)}"]


@dataclass
class BlockSpec:
    start: int
    end: int
    max_passes: int = 3
    alpha_inits: list[float] = field(default_factory=lambda: [0.20, 0.20])
    alpha_min: float = 0.05
    reinject_w: float = 0.25
    pass_mix: bool = True
    pass_embed: bool = True


@dataclass
class LoopConfig:
    name: str
    ranks: list[int]
    num_layers: int
    hidden_size: int
    params_per_rank_layer: int
    blocks: list[BlockSpec] = field(default_factory=list)
    deep_sup_weights: list[float] = field(default_factory=list)
    budget_r_all: int = 4
    scale: float = SCALE
    gate_lr: float = 1e-3

    @property
    def max_trainable(self) -> int:
        return self.budget_r_all * self.num_layers * self.params_per_rank_layer


def is_trainable_param(name: str) -> bool:
    return name in ("A", "B", "M", "e", "g_ri", "g_alpha") or name.endswith(
        (".A", ".B", ".M", ".e", ".g_ri", ".g_alpha")
    )


def is_gate_param(name: str) -> bool:
    return name in ("M", "e", "g_ri", "g_alpha") or name.endswith((".M", ".e", ".g_ri", ".g_alpha"))


def build_loop(model: nn.Module, cfg: LoopConfig, seed: int = 4) -> dict:
    """Install a LoRA / LoRA-loop configuration on any Qwen3.5 model (untouched if ranks all 0)."""
    torch.manual_seed(seed)
    lm = text_stack(model)
    base, base_types, cfgs = model._parent
    num_layers = len(base)
    assert num_layers == cfg.num_layers and len(cfg.ranks) == num_layers

    if not cfg.blocks and all(r == 0 for r in cfg.ranks):
        lm.layers = nn.ModuleList(base)
        for c in cfgs:
            c.num_hidden_layers, c.layer_types = len(base), list(base_types)
        for p in model.parameters():
            p.requires_grad_(False)
        return {
            "holders": [],
            "holder": {},
            "trainable": {},
            "n_trainable": 0,
            "layout": [],
            "tail_start_pos": num_layers,
            "ctx": {},
            "hooks": [],
        }

    dev = base[0].mlp.down_proj.weight.device
    hidden = int(lm.config.hidden_size)
    assert hidden == cfg.hidden_size, f"Unexpected hidden_size={hidden} != {cfg.hidden_size}"
    pseudo = "linear_attention" if "linear_attention" in base_types else base_types[0]

    for b in cfg.blocks:
        assert 0 <= b.start < b.end <= num_layers
        assert len(b.alpha_inits) == b.max_passes - 1
    for a, b in zip(cfg.blocks, cfg.blocks[1:]):
        assert a.end <= b.start

    block_by_start = {b.start: (bi, b) for bi, b in enumerate(cfg.blocks)}
    holders = [{"depth": b.max_passes} for b in cfg.blocks]

    mods, types, layout = [], [], []
    tail_start_pos = num_layers

    def add(mod, kind, src, typ):
        mods.append(mod)
        types.append(typ)
        layout.append((kind, src))

    s = 0
    while s < num_layers:
        if s not in block_by_start:
            r = cfg.ranks[s]
            if r > 0:
                v, _ = wrap_layer_lora(base[s], len(mods), r, cfg.scale, max_passes=1, pass_mix=False)
                add(v, "outer_lora", s, base_types[s])
            else:
                add(shallow_copy_layer(base[s], len(mods)), "outer_frozen", s, base_types[s])
            s += 1
        else:
            bi, blk = block_by_start[s]
            h = holders[bi]
            add(SaveState(h, "h0", rep=1), f"b{bi}_save_h0", None, pseudo)
            if blk.pass_embed:
                add(PassEmbed(h, 1, hidden, dev), f"b{bi}_embed_1", None, pseudo)
            shared_map = {}
            for t in range(blk.start, blk.end):
                r = cfg.ranks[t]
                if r > 0:
                    vt, sh = wrap_layer_lora(
                        base[t], len(mods), r, cfg.scale, max_passes=blk.max_passes, pass_mix=blk.pass_mix
                    )
                    shared_map[t] = sh
                    add(vt, f"b{bi}_lora_p1", t, base_types[t])
                else:
                    add(shallow_copy_layer(base[t], len(mods)), f"b{bi}_frozen_p1", t, base_types[t])
            add(SaveState(h, "h1", rep=1), f"b{bi}_save_h1", None, pseudo)

            for rep in range(2, blk.max_passes + 1):
                add(ReinjectMix(h, rep, hidden, dev, w_init=blk.reinject_w), f"b{bi}_ri_{rep}", None, pseudo)
                if blk.pass_embed:
                    add(PassEmbed(h, rep, hidden, dev), f"b{bi}_embed_{rep}", None, pseudo)
                for t in range(blk.start, blk.end):
                    if t in shared_map:
                        vt = make_repeat_visit(base[t], len(mods), shared_map[t], pass_idx=rep - 1)
                    else:
                        vt = shallow_copy_layer(base[t], len(mods))
                    add(CondVisit(vt, h, rep), f"b{bi}_lora_rep{rep}", t, base_types[t])
                add(
                    DampedWrite(h, rep, hidden, dev, alpha_init=blk.alpha_inits[rep - 2], alpha_min=blk.alpha_min),
                    f"b{bi}_damped_{rep}",
                    None,
                    pseudo,
                )
                add(SaveState(h, f"h{rep}", rep=rep), f"b{bi}_save_h{rep}", None, pseudo)

            add(ExitDirect(h), f"b{bi}_exit", None, pseudo)
            if bi == len(cfg.blocks) - 1:
                tail_start_pos = len(mods)
            s = blk.end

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
    assert n_trainable <= cfg.max_trainable, f"OVER BUDGET ({cfg.budget_r_all}): {n_trainable:,} > {cfg.max_trainable:,}"

    ctx, hooks = {}, []
    for target_type in ("linear_attention", "full_attention"):
        idx = next((i for i, (_, src) in enumerate(layout) if src is not None and types[i] == target_type), None)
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


def set_depths(info: dict, depths: list[int]) -> None:
    assert len(depths) == len(info["holders"])
    for h, d in zip(info["holders"], depths):
        h["depth"] = d


def remove_hooks(info: dict) -> None:
    for h in info["hooks"]:
        h.remove()
    info["hooks"].clear()


def clear_loop_holders(model: nn.Module) -> None:
    """Release transient hidden-state tensors stored in loop holder dicts while preserving 'depth'."""
    lm = text_stack(model)
    seen: set[int] = set()
    for mod in list(lm.layers) + [getattr(model, "lm_head", None)]:
        if mod is None:
            continue
        h = getattr(mod, "holder", None)
        if isinstance(h, dict) and id(h) not in seen:
            seen.add(id(h))
            for k in list(h.keys()):
                if k != "depth":
                    del h[k]


class MultiDepthLMHead(nn.Module):
    """Zero-extra-parameter multi-depth readout inside model.forward (prob_avg, logprob_avg, loopcd, single)."""

    def __init__(self, base_head: nn.Module, norm: nn.Module, holder: dict, depths: list[int]):
        super().__init__()
        self.base_head = base_head
        self.norm = norm
        self.holder = holder
        self.depths = depths
        self.mode = "logprob_avg"
        self.weights = [1.0 / len(depths)] * len(depths)
        self.single_depth = depths[-1]
        self.cd_lam = 0.25

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        if self.mode == "single":
            return self.base_head(self.norm(self.holder[f"tail_{self.single_depth}"][:, -seq_len:, :]))

        if self.mode == "loopcd":
            z_lo = self.base_head(self.norm(self.holder[f"tail_{self.depths[0]}"][:, -seq_len:, :])).float()
            z_hi = self.base_head(self.norm(self.holder[f"tail_{self.depths[-1]}"][:, -seq_len:, :])).float()
            lp_lo = torch.log_softmax(z_lo, dim=-1)
            lp_hi = torch.log_softmax(z_hi, dim=-1)
            return ((1.0 + self.cd_lam) * lp_hi - self.cd_lam * lp_lo).to(hidden_states.dtype)

        active = [(w, d) for w, d in zip(self.weights, self.depths) if w > 0.0]
        zs = [self.base_head(self.norm(self.holder[f"tail_{d}"][:, -seq_len:, :])).float() for _, d in active]
        ws = [w for w, _ in active]
        if self.mode == "prob_avg":
            ps = [torch.softmax(z, dim=-1) for z in zs]
            p_mix = sum(w * p for w, p in zip(ws, ps))
            return torch.log(p_mix.clamp_min(1e-12)).to(hidden_states.dtype)
        if self.mode == "logprob_avg":
            lps = [torch.log_softmax(z, dim=-1) for z in zs]
            return sum(w * lp for w, lp in zip(ws, lps)).to(hidden_states.dtype)
        raise ValueError(self.mode)


def combine_dual_depth_logits(
    head: MultiDepthLMHead,
    z_d1: torch.Tensor,
    z_d2: torch.Tensor,
    out_dtype: torch.dtype,
    chunk_rows: int = 64,
) -> torch.Tensor:
    """Exact bit-for-bit dual-depth readout combination for batched 2B tail execution."""
    if head.mode == "single":
        chosen = z_d1 if head.single_depth == head.depths[0] else z_d2
        return chosen.to(out_dtype)

    orig_shape = z_d1.shape
    V = orig_shape[-1]
    z1_2d = z_d1.reshape(-1, V)
    z2_2d = z_d2.reshape(-1, V)
    n_rows = z1_2d.shape[0]
    out_2d = torch.empty((n_rows, V), dtype=out_dtype, device=z_d1.device)

    w1 = float(head.weights[0]) if len(head.weights) > 0 else 0.0
    w2 = float(head.weights[1]) if len(head.weights) > 1 else 0.0

    for s in range(0, n_rows, chunk_rows):
        e = min(n_rows, s + chunk_rows)
        c1 = z1_2d[s:e]
        c2 = z2_2d[s:e]
        if head.mode == "loopcd":
            lp_lo = torch.log_softmax(c1.float(), dim=-1)
            lp_hi = torch.log_softmax(c2.float(), dim=-1)
            out_2d[s:e].copy_(((1.0 + head.cd_lam) * lp_hi - head.cd_lam * lp_lo).to(out_dtype))
        elif head.mode == "prob_avg":
            acc = None
            if w1 > 0.0:
                acc = w1 * torch.softmax(c1.float(), dim=-1)
            if w2 > 0.0:
                p2 = torch.softmax(c2.float(), dim=-1)
                acc = (w2 * p2) if acc is None else acc.add_(p2, alpha=w2)
            assert acc is not None
            out_2d[s:e].copy_(torch.log(acc.clamp_min_(1e-12)).to(out_dtype))
        elif head.mode == "logprob_avg":
            acc = None
            if w1 > 0.0:
                acc = torch.log_softmax(c1.float(), dim=-1).mul_(w1)
            if w2 > 0.0:
                lp2 = torch.log_softmax(c2.float(), dim=-1)
                acc = lp2.mul_(w2) if acc is None else acc.add_(lp2, alpha=w2)
            assert acc is not None
            out_2d[s:e].copy_(acc.to(out_dtype))
        else:
            raise ValueError(head.mode)

    return out_2d.view(orig_shape)


def install_multidepth_tails(model: nn.Module, info: dict, depths: list[int]) -> MultiDepthLMHead:
    lm = text_stack(model)
    holder = info["holder"]
    tail_pos = info["tail_start_pos"]
    orig_types = list(lm.config.layer_types)
    pseudo = "linear_attention" if "linear_attention" in orig_types else orig_types[0]

    new_mods = list(lm.layers[:tail_pos])
    new_types = list(orig_types[:tail_pos])
    tail_mods = list(lm.layers[tail_pos:])
    tail_types = list(orig_types[tail_pos:])

    for d in depths:
        new_mods.append(LoadState(holder, f"h{d}"))
        new_types.append(pseudo)
        for tm, tt in zip(tail_mods, tail_types):
            new_mods.append(shallow_copy_layer(tm, len(new_mods)))
            new_types.append(tt)
        new_mods.append(SaveState(holder, f"tail_{d}", rep=1))
        new_types.append(pseudo)

    lm.layers = nn.ModuleList(new_mods)
    for c in model._parent[2]:
        c.num_hidden_layers = len(new_mods)
        c.layer_types = new_types

    head = MultiDepthLMHead(model.lm_head, lm.norm, holder, depths)
    model.lm_head = head
    return head


def make_nonunif_preset(
    name: str,
    start: int,
    end: int,
    num_layers: int,
    hidden_size: int,
    params_per_rank_layer: int,
    budget_r_all: int = 4,
    r_outer: int = 1,
    max_passes: int = 3,
    alpha_init: float = 0.20,
    alpha_min: float = 0.05,
    reinject_w: float = 0.25,
    deep_sup: list[float] | None = None,
) -> LoopConfig:
    """Allocate max integer inner ranks inside [start, end) strictly <= budget_r_all * L * params_per_rank."""
    L = end - start
    n_outer = num_layers - L
    max_p = budget_r_all * num_layers * params_per_rank_layer
    overhead = (3 * max_passes - 2) * hidden_size
    avail_rank_slots = budget_r_all * num_layers - n_outer * r_outer
    for drop in range(0, 8):
        tot_inner_r = avail_rank_slots - drop
        base_r, rem = divmod(tot_inner_r, L)
        inner_ranks = [base_r] * (L - rem) + [base_r + 1] * rem
        m_params = sum(4 * max_passes * (r * r) for r in inner_ranks)
        total_params = (n_outer * r_outer + sum(inner_ranks)) * params_per_rank_layer + m_params + overhead
        if total_params <= max_p:
            ranks = [r_outer] * start + inner_ranks + [r_outer] * (num_layers - end)
            ds = deep_sup or (
                [0.15, 0.20, 0.25, 0.40]
                if max_passes == 4
                else [0.20, 0.30, 0.50]
                if max_passes == 3
                else [1.0 / max_passes] * max_passes
            )
            return LoopConfig(
                name=name,
                ranks=ranks,
                num_layers=num_layers,
                hidden_size=hidden_size,
                params_per_rank_layer=params_per_rank_layer,
                budget_r_all=budget_r_all,
                blocks=[
                    BlockSpec(
                        start=start,
                        end=end,
                        max_passes=max_passes,
                        alpha_inits=[alpha_init] * (max_passes - 1),
                        alpha_min=alpha_min,
                        reinject_w=reinject_w,
                    )
                ],
                deep_sup_weights=ds,
                gate_lr=1e-3,
            )
    raise ValueError(f"Cannot fit {name} inside budget_r_all={budget_r_all}")


def get_preset(
    preset: str,
    num_layers: int,
    hidden_size: int,
    params_per_rank_layer: int,
    budget_r_all: int = 4,
    alpha_init: float = 0.20,
) -> LoopConfig:
    if preset == "untouched":
        return LoopConfig(
            name="untouched",
            ranks=[0] * num_layers,
            num_layers=num_layers,
            hidden_size=hidden_size,
            params_per_rank_layer=params_per_rank_layer,
            blocks=[],
            budget_r_all=budget_r_all,
        )
    if preset == "all_layer":
        return LoopConfig(
            name=f"all_layer_r{budget_r_all}",
            ranks=[budget_r_all] * num_layers,
            num_layers=num_layers,
            hidden_size=hidden_size,
            params_per_rank_layer=params_per_rank_layer,
            blocks=[],
            budget_r_all=budget_r_all,
        )
    if preset.startswith("loop_"):
        parts = preset.split("_")
        s, e, p = int(parts[1]), int(parts[2]), int(parts[3].lstrip("p"))
        r_out = 1 if budget_r_all <= 4 else 2
        return make_nonunif_preset(
            preset,
            s,
            e,
            num_layers=num_layers,
            hidden_size=hidden_size,
            params_per_rank_layer=params_per_rank_layer,
            budget_r_all=budget_r_all,
            r_outer=r_out,
            max_passes=p,
            alpha_init=alpha_init,
        )
    if preset.startswith("dual_"):
        parts = preset.split("_")
        s1, e1, e2, p = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4].lstrip("p"))
        L = (e1 - s1) + (e2 - e1)
        n_outer = num_layers - L
        r_out = 1 if budget_r_all <= 4 else 2
        max_p = budget_r_all * num_layers * params_per_rank_layer
        overhead = 2 * (3 * p - 2) * hidden_size
        avail = budget_r_all * num_layers - n_outer * r_out
        for drop in range(0, 8):
            tot_r = avail - drop
            base_r, rem = divmod(tot_r, L)
            inner = [base_r] * (L - rem) + [base_r + 1] * rem
            m_p = sum(4 * p * (r * r) for r in inner)
            if (n_outer * r_out + sum(inner)) * params_per_rank_layer + m_p + overhead <= max_p:
                ranks = [r_out] * s1 + inner + [r_out] * (num_layers - e2)
                ds = [0.20, 0.30, 0.50] if p == 3 else [0.15, 0.20, 0.25, 0.40]
                return LoopConfig(
                    name=preset,
                    ranks=ranks,
                    num_layers=num_layers,
                    hidden_size=hidden_size,
                    params_per_rank_layer=params_per_rank_layer,
                    budget_r_all=budget_r_all,
                    blocks=[
                        BlockSpec(start=s1, end=e1, max_passes=p, alpha_inits=[alpha_init] * (p - 1), reinject_w=0.25),
                        BlockSpec(start=e1, end=e2, max_passes=p, alpha_inits=[alpha_init] * (p - 1), reinject_w=0.25),
                    ],
                    deep_sup_weights=ds,
                    gate_lr=1e-3,
                )
    raise ValueError(f"Unknown preset: {preset}")


def get_preset_for_model(model: nn.Module, preset: str, budget_r_all: int = 4, alpha_init: float = 0.20) -> LoopConfig:
    num_layers, hidden_size, params_per_rank_layer = infer_params_per_rank_layer(model)
    return get_preset(
        preset,
        num_layers=num_layers,
        hidden_size=hidden_size,
        params_per_rank_layer=params_per_rank_layer,
        budget_r_all=budget_r_all,
        alpha_init=alpha_init,
    )


def get_preset_9b(preset: str, budget_r_all: int = 4, alpha_init: float = 0.20) -> LoopConfig:
    return get_preset(preset, NUM_LAYERS_9B, HIDDEN_9B, PARAMS_PER_RANK_LAYER_9B, budget_r_all, alpha_init)


def get_preset_27b(preset: str, budget_r_all: int = 4, alpha_init: float = 0.20) -> LoopConfig:
    return get_preset(preset, NUM_LAYERS_27B, HIDDEN_27B, PARAMS_PER_RANK_LAYER_27B, budget_r_all, alpha_init)

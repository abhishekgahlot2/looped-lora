"""The three arm kinds, installed in place on a model's decoder stack.

twin       LoRA on layers [start, end), one pass. With [0, L) this is the all-layer adapter.
loop       The same adapters on [start, end); the block is visited PASSES times. Repeat k >= 2 takes 0.5 h_(k-1) + 0.5 h_0 as input
           (h_0 = block input, fixed re-injection) and an exit gate returns h_1 + a (h_P - h_1), P = the pass count being read.
           gate "channel" / "token" replaces the re-injection with a learned write after each repeat; "token+ri" keeps both.
layerwise  UpLoop-style: LoRA on every layer; each layer in [start, end) is followed in place by PASSES - 1 repeat visits that reuse
           its adapter and scale their mixer and MLP writes by learned branch gates. No re-injection.

Every visit is its own entry in the expanded layer list with its own cache slot; marker modules (Save, Reinject, GatedWrite,
ExitGate, LocalDepth) sit in the list as pseudo-layers whose cache slot is never used.
"""
import math

import torch
from torch import nn

from .lora import TARGETS, LoRALinear, lora_visit, lora_visit_shared, mixer_of, shallow_copy_layer, text_stack

PASSES = 4  # visits built for every looped arm; training always exits after visit 4
SCALE = 2.0  # LoRA multiplier for every rank (PEFT lora_alpha = 2r)
REINJECT_W = 0.5
GATE_LOGIT = math.log(0.3 / 0.7)  # every learned gate starts at sigmoid(.) = 0.3


def lerp_exact(start: torch.Tensor, end: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """start + w (end - start), exact at w = 0 and w = 1 on every backend (the two-branch form of CUDA / CPU torch.lerp)."""
    return torch.where(w < 0.5, start + w * (end - start), end - (end - start) * (1 - w))


class _Mix(torch.autograd.Function):
    """lerp_exact in FP32 on the inputs' dtype, saving only the inputs (autograd through the FP32 form would hold two FP32 copies of
    end - start per mix). Same values; gradients (1 - w) g, w g and sum(g (end - start)) in FP32."""

    @staticmethod
    def forward(ctx, start, end, w):
        ctx.save_for_backward(start, end, w)
        return lerp_exact(start.float(), end.float(), w).to(start.dtype)

    @staticmethod
    def backward(ctx, g):
        start, end, w = ctx.saved_tensors
        g = g.float()
        return (g * (1 - w)).to(start.dtype), (g * w).to(end.dtype), (g * (end.float() - start.float())).sum().reshape(w.shape)


class Save(nn.Module):
    """Stores the residual stream under holder[key]; identity."""

    def __init__(self, holder: dict, key: str):
        super().__init__()
        self.holder, self.key = holder, key

    def forward(self, hidden_states, *a, **k):
        self.holder[self.key] = hidden_states
        return hidden_states


class Reinject(nn.Module):
    """Before repeat visit k >= 2: input = (1 - w) h_(k-1) + w h_0 with a fixed w (not learned)."""

    def __init__(self, holder: dict, w: float = REINJECT_W):
        super().__init__()
        self.holder, self.w = holder, w

    def forward(self, hidden_states, *a, **k):
        w = torch.tensor(self.w, device=hidden_states.device)
        return _Mix.apply(hidden_states, self.holder["h0"], w)


class GatedWrite(nn.Module):
    """Gated write of repeat visit k: state = h_(k-1) + beta (y_k - h_(k-1)), y_k = this visit's block output. form "channel":
    beta = sigmoid(8 g), one learned vector per visit; form "token": beta = sigmoid(g[:-1] . z + g[-1]), z = h_(k-1) / rms(h_(k-1)).
    Both start at beta = 0.3 (the token weights start at 0)."""

    def __init__(self, holder: dict, k: int, hidden: int, form: str, dev: torch.device):
        super().__init__()
        assert form in ("channel", "token"), form
        self.holder, self.k, self.form = holder, k, form
        b0 = GATE_LOGIT
        init = torch.full((hidden,), b0 / 8) if form == "channel" else torch.cat([torch.zeros(hidden), torch.tensor([b0])])
        self.g = nn.Parameter(init.to(dev, torch.float32))

    def beta(self, prev: torch.Tensor) -> torch.Tensor:
        if self.form == "channel":
            return torch.sigmoid(8 * self.g)
        z = prev * torch.rsqrt(prev.pow(2).mean(-1, keepdim=True) + 1e-6)
        return torch.sigmoid(z @ self.g[:-1] + self.g[-1]).unsqueeze(-1)

    def forward(self, hidden_states, *a, **k):
        prev = self.holder[f"h{self.k - 1}"].float()
        return (prev + self.beta(prev) * (hidden_states.float() - prev)).to(hidden_states.dtype)


class ExitGate(nn.Module):
    """Loop output h_1 + a (h_P - h_1), P = holder["depth"] (visits after P still run but cannot reach the output). `a` is set by the
    trainer (ramped 0 -> 1) and is 1 at evaluation; P = 1 returns h_1 exactly."""

    def __init__(self, holder: dict, a: float = 0.0):
        super().__init__()
        self.holder, self.a = holder, a

    def forward(self, hidden_states, *a, **k):
        h1, P = self.holder["h1"], self.holder["depth"]
        if P == 1:
            return h1
        hp = self.holder[f"h{P}"]
        return (h1.float() + self.a * (hp.float() - h1.float())).to(h1.dtype)


class BranchGate(nn.Module):
    """A layer-wise repeat visit's mixer or MLP residual write, scaled by a learned hidden-wise gate sigmoid(8 g) (init 0.3)."""

    def __init__(self, inner: nn.Module, hidden: int, dev: torch.device):
        super().__init__()
        self.inner = inner
        self.g = nn.Parameter(torch.full((hidden,), GATE_LOGIT / 8, device=dev, dtype=torch.float32))

    def forward(self, x):
        y = self.inner(x)
        return y * torch.sigmoid(8 * self.g).to(y.dtype)


class LocalVisit(nn.Module):
    """Visit `rep` >= 2 of a layer in a layer-wise loop; identity when holder["depth"] < rep, so depth d runs each looped layer d
    times in place (only visits <= d are computed)."""

    def __init__(self, layer: nn.Module, holder: dict, rep: int):
        super().__init__()
        self.layer, self.holder, self.rep = layer, holder, rep

    def forward(self, hidden_states, *a, **k):
        return hidden_states if self.rep > self.holder["depth"] else self.layer(hidden_states, *a, **k)


class LocalDepth(ExitGate):
    """Depth marker of a layer-wise loop: identity. Being an ExitGate, trainer and scorer set holder["depth"] through it."""

    def forward(self, hidden_states, *a, **k):
        return hidden_states


def _gate_writes(v: nn.Module, hidden: int, dev: torch.device) -> None:
    """Wrap a repeat visit's MLP down projection and mixer output projection in BranchGates (the visit's own module dicts only)."""
    v._modules["mlp"]._modules["down_proj"] = BranchGate(v._modules["mlp"]._modules["down_proj"], hidden, dev)
    for name in ("linear_attn", "self_attn"):
        if name in v._modules:
            n = TARGETS[name][0]
            v._modules[name]._modules[n] = BranchGate(v._modules[name]._modules[n], hidden, dev)


def _is_trainable(name: str) -> bool:
    return name.endswith((".A", ".B", ".g")) or name == "g"


def build(model: nn.Module, kind: str, start: int, end: int, rank: int | list[int] | tuple[int, ...], seed: int,
          gate: str | None = None) -> tuple[list[tuple[str, int | None]], dict[str, nn.Parameter]]:
    """Install arm `kind` on layers [start, end) in place; returns the layout [(entry kind, source layer)] and the trainable tensors
    by name ("<position>.<parameter path>", first position of a shared tensor). The parent's layers are captured once
    (model._parent), so arms can be rebuilt in any order from the same frozen weights. A twin's rank may be a per-layer list,
    indexed by source layer (the 0.8B all-layer adapter: rank 2 on every third layer, 3 elsewhere)."""
    assert kind in ("twin", "loop", "layerwise") and start < end and (gate is None or kind == "loop"), (kind, start, end, gate)
    per_layer = isinstance(rank, (list, tuple))
    assert not per_layer or kind == "twin", (kind, "a per-layer rank list is for the twin kind only")
    lm = text_stack(model)
    if not hasattr(model, "_parent"):
        types0 = getattr(lm.config, "layer_types", None) or ["full_attention"] * len(lm.layers)  # Granite's config has none
        model._parent = (list(lm.layers), list(types0), list({id(c): c for c in (lm.config, model.config.get_text_config())}.values()))
    base, base_types, cfgs = model._parent
    pseudo = "linear_attention" if "linear_attention" in base_types else base_types[0]  # marker modules need a valid mask type
    dev = base[0].mlp.down_proj.weight.device
    hidden = base[0].mlp.down_proj.weight.shape[0]
    torch.manual_seed(seed)  # adapters are built in layer order: equal seeds and shapes give equal initial adapters across arms
    holder, mods, types, layout, first = {}, [], [], [], {}

    def add(m: nn.Module, what: str, s: int | None, typ: str) -> None:
        mods.append(m)
        types.append(typ)
        layout.append((what, s))

    for s in range(len(base)):
        inside = start <= s < end
        if kind == "layerwise":  # every layer adapted once; each layer of [start, end) then runs PASSES - 1 gated repeats in place
            first[s] = lora_visit(base[s], len(mods), rank, SCALE)
            add(first[s], "lora", s, base_types[s])
            if inside:
                for rep in range(2, PASSES + 1):
                    v = lora_visit_shared(base[s], len(mods), first[s])
                    _gate_writes(v, hidden, dev)
                    add(LocalVisit(v, holder, rep), "lora_rep", s, base_types[s])
            if s == len(base) - 1:
                holder["depth"] = PASSES
                add(LocalDepth(holder), "local_depth", None, pseudo)
            continue
        if kind == "loop" and s == start:
            add(Save(holder, "h0"), "save_h0", None, pseudo)
        if inside:  # loop visit 1 is adapted too; the repeat visits below share these adapter modules
            first[s] = lora_visit(base[s], len(mods), rank[s] if per_layer else rank, SCALE)
            add(first[s], "lora", s, base_types[s])
        else:
            add(shallow_copy_layer(base[s], len(mods)), "plain", s, base_types[s])
        if kind == "loop" and s == end - 1:
            holder["depth"] = PASSES
            add(Save(holder, "h1"), "save_h1", None, pseudo)
            for rep in range(2, PASSES + 1):
                if gate is None or gate.endswith("+ri"):
                    add(Reinject(holder), "reinject", None, pseudo)
                for t in range(start, end):
                    add(lora_visit_shared(base[t], len(mods), first[t]), "lora", t, base_types[t])
                if gate is not None:
                    add(GatedWrite(holder, rep, hidden, gate.split("+")[0], dev), "write_gate", None, pseudo)
                add(Save(holder, f"h{rep}"), f"save_h{rep}", None, pseudo)
            add(ExitGate(holder), "exit_gate", None, pseudo)
    lm.layers = nn.ModuleList(mods)
    for c in cfgs:  # DynamicCache(config) then allocates one cache layer per position of the expanded list
        c.num_hidden_layers, c.layer_types = len(mods), types
    for p in model.parameters():
        p.requires_grad_(False)
    trainable, seen = {}, set()  # one entry per tensor (first position): shared repeats must not reach the optimizer twice
    for pos, m in enumerate(lm.layers):
        for n, p in m.named_parameters():
            if _is_trainable(n) and id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                trainable[f"{pos}.{n}"] = p
    (_attest_layerwise if kind == "layerwise" else _attest_block)(model, layout, kind, start, end)
    _attest_trainable(model)
    return layout, trainable


def twin_in_loop(model: nn.Module, start: int, end: int, rank: int, seed: int, sd: dict[str, torch.Tensor]) -> dict[str, nn.Parameter]:
    """A twin's trained tensors `sd` run in the loop's structure (kind loop, same block and rank, fixed
    re-injection), with no training. A twin tensor's position maps to its source layer through the twin's own layout, then to that
    layer's first visit in the loop layout, whose adapters the repeat visits share. Returns the loop layout's trainable tensors."""
    lay_t, tr_t = build(model, "twin", start, end, rank, seed)
    assert set(sd) == set(tr_t), "checkpoint does not match the twin's layout"
    src = {pos: s for pos, (what, s) in enumerate(lay_t) if what == "lora"}
    lay_l, tr_l = build(model, "loop", start, end, rank, seed)
    first = {}
    for pos, (what, s) in enumerate(lay_l):
        if what == "lora":
            first.setdefault(s, pos)
    mapped = {}
    for n, t in sd.items():
        pos, rest = n.split(".", 1)
        mapped[f"{first[src[int(pos)]]}.{rest}"] = t
    assert set(mapped) == set(tr_l), "the twin's tensors do not cover the loop's adapter exactly"
    with torch.no_grad():
        for n, p in tr_l.items():
            assert p.shape == mapped[n].shape, n
            p.copy_(mapped[n].to(p.device, p.dtype))
    return tr_l


def set_passes(model: nn.Module, passes: int, a: float = 1.0) -> None:
    """Read a looped arm at `passes` visits (evaluation uses a = 1); no-op for one-pass arms."""
    for g in text_stack(model).layers:
        if isinstance(g, ExitGate):
            g.a, g.holder["depth"] = a, passes


def _attest_block(model: nn.Module, layout: list, kind: str, start: int, end: int) -> None:
    """Fail closed unless every visit runs its source layer's weights with its own cache slot and adapters sit only on [start, end)."""
    lm, base, L = text_stack(model), model._parent[0], end - start
    P = PASSES if kind == "loop" else 1
    n_lora = 0
    for pos, (what, s) in enumerate(layout):
        m = lm.layers[pos]
        if s is None:
            continue
        mix, src = mixer_of(m), mixer_of(base[s])
        assert mix.layer_idx == pos and mix is not src, (pos, s, "own cache slot")
        loras = [x for x in m.modules() if isinstance(x, LoRALinear)]
        if what == "plain":
            assert m.mlp is base[s].mlp and not loras, (pos, s, "plain visit must be the parent's computation")
            assert all(a is b for a, b in zip(mix._modules.values(), src._modules.values())), (pos, s, "plain mixer shares parent modules")
        else:
            n_lora += 1
            assert start <= s < end and len(loras) == 4, (pos, s, len(loras))
            mlp = (m.mlp.gate_proj, m.mlp.up_proj, m.mlp.down_proj)
            assert all(x.base is getattr(base[s].mlp, n) for x, n in zip(mlp, TARGETS["mlp"])), (pos, s)
            out = mix._modules.get("out_proj") or mix._modules.get("o_proj")
            assert isinstance(out, LoRALinear) and out.base is (src._modules.get("out_proj") or src._modules.get("o_proj")), (pos, s)
    assert n_lora == P * L, (kind, n_lora)
    if kind == "loop":  # h0 before visit 1, h1..hP after each visit, P - 1 re-injections and / or write gates, one exit gate
        kinds = [kd for kd, _ in layout]
        assert kinds.count("save_h0") == kinds.count("exit_gate") == 1, (kind, "markers")
        n_mix = P - 1
        assert kinds.count("reinject") in (0, n_mix) and kinds.count("write_gate") in (0, n_mix) \
            and kinds.count("reinject") + kinds.count("write_gate") >= n_mix, (kind, "mix kinds per repeat")
        for t in range(start, end):
            vis = [p for p, (kd, s) in enumerate(layout) if kd == "lora" and s == t]
            ad = {tuple(id(x) for x in lm.layers[p].modules() if isinstance(x, LoRALinear)) for p in vis}
            slots = {mixer_of(lm.layers[p]).layer_idx for p in vis}
            assert len(vis) == P and len(ad) == 1 and len(slots) == P, (kind, t, "shared adapters, own slots")
    uniq = {id(x) for x in lm.layers.modules() if isinstance(x, LoRALinear)}
    assert len(uniq) == 4 * L, (kind, len(uniq), "adapter sets")


def _attest_layerwise(model: nn.Module, layout: list, kind: str, start: int, end: int) -> None:
    """Every layer has one adapted visit; each layer of [start, end) has PASSES - 1 more (LocalVisit with gated writes), all with
    their own cache slot and all sharing the first visit's adapters; one depth marker."""
    lm, base = text_stack(model), model._parent[0]
    assert [kd for kd, _ in layout].count("local_depth") == 1, (kind, "one depth marker")
    for s in range(len(base)):
        vis = [p for p, (kd, t) in enumerate(layout) if t == s]
        assert len(vis) == (PASSES if start <= s < end else 1), (kind, s, len(vis))
        sets = []
        for n, p in enumerate(vis):
            m = lm.layers[p]
            assert isinstance(m, LocalVisit) == (n > 0) and (n == 0 or m.rep == n + 1), (kind, s, n)
            v = m.layer if n else m
            mix, src = mixer_of(v), mixer_of(base[s])
            assert mix.layer_idx == p and mix is not src, (kind, s, p, "own cache slot")
            loras = [x for x in v.modules() if isinstance(x, LoRALinear)]
            gates = [x for x in v.modules() if isinstance(x, BranchGate)]
            assert len(loras) == 4 and len(gates) == (2 if n else 0), (kind, s, n, len(loras), len(gates))
            down = v.mlp.down_proj.inner if n else v.mlp.down_proj
            parent = (base[s].mlp.gate_proj, base[s].mlp.up_proj, base[s].mlp.down_proj)
            assert (v.mlp.gate_proj.base, v.mlp.up_proj.base, down.base) == parent, (kind, s)
            sets.append(tuple(id(x) for x in loras))
        assert len(set(sets)) == 1, (kind, s, "repeats share the first visit's adapters")


def _attest_trainable(model: nn.Module) -> None:
    """Only the declared tensors (LoRA A / B, gates g) are trainable."""
    lm = text_stack(model)
    want = {n for n, p in model.named_parameters() if p.requires_grad}  # a shared tensor is listed once, at its first position
    prefix = "model.language_model.layers" if hasattr(model.model, "language_model") else "model.layers"
    seen, got = set(), set()
    for pos, m in enumerate(lm.layers):
        for n, p in m.named_parameters():
            if _is_trainable(n) and id(p) not in seen:
                seen.add(id(p))
                got.add(f"{prefix}.{pos}.{n}")
    assert want == got, (sorted(want ^ got)[:5], "only declared tensors are trainable")

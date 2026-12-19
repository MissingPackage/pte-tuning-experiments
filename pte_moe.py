"""PTE on the routed experts of a Qwen4-MoE style block (fused experts.gate_up_proj [E, 2I, H]).

Each expert's gate half (gate_up_proj[e, :I], one 4-KiB page per row when H = 2048) gets its own
PTEGatePeriodic over a zero-copy view, so swaps stay inside one expert, as in the dense case they stay
inside one gate_proj. Module ids are composite, layer * ID_STRIDE + expert, so the edit tuples, the
budget pruning and random_pte of the dense code work unchanged. The experts' forward is the eager loop
of transformers' Qwen4MoeTextExperts, with the gate matmul going through the PTE module.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from pte_periodic import PTEGatePeriodic

ID_STRIDE = 1024


class _GateView(nn.Module):
    """Stand-in nn.Linear for PTEGatePeriodic: weight is a view, nothing is copied."""

    def __init__(self, w):
        super().__init__()
        self.weight = w
        self.bias = None


class PTERoutedExperts(nn.Module):
    def __init__(self, experts: nn.Module, layer_idx: int, **kw):
        super().__init__()
        self.orig = [experts]  # list: not registered as a submodule (keeps parameters() to the PTE ones)
        self.num_experts = experts.num_experts
        self.I = experts.intermediate_dim
        self.act_fn = experts.act_fn
        W = experts.gate_up_proj.detach()
        self.register_buffer("gate_up", W, persistent=False)        # frozen, shared storage
        self.register_buffer("down", experts.down_proj.detach(), persistent=False)
        self.pte = nn.ModuleList()
        basis = None
        for e in range(self.num_experts):
            m = PTEGatePeriodic(_GateView(W[e, : self.I]), layer_idx * ID_STRIDE + e, **kw)
            # swap_basis is [1+G(G-1)/2, G, G] fp32 = 2 MB, identical in every module: share one copy
            basis = m.swap_basis if basis is None else basis
            m.swap_basis = basis
            self.pte.append(m)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            gate = self.pte[e](x)
            up = F.linear(x, self.gate_up[e, self.I:])
            h = F.linear(self.act_fn(gate) * up, self.down[e])
            h = h * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, h.to(out.dtype))
        return out


def wrap_routed(layer_list, layer_indices, **kw) -> Dict[int, PTEGatePeriodic]:
    """Replaces mlp.experts of the given layers; returns {composite id: per-expert PTE module}."""
    out = {}
    for i in layer_indices:
        mlp = layer_list[i].mlp
        w = PTERoutedExperts(mlp.experts, i, **kw)
        mlp.experts = w
        for m in w.pte:
            out[m.layer_idx] = m
    return out


def unwrap_routed(layer_list):
    for layer in layer_list:
        mlp = getattr(layer, "mlp", None)
        if isinstance(getattr(mlp, "experts", None), PTERoutedExperts):
            mlp.experts = mlp.experts.orig[0]

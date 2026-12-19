"""Generalisation of the repo's PTEGateLinear (swap mode) to any row width.

The repo supports two layouts only: rows of exactly 2 pages (in_features 4096) and pages holding whole
rows (in_features 1024). Qwen3.8-27B has in_features 5120: a row is 2.5 pages of 4 KiB.

Here the flat bf16 weight is cut into 4-KiB pages (2048 values), as in memory. The smallest block of
whole rows that is also a whole number of pages is a "period": lcm(in, 2048) values, i.e. k rows and
P pages. Page h of a period ("phase" h) always covers the same (row-in-period, column) cells, so
swapping page h of period u with page h of period v is exactly a page-table swap of two physical
pages, and in the forward pass it permutes the phase-h partial outputs of periods u and v.
in=4096 gives P=2, k=1 (the repo's two_pages_per_row); in=1024 gives P=1, k=2 (multi_rows_per_page);
in=5120 gives P=5, k=2; in=2048 gives P=1, k=1.
The routing (Gumbel-softmax + straight-through over 1 identity + C(G,2) swaps per group) is the
repo's own code, inherited.
"""
import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pte_module import BF16_PER_PAGE, PTEGateLinear, build_group_indices


class PTEGatePeriodic(PTEGateLinear):
    def __init__(self, orig_linear: nn.Linear, layer_idx: int, mode: str = "swap", group_size: int = 32,
                 strategy: str = "norm_diverse", alpha_init: float = 1.5, seed: int = 42):
        nn.Module.__init__(self)
        assert mode == "swap", "only swap mode is generalised"
        assert orig_linear.bias is None
        self.layer_idx, self.mode, self.group_size = layer_idx, mode, group_size
        self.out_features, self.in_features = orig_linear.weight.shape
        self.register_buffer("weight", orig_linear.weight.detach())
        self.weight.requires_grad_(False)
        period = math.lcm(self.in_features, BF16_PER_PAGE)
        self.k = period // self.in_features          # rows per period
        self.P = period // BF16_PER_PAGE              # pages per period (phases)
        assert self.out_features % self.k == 0
        self.U = self.out_features // self.k          # periods
        assert self.U % group_size == 0, f"periods {self.U} not divisible by G={group_size}"
        self.num_groups = self.U // group_size
        self.pages_per_layer = self.U * self.P
        self.layout = "periodic"
        # segments of each phase: list of (row_in_period, c0, c1)
        self.segs = []
        for h in range(self.P):
            s, e, segs = h * BF16_PER_PAGE, (h + 1) * BF16_PER_PAGE, []
            while s < e:
                j, c0 = divmod(s, self.in_features)
                c1 = min(self.in_features, c0 + (e - s))
                segs.append((j, c0, c1))
                s += c1 - c0
            self.segs.append(segs)
        pages = self.weight.reshape(self.U, self.P, BF16_PER_PAGE)
        idx, inv = [], []
        for h in range(self.P):
            i_h, v_h = build_group_indices(pages[:, h, :], group_size, strategy, seed + layer_idx * self.P + h)
            idx.append(i_h)
            inv.append(v_h)
        self.register_buffer("idx", torch.stack(idx).to(self.weight.device))    # [P, ng, G]
        self.register_buffer("inv", torch.stack(inv).to(self.weight.device))    # [P, U]
        G = group_size
        pairs = [(u, v) for u in range(G) for v in range(u + 1, G)]
        self.num_opts = 1 + len(pairs)
        basis = torch.eye(G, device=self.weight.device).repeat(self.num_opts, 1, 1)
        for o, (u, v) in enumerate(pairs, start=1):
            basis[o, u, u] = basis[o, v, v] = 0.0
            basis[o, u, v] = basis[o, v, u] = 1.0
        self.register_buffer("swap_basis", basis)
        self.swap_pairs = pairs
        init = torch.zeros(self.num_groups, self.num_opts, device=self.weight.device)
        init[:, 0] = alpha_init
        self.logits = nn.ParameterList([nn.Parameter(init.clone()) for _ in range(self.P)])
        self.tau, self.gumbel_scale = 1.0, 0.0
        self.hard_eval = self.identity_mode = False
        self.pruned_targets = None
        Wv = self.weight.view(self.U, self.k, self.in_features)
        # contiguous copies of each segment's weights, [U, c1-c0]; not buffers (not saved)
        self._segw = [[Wv[:, j, c0:c1].contiguous() for (j, c0, c1) in segs] for segs in self.segs]

    def expected_active_edits(self):
        return sum((1.0 - F.softmax(l / self.tau, dim=-1)[:, 0]).sum() for l in self.logits)

    @torch.no_grad()
    def count_hard_edits(self):
        return sum(int((l.argmax(dim=-1) > 0).sum()) for l in self.logits)

    def forward(self, x):
        if self.identity_mode:
            return F.linear(x, self.weight)
        shp = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        N = x2d.shape[0]
        out = None
        for h in range(self.P):
            cols = [None] * self.k
            for (j, c0, c1), w in zip(self.segs[h], self._segw[h]):
                y = F.linear(x2d[:, c0:c1], w)                      # [N, U]
                cols[j] = y if cols[j] is None else cols[j] + y
            Y = torch.stack([c if c is not None else x2d.new_zeros(N, self.U) for c in cols], -1)  # [N, U, k]
            pt = None if self.pruned_targets is None else self.pruned_targets[h]
            Pm = self._routing_matrix(self.logits[h], pt)            # [ng, G, G]
            Yg = Y[:, self.idx[h]]                                   # [N, ng, G, k]
            o = torch.einsum("ngjr,gkj->ngkr", Yg, Pm).reshape(N, self.U, self.k)[:, self.inv[h]]
            out = o if out is None else out + o
        return out.reshape(*shp, self.out_features)

    @torch.no_grad()
    def extract_candidates(self) -> List[Tuple]:
        edits = []
        for h, l in enumerate(self.logits):
            lc, ic = l.detach().float().cpu(), self.idx[h].cpu()
            am = lc.argmax(dim=-1)
            for g in (am > 0).nonzero().flatten().tolist():
                o = int(am[g])
                u, v = self.swap_pairs[o - 1]
                margin = float(lc[g, o] - lc[g, 0])
                edits.append((margin, self.layer_idx, h, g, u, v,
                              int(ic[g, u]) * self.P + h, int(ic[g, v]) * self.P + h))
        return edits

    @torch.no_grad()
    def apply_pruned_edits(self, kept_edits: List[Tuple]):
        G, dev = self.group_size, self.weight.device
        t = [torch.arange(G, device=dev).unsqueeze(0).expand(self.num_groups, G).clone() for _ in range(self.P)]
        for _, li, h, g, s0, s1, _, _ in kept_edits:
            if li == self.layer_idx:
                t[h][g, s0], t[h][g, s1] = s1, s0
        self.pruned_targets = t

    def all_groups(self):
        return [(self.layer_idx, h, g) for h in range(self.P) for g in range(self.num_groups)]


def literal_page_swap(weight: torch.Tensor, edits: List[Tuple], layer_idx: int) -> torch.Tensor:
    """Reference: a copy of the weight with the edits' physical pages really swapped in memory."""
    w = weight.detach().clone().reshape(-1, BF16_PER_PAGE)
    for _, li, _h, _g, _u, _v, pa, pb in edits:
        if li == layer_idx:
            w[[pa, pb]] = w[[pb, pa]]
    return w.reshape(weight.shape)


def wrap_periodic(layer_list, layer_indices, **kw) -> Dict[int, PTEGatePeriodic]:
    out = {}
    for i in layer_indices:
        m = PTEGatePeriodic(layer_list[i].mlp.gate_proj, i, **kw)
        layer_list[i].mlp.gate_proj = m
        out[i] = m
    return out

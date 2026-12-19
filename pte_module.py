#!/usr/bin/env python3
"""Core PTE-TUNING differentiable page-remapping / page-swapping module for frozen BF16 gate_proj."""
import hashlib
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAGE_BYTES = 4096
BF16_PER_PAGE = PAGE_BYTES // 2  # 2048
PTE_MAGIC = b"PTEADPT1"
HEADER_FMT = "<8sIIIIIII"  # 36 bytes? Wait: 8 + 7*4 = 36 -> let us make it 32 bytes: <8sIIIIII (8 + 6*4 = 32)
HEADER_FMT = "<8sIIIIII"    # magic(8), version(4), mode(4), page_bytes(4), num_entries(4), hidden_size(4), intermediate_size(4) = 32 bytes
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 32


def tensor_sha256(t: torch.Tensor) -> str:
    """Exact SHA-256 of raw BF16 weight bytes on CPU."""
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def build_group_indices(weight_pages: torch.Tensor, group_size: int, strategy: str = "norm_diverse", seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """Partition N pages into [N // group_size, group_size] disjoint groups.
    Returns (idx [num_groups, group_size], inv_idx [N]).
    """
    n_pages = weight_pages.shape[0]
    assert n_pages % group_size == 0, f"n_pages={n_pages} not divisible by group_size={group_size}"
    num_groups = n_pages // group_size

    if strategy == "contiguous":
        perm = torch.arange(n_pages, dtype=torch.long)
    elif strategy == "norm_diverse":
        # Sort by L2 norm, then transpose-interleave so each group spans the full norm spectrum
        norms = weight_pages.float().norm(dim=-1).cpu()
        order = torch.argsort(norms)
        # order shaped [group_size, num_groups] -> transpose to [num_groups, group_size]
        perm = order.view(group_size, num_groups).t().contiguous().view(-1)
    elif strategy == "random":
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_pages, generator=g)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    idx = perm.view(num_groups, group_size)
    inv_idx = torch.empty(n_pages, dtype=torch.long)
    inv_idx[perm] = torch.arange(n_pages, dtype=torch.long)
    return idx, inv_idx


class PTEGateLinear(nn.Module):
    """Wraps a frozen BF16 gate_proj nn.Linear with differentiable Linux 4-KiB page remapping/swapping.

    Zero weight bytes are ever modified: self.weight is frozen (requires_grad=False).
    - If in_features == 4096 (Qwen3-8B): each row = 8192 bytes = 2 Linux 4-KiB pages (left half, right half).
      Left pages (even physical indices) remap among left pages; right pages (odd) remap among right pages.
    - If in_features == 1024 (Qwen3-0.6B): each 2 consecutive rows = 4096 bytes = 1 Linux 4-KiB page.
      Pages remap among all 1536 physical pages of gate_proj.
    """

    def __init__(
        self,
        orig_linear: nn.Linear,
        layer_idx: int,
        mode: str = "remap",          # "remap" (dst->src) or "swap" (pairwise a<->b)
        group_size: int = 32,
        strategy: str = "norm_diverse",
        alpha_init: float = 2.0,
        seed: int = 42,
    ):
        super().__init__()
        assert orig_linear.bias is None, "Expected bias=None for Qwen3 gate_proj"
        self.layer_idx = layer_idx
        self.mode = mode
        self.group_size = group_size
        self.out_features, self.in_features = orig_linear.weight.shape
        self.register_buffer("weight", orig_linear.weight.detach())  # strictly frozen!
        self.weight.requires_grad_(False)

        row_bytes = self.in_features * 2  # BF16 = 2 bytes
        if row_bytes == 2 * PAGE_BYTES:
            # Qwen3-8B: 2 pages per row (left 0..2047, right 2048..4095)
            self.layout = "two_pages_per_row"
            self.pages_per_layer = self.out_features * 2
            w_l = self.weight[:, :BF16_PER_PAGE]
            w_r = self.weight[:, BF16_PER_PAGE:]
            idx_l, inv_l = build_group_indices(w_l, group_size, strategy, seed + layer_idx * 2)
            idx_r, inv_r = build_group_indices(w_r, group_size, strategy, seed + layer_idx * 2 + 1)
            self.register_buffer("idx_l", idx_l.to(self.weight.device))
            self.register_buffer("inv_l", inv_l.to(self.weight.device))
            self.register_buffer("idx_r", idx_r.to(self.weight.device))
            self.register_buffer("inv_r", inv_r.to(self.weight.device))
            self.num_groups_per_half = self.out_features // group_size
            self._init_logits(self.num_groups_per_half, num_halves=2, alpha_init=alpha_init)
        elif PAGE_BYTES % row_bytes == 0:
            # Qwen3-0.6B: 2 rows per 4-KiB page
            self.layout = "multi_rows_per_page"
            self.rows_per_page = PAGE_BYTES // row_bytes
            self.pages_per_layer = self.out_features // self.rows_per_page
            w_pages = self.weight.view(self.pages_per_layer, BF16_PER_PAGE)
            idx_p, inv_p = build_group_indices(w_pages, group_size, strategy, seed + layer_idx)
            self.register_buffer("idx_p", idx_p.to(self.weight.device))
            self.register_buffer("inv_p", inv_p.to(self.weight.device))
            self.num_groups = self.pages_per_layer // group_size
            self._init_logits(self.num_groups, num_halves=1, alpha_init=alpha_init)
        else:
            raise ValueError(f"Unsupported row_bytes={row_bytes} for 4096-byte page alignment")

        self.tau = 1.0
        self.gumbel_scale = 0.0
        self.hard_eval = False
        self.identity_mode = False
        # Optional pruned hard override: [num_halves, num_groups, G] int64 target slot within group
        self.pruned_targets: Optional[List[torch.Tensor]] = None

    def _init_logits(self, num_groups: int, num_halves: int, alpha_init: float):
        G = self.group_size
        dev = self.weight.device
        if self.mode == "remap":
            eye = torch.eye(G, device=dev, dtype=torch.float32) * alpha_init
            base = eye.unsqueeze(0).expand(num_groups, G, G).clone()
            if num_halves == 2:
                self.logits_l = nn.Parameter(base.clone())
                self.logits_r = nn.Parameter(base.clone())
            else:
                self.logits_p = nn.Parameter(base.clone())
        elif self.mode == "swap":
            # 1 identity + C(G, 2) pairwise swaps per group
            pairs = [(u, v) for u in range(G) for v in range(u + 1, G)]
            self.num_opts = 1 + len(pairs)
            # Build basis permutation matrices [num_opts, G, G]
            basis = torch.zeros(self.num_opts, G, G, device=dev, dtype=torch.float32)
            basis[0] = torch.eye(G, device=dev)
            for k, (u, v) in enumerate(pairs, start=1):
                basis[k] = torch.eye(G, device=dev)
                basis[k, u, u] = 0.0
                basis[k, v, v] = 0.0
                basis[k, u, v] = 1.0
                basis[k, v, u] = 1.0
            self.register_buffer("swap_basis", basis)
            self.swap_pairs = pairs
            init_vec = torch.zeros(num_groups, self.num_opts, device=dev, dtype=torch.float32)
            init_vec[:, 0] = alpha_init
            if num_halves == 2:
                self.logits_l = nn.Parameter(init_vec.clone())
                self.logits_r = nn.Parameter(init_vec.clone())
            else:
                self.logits_p = nn.Parameter(init_vec.clone())
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _routing_matrix(self, logits: torch.Tensor, pruned_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Returns routing matrix P of shape [num_groups, G, G] (in BF16 for fast matmul)."""
        G = self.group_size
        if pruned_idx is not None:
            # pruned_idx: [num_groups, G] -> one-hot [num_groups, G, G]
            return F.one_hot(pruned_idx, num_classes=G).to(dtype=self.weight.dtype)

        if self.mode == "remap":
            if self.hard_eval or not self.training:
                hard_idx = logits.argmax(dim=-1)
                return F.one_hot(hard_idx, num_classes=G).to(dtype=self.weight.dtype)
            noisy = logits
            if self.gumbel_scale > 0.0:
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                noisy = logits + self.gumbel_scale * gumbel
            p_soft = F.softmax(noisy / self.tau, dim=-1)
            hard_idx = noisy.argmax(dim=-1)
            p_hard = F.one_hot(hard_idx, num_classes=G).to(dtype=p_soft.dtype)
            p_ste = p_hard - p_soft.detach() + p_soft
            return p_ste.to(dtype=self.weight.dtype)
        else:
            # mode == "swap": logits [num_groups, num_opts]
            if self.hard_eval or not self.training:
                opt = logits.argmax(dim=-1)
                return self.swap_basis[opt].to(dtype=self.weight.dtype)
            noisy = logits
            if self.gumbel_scale > 0.0:
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                noisy = logits + self.gumbel_scale * gumbel
            probs = F.softmax(noisy / self.tau, dim=-1)
            opt = noisy.argmax(dim=-1)
            probs_hard = F.one_hot(opt, num_classes=self.num_opts).to(dtype=probs.dtype)
            probs_ste = probs_hard - probs.detach() + probs
            # P = einsum("go,oij->gij", probs_ste, swap_basis)
            P = torch.einsum("go,oij->gij", probs_ste, self.swap_basis)
            return P.to(dtype=self.weight.dtype)

    def expected_active_edits(self) -> torch.Tensor:
        """Differentiable expected number of non-identity page remaps (or swaps)."""
        def _count(logits):
            if self.mode == "remap":
                p = F.softmax(logits / self.tau, dim=-1)
                diag = torch.diagonal(p, dim1=-2, dim2=-1)
                return (1.0 - diag).sum()
            else:
                p = F.softmax(logits / self.tau, dim=-1)
                return (1.0 - p[:, 0]).sum()

        if self.layout == "two_pages_per_row":
            return _count(self.logits_l) + _count(self.logits_r)
        return _count(self.logits_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.identity_mode:
            return F.linear(x, self.weight)
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        N = x2d.shape[0]

        if self.layout == "two_pages_per_row":
            x_l = x2d[:, :BF16_PER_PAGE]
            x_r = x2d[:, BF16_PER_PAGE:]
            w_l = self.weight[:, :BF16_PER_PAGE]
            w_r = self.weight[:, BF16_PER_PAGE:]
            h_l = F.linear(x_l, w_l)  # [N, R]
            h_r = F.linear(x_r, w_r)  # [N, R]

            pl = self._routing_matrix(self.logits_l, None if self.pruned_targets is None else self.pruned_targets[0])
            pr = self._routing_matrix(self.logits_r, None if self.pruned_targets is None else self.pruned_targets[1])

            hl_g = h_l[:, self.idx_l]  # [N, num_groups, G]
            hr_g = h_r[:, self.idx_r]
            hl_out = torch.einsum("ngj,gkj->ngk", hl_g, pl).reshape(N, self.out_features)[:, self.inv_l]
            hr_out = torch.einsum("ngj,gkj->ngk", hr_g, pr).reshape(N, self.out_features)[:, self.inv_r]
            out = hl_out + hr_out
            return out.reshape(*orig_shape, self.out_features)
        else:
            h = F.linear(x2d, self.weight)  # [N, out_features]
            h_pages = h.view(N, self.pages_per_layer, self.rows_per_page)
            pp = self._routing_matrix(self.logits_p, None if self.pruned_targets is None else self.pruned_targets[0])
            hg = h_pages[:, self.idx_p, :]  # [N, num_groups, G, rows_per_page]
            h_out = torch.einsum("ngjr,gkj->ngkr", hg, pp).reshape(N, self.pages_per_layer, self.rows_per_page)
            h_out = h_out[:, self.inv_p, :].reshape(N, self.out_features)
            return h_out.reshape(*orig_shape, self.out_features)

    @torch.no_grad()
    def count_hard_edits(self) -> int:
        """Fast GPU-only count of active non-identity hard edits (zero CPU loops)."""
        G = self.group_size
        def _cnt(logits: torch.Tensor) -> int:
            if self.mode == "remap":
                am = logits.argmax(dim=-1)
                ref = torch.arange(G, device=logits.device).unsqueeze(0)
                return int((am != ref).sum().item())
            return int((logits.argmax(dim=-1) > 0).sum().item())
        if self.layout == "two_pages_per_row":
            return _cnt(self.logits_l) + _cnt(self.logits_r)
        return _cnt(self.logits_p)

    @torch.no_grad()
    def extract_candidates(self) -> List[Tuple]:
        """Vectorized extraction of all active non-identity edits (single GPU->CPU copy)."""
        edits = []
        G = self.group_size

        def _scan(logits: torch.Tensor, idx: torch.Tensor, half_id: int, page_stride: int, page_offset: int):
            l_cpu = logits.detach().float().cpu()
            idx_cpu = idx.detach().cpu()
            if self.mode == "remap":
                am = l_cpu.argmax(dim=-1)  # [num_groups, G]
                ref = torch.arange(G).unsqueeze(0)
                nz = (am != ref).nonzero(as_tuple=False)
                for row in nz.tolist():
                    g, dst_s = row[0], row[1]
                    src_s = int(am[g, dst_s].item())
                    margin = float((l_cpu[g, dst_s, src_s] - l_cpu[g, dst_s, dst_s]).item())
                    dst_page = int(idx_cpu[g, dst_s].item()) * page_stride + page_offset
                    src_page = int(idx_cpu[g, src_s].item()) * page_stride + page_offset
                    edits.append((margin, self.layer_idx, half_id, g, dst_s, src_s, dst_page, src_page))
            else:
                am = l_cpu.argmax(dim=-1)
                nz = (am > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
                if isinstance(nz, int):
                    nz = [nz]
                for g in nz:
                    opt = int(am[g].item())
                    u, v = self.swap_pairs[opt - 1]
                    margin = float((l_cpu[g, opt] - l_cpu[g, 0]).item())
                    page_a = int(idx_cpu[g, u].item()) * page_stride + page_offset
                    page_b = int(idx_cpu[g, v].item()) * page_stride + page_offset
                    edits.append((margin, self.layer_idx, half_id, g, u, v, page_a, page_b))

        if self.layout == "two_pages_per_row":
            _scan(self.logits_l, self.idx_l, 0, 2, 0)
            _scan(self.logits_r, self.idx_r, 1, 2, 1)
        else:
            _scan(self.logits_p, self.idx_p, 0, 1, 0)
        return edits

    @torch.no_grad()
    def apply_pruned_edits(self, kept_edits: List[Tuple]):
        """Lock exact hard routing targets from a pruned list of edits for this layer."""
        G = self.group_size
        dev = self.weight.device
        if self.layout == "two_pages_per_row":
            ng = self.num_groups_per_half
            t_l = torch.arange(G, device=dev).unsqueeze(0).expand(ng, G).clone()
            t_r = torch.arange(G, device=dev).unsqueeze(0).expand(ng, G).clone()
            for e in kept_edits:
                _, layer_idx, half_id, g, s0, s1, _, _ = e
                if layer_idx != self.layer_idx:
                    continue
                tgt = t_l if half_id == 0 else t_r
                if self.mode == "remap":
                    tgt[g, s0] = s1
                else:
                    tgt[g, s0] = s1
                    tgt[g, s1] = s0
            self.pruned_targets = [t_l, t_r]
        else:
            ng = self.num_groups
            t_p = torch.arange(G, device=dev).unsqueeze(0).expand(ng, G).clone()
            for e in kept_edits:
                _, layer_idx, half_id, g, s0, s1, _, _ = e
                if layer_idx != self.layer_idx:
                    continue
                if self.mode == "remap":
                    t_p[g, s0] = s1
                else:
                    t_p[g, s0] = s1
                    t_p[g, s1] = s0
            self.pruned_targets = [t_p]

    @torch.no_grad()
    def clear_pruned(self):
        self.pruned_targets = None


def wrap_model_pte(
    model,
    layer_indices: List[int],
    mode: str = "remap",
    group_size: int = 32,
    strategy: str = "norm_diverse",
    alpha_init: float = 2.0,
    seed: int = 42,
) -> Dict[int, PTEGateLinear]:
    """Freeze entire model and replace selected layers' mlp.gate_proj with PTEGateLinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = {}
    for idx in layer_indices:
        orig = model.model.layers[idx].mlp.gate_proj
        pte = PTEGateLinear(orig, idx, mode=mode, group_size=group_size, strategy=strategy, alpha_init=alpha_init, seed=seed)
        model.model.layers[idx].mlp.gate_proj = pte
        wrapped[idx] = pte
    return wrapped


def prune_to_budget(wrapped: Dict[int, PTEGateLinear], max_entries: int) -> List[Tuple]:
    """Prune active discrete page edits across all wrapped layers to <= max_entries by confidence margin."""
    all_edits = []
    for pte in wrapped.values():
        all_edits.extend(pte.extract_candidates())
    all_edits.sort(key=lambda x: x[0], reverse=True)
    kept = all_edits[:max_entries]
    for pte in wrapped.values():
        pte.apply_pruned_edits(kept)
    return kept


def export_pte_file(
    path: Path,
    wrapped: Dict[int, PTEGateLinear],
    kept_edits: List[Tuple],
    layer_indices: List[int],
    hidden_size: int,
    intermediate_size: int,
) -> Dict:
    """Export binary .pte adapter file (32-byte header + 8 bytes per entry: uint32 global_dst, uint32 global_src).
    global_page = local_layer_slot * pages_per_layer + local_page_idx.
    """
    layer_to_slot = {l: i for i, l in enumerate(layer_indices)}
    first_pte = next(iter(wrapped.values()))
    pages_per_layer = first_pte.pages_per_layer
    mode_int = 0 if first_pte.mode == "remap" else 1

    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        HEADER_FMT,
        PTE_MAGIC,
        1,
        mode_int,
        PAGE_BYTES,
        len(kept_edits),
        hidden_size,
        intermediate_size,
    )
    payload = bytearray()
    for e in kept_edits:
        _, layer_idx, _, _, _, _, local_dst, local_src = e
        slot = layer_to_slot[layer_idx]
        g_dst = slot * pages_per_layer + local_dst
        g_src = slot * pages_per_layer + local_src
        payload.extend(struct.pack("<II", g_dst, g_src))

    path.write_bytes(header + bytes(payload))
    meta = {
        "file": str(path),
        "bytes": len(header) + len(payload),
        "kib": round((len(header) + len(payload)) / 1024.0, 3),
        "mode": first_pte.mode,
        "num_entries": len(kept_edits),
        "layer_indices": layer_indices,
        "pages_per_layer": pages_per_layer,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
    }
    meta_path = path.with_suffix(".pte.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


import json

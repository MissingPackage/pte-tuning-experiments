"""Checks PTEGatePeriodic: (1) equals the repo's PTEGateLinear on 4096 and 1024 widths, soft and hard;
(2) hard pruned edits equal a literal swap of physical pages, on 4096, 1024, 5120, 2048 widths;
(3) gradients flow. fp32 on CPU so that differences are exact-ish."""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pte_module import PTEGateLinear  # noqa: E402
from pte_periodic import PTEGatePeriodic, literal_page_swap  # noqa: E402

torch.manual_seed(0)
ok = True


def chk(name, a, b, tol=1e-4):
    global ok
    d = float((a - b).abs().max())
    good = d <= tol * max(1.0, float(b.abs().max()))
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: max|diff|={d:.3e}")


for inf, outf in [(4096, 256), (1024, 512), (5120, 256), (2048, 128)]:
    lin = nn.Linear(inf, outf, bias=False).float()
    x = torch.randn(3, 5, inf)
    per = PTEGatePeriodic(lin, 7, group_size=32, alpha_init=1.5)
    print(f"in={inf} out={outf}: P={per.P} k={per.k} U={per.U} groups={per.num_groups}")
    chk("identity == linear", per(x), lin(x))
    # random hard swaps
    for l in per.logits:
        with torch.no_grad():
            l[:, 1:] = torch.randn_like(l[:, 1:]) * 2
    per.train()
    if inf in (4096, 1024):
        rep = PTEGateLinear(lin, 7, mode="swap", group_size=32, strategy="norm_diverse", alpha_init=1.5)
        rep.train()
        if inf == 4096:
            rep.logits_l.data.copy_(per.logits[0].data)
            rep.logits_r.data.copy_(per.logits[1].data)
            assert torch.equal(rep.idx_l, per.idx[0]) and torch.equal(rep.idx_r, per.idx[1])
        else:
            rep.logits_p.data.copy_(per.logits[0].data)
            assert torch.equal(rep.idx_p, per.idx[0])
        for tau in (1.0, 0.25):
            per.tau = rep.tau = tau
            chk(f"soft STE tau={tau} == repo", per(x), rep(x))
        e1, e2 = per.extract_candidates(), rep.extract_candidates()
        print(f"  candidates equal to repo: {sorted(e1) == sorted(e2)} ({len(e1)})")
        ok &= sorted(e1) == sorted(e2)
    edits = per.extract_candidates()
    kept = sorted(edits, reverse=True)[: max(1, len(edits) // 2)]
    per.apply_pruned_edits(kept)
    per.hard_eval = True
    ref = F.linear(x, literal_page_swap(lin.weight, kept, 7))
    chk(f"pruned {len(kept)} edits == literal page swap", per(x), ref)
    print(f"  base vs swapped max diff {float((ref - lin(x)).abs().max()):.3f} (must be > 0)")
    ok &= float((ref - lin(x)).abs().max()) > 0
    per.pruned_targets = None
    per.hard_eval = False
    per.zero_grad()
    (per(x) ** 2).mean().backward()
    gn = sum(float(l.grad.norm()) for l in per.logits)
    print(f"  grad norm on logits {gn:.3e}")
    ok &= gn > 0
print("ALL PASS" if ok else "SOMETHING FAILED")
sys.exit(0 if ok else 1)

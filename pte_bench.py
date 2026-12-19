#!/usr/bin/env python3
"""Decisive test for PTE-tuning (alesha-pro/weird-silicon/02-pte-tuning) on one model.

Methods (all on a frozen bf16 model):
  base        no adapter
  random_pte  random swaps at the same budget (control, seed 0 only)
  pte         learned 4-KiB page swaps in gate_proj (repo's routing, swap mode, G=32, pte_periodic.py for any
              row width), repo hyper-params; at most budget*8+32 bytes (32,768 at budget 4092)
  pt3         prompt tuning, 3 soft tokens (3*hidden*2 bytes: 30,720 on the 27B)
  lora1_1L    LoRA rank 1 on gate_proj of ONE layer ((hidden+inter)*2 bytes: 45,056 on the 27B) -> near-equal bytes
  lora1_8L    LoRA rank 1 on gate_proj of the 8 PTE layers (8x that)
  lora8_8L    LoRA rank 8 on the same 8 layers                     -> ceiling (repo baseline)
Byte counts are theoretical payloads (adapter_bytes_theory), not file sizes. random_pte uses the full budget,
PTE may keep fewer swaps: it is an equal-cap control, not equal-count.
Tasks: sql_json, style_math (repo's templated tasks, all 64 test items), realsql (sql-create-context,
400 train / 100 dev / 200 test). Phase "sweep": lr grid per method on realsql dev NLL, seed 0.
Phase "main": every task x method x seed with the lr chosen in the sweep.
One JSON line per run in <out>/results.jsonl; runs already there are skipped (resume).
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pte_module import prune_to_budget, tensor_sha256  # noqa: E402
from pte_periodic import PTEGatePeriodic  # noqa: E402
from pte_moe import unwrap_routed, wrap_routed  # noqa: E402

DATA = HERE / "data"
LR_GRID = {
    "pte": [0.04, 0.08, 0.16],
    "pt3": [1e-3, 3e-3, 1e-2, 3e-2],
    "lora1_1L": [1e-3, 3e-3, 1e-2],
    "lora1_8L": [3e-4, 1e-3, 3e-3],
    "lora8_8L": [3e-4, 1e-3, 3e-3],
}
TRAINED = list(LR_GRID)


# ----------------------------------------------------------------------------- data
def load_task(task):
    j = lambda n: json.loads((DATA / n).read_text())
    if task == "sql_json":
        return j("sql_train.json"), None, j("sql_test.json")
    if task == "style_math":
        return j("math_train.json"), None, j("math_test.json")
    if task == "realsql":
        return j("realsql_train.json"), j("realsql_dev.json"), j("realsql_test.json")
    raise ValueError(task)


def load_task_dedup(task):
    """Drops test/dev items whose prompt is also in train (Dennis: 2 such items in style_math)."""
    tr, dv, te = load_task(task)
    seen = {it["prompt"] for it in tr}
    return tr, (None if dv is None else [it for it in dv if it["prompt"] not in seen]), \
        [it for it in te if it["prompt"] not in seen]


def find_layers(model):
    """The decoder layer list (model.model.layers, or model.model.language_model.layers in VL wrappers)."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) and hasattr(mod[0], "mlp") \
                and (isinstance(getattr(mod[0].mlp, "gate_proj", None), nn.Linear)
                     or isinstance(getattr(getattr(mod[0].mlp, "shared_expert", None), "gate_proj", None), nn.Linear)):
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    return best


def gate_of(layer, target):
    """The dense gate_proj ("gate") or the MoE shared expert's gate_proj ("shared")."""
    return layer.mlp.shared_expert.gate_proj if target == "shared" else layer.mlp.gate_proj


def set_gate(layer, target, m):
    if target == "shared":
        layer.mlp.shared_expert.gate_proj = m
    else:
        layer.mlp.gate_proj = m


def encode_pair(tok, item):
    p = tok.encode(item["prompt"], add_special_tokens=False)
    t = tok.encode(item["target"], add_special_tokens=False) + [tok.eos_token_id]
    return p + t, [-100] * len(p) + t


# ----------------------------------------------------------------------------- adapters
class LoRAGateLinear(nn.Module):
    """Same as the repo's baseline: frozen base + fp32 rank-r delta, alpha = 2r."""

    def __init__(self, orig, rank):
        super().__init__()
        self.out_features, self.in_features = orig.weight.shape
        self.register_buffer("weight", orig.weight.detach())
        self.scale = 2.0
        dev = self.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base = F.linear(x, self.weight)
        return base + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(base.dtype)

    def nbytes_bf16(self):
        return (self.lora_A.numel() + self.lora_B.numel()) * 2


class Ctx:
    """Holds model, tokenizer and the active adapter state."""

    def __init__(self, model, tok, layers, lora1_layer, pte_target="gate", lora_target="gate"):
        self.model, self.tok = model, tok
        assert pte_target in (lora_target, "routed"), "dense PTE and LoRA must target the same gate"
        self.pte_target, self.gt = pte_target, lora_target
        self.dev = next(model.parameters()).device
        self.layers, self.lora1_layer = layers, lora1_layer
        self.L_name, self.L = find_layers(model)
        self.orig = {i: gate_of(self.L[i], self.gt) for i in set(layers) | {lora1_layer}}
        self.soft = None
        self.soft_ids = None  # token ids the soft prompt was initialised from (its stand-in ids for PLE)
        self.pte = None
        # Qwen4 per-layer n-gram embeddings (PLE) need token ids. With inputs_embeds only, transformers
        # rebuilds them by matching every embedding against the vocabulary: ~1 TB temporary, and it cannot
        # match a trained soft prompt (Dennis's review, 12-19). We hand it the true ids, aligned with the
        # embeddings we built: soft positions -> soft_ids, padding -> pad (masked to eos by the model).
        self.ple_ids = None
        self.ple = False
        for mod in model.modules():
            if hasattr(mod, "reverse_embedding"):
                mod.reverse_embedding = self._reverse_embedding
                self.ple = True
        self.E = model.get_input_embeddings()
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def restore(self):
        for i, m in self.orig.items():
            set_gate(self.L[i], self.gt, m)
        unwrap_routed(self.L)
        self.soft, self.soft_ids, self.pte = None, None, None
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _reverse_embedding(self, inputs_embeds):
        ids = self.ple_ids
        assert ids is not None and tuple(ids.shape) == tuple(inputs_embeds.shape[:2]), \
            f"PLE ids {None if ids is None else tuple(ids.shape)} vs embeds {tuple(inputs_embeds.shape)}"
        return ids

    # build embeddings (with optional soft prompt) for a list of id lists
    def embed(self, seqs, labels=None, left_pad=False):
        n_soft = 0 if self.soft is None else self.soft.shape[0]
        T = max(len(s) for s in seqs) + n_soft
        B, H = len(seqs), self.E.weight.shape[1]
        emb = torch.zeros(B, T, H, device=self.dev, dtype=self.E.weight.dtype)
        att = torch.zeros(B, T, device=self.dev, dtype=torch.long)
        lab = torch.full((B, T), -100, device=self.dev, dtype=torch.long)
        ids = torch.full((B, T), self.pad, device=self.dev, dtype=torch.long)
        rows = []
        for b, s in enumerate(seqs):
            e = self.E(torch.tensor(s, device=self.dev))
            if n_soft:
                e = torch.cat([self.soft.to(e.dtype), e], 0)
            L = e.shape[0]
            off = T - L if left_pad else 0
            rows.append((b, off, L, e))
            att[b, off:off + L] = 1
            ids[b, off:off + L] = torch.tensor((list(self.soft_ids) if n_soft else []) + list(s), device=self.dev)
            if labels is not None:
                lab[b, off + n_soft:off + L] = torch.tensor(labels[b], device=self.dev)
        if any(r[3].requires_grad for r in rows):  # differentiable path (prompt tuning)
            parts = []
            for b, off, L, e in rows:
                z1 = emb[b, :off]
                z2 = emb[b, off + L:]
                parts.append(torch.cat([z1, e, z2], 0))
            emb = torch.stack(parts, 0)
        else:
            for b, off, L, e in rows:
                emb[b, off:off + L] = e
        self.ple_ids = ids
        return emb, att, lab

    def token_nll(self, seqs, labels):
        """Returns (sum of NLL, n tokens) with gradients."""
        emb, att, lab = self.embed(seqs, labels)
        logits = self.model(inputs_embeds=emb, attention_mask=att, use_cache=False).logits[:, :-1].float()
        tgt = lab[:, 1:]
        m = tgt != -100
        return F.cross_entropy(logits[m], tgt[m], reduction="sum"), int(m.sum())


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def eval_nll(ctx, items, bs=16):
    ctx.model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(items), bs):
        enc = [encode_pair(ctx.tok, it) for it in items[i:i + bs]]
        s, k = ctx.token_nll([e[0] for e in enc], [e[1] for e in enc])
        tot += float(s)
        n += k
    return tot / max(1, n)


@torch.no_grad()
def eval_ppl_texts(ctx, chunks, bs=8):
    ctx.model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(chunks), bs):
        seqs = chunks[i:i + bs]
        labs = [[-100] + list(s[1:]) for s in seqs]  # every text token but the first (same with a soft prompt)
        s, k = ctx.token_nll(seqs, labs)
        tot += float(s)
        n += k
    return math.exp(tot / max(1, n))


def norm_sql(s):
    """Lower-case and collapse spaces OUTSIDE quoted literals only (Dennis: 'Alice' != 'alice')."""
    s = s.strip().rstrip(";").strip()
    parts = re.split(r"('(?:[^']|'')*'|\"[^\"]*\")", s)
    return "".join(p if i % 2 else re.sub(r"\s+", " ", p).lower() for i, p in enumerate(parts)).strip()


def score(task, pred, gt):
    """Returns (format_ok, exact)."""
    if task == "sql_json":
        first = pred.splitlines()[0].strip() if pred else ""
        try:
            obj = json.loads(first)
            return isinstance(obj, dict), obj == json.loads(gt)
        except Exception:
            return False, False
    if task == "style_math":
        tags = all(t in pred for t in ("[STEP 1]", "[STEP 2]", "[CHECK]", "[RESULT]"))
        mp = re.search(r"\[RESULT\]\s*([^\n]+)", pred)
        mg = re.search(r"\[RESULT\]\s*([^\n]+)", gt)
        return tags, bool(tags and mp and mg and mp.group(1).strip() == mg.group(1).strip())
    first = pred.splitlines()[0] if pred.strip() else ""
    return first.strip().upper().startswith("SELECT"), norm_sql(first) == norm_sql(gt.splitlines()[0])


@torch.no_grad()
def eval_gen(ctx, task, items, max_new=96, bs=64):
    ctx.model.eval()
    fmt = ex = 0
    samples = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        seqs = [ctx.tok.encode(it["prompt"], add_special_tokens=False) for it in chunk]
        emb, att, _ = ctx.embed(seqs, left_pad=True)
        out = ctx.model.generate(inputs_embeds=emb, attention_mask=att, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=ctx.pad, eos_token_id=ctx.tok.eos_token_id, use_cache=True)
        for it, o in zip(chunk, out):  # with inputs_embeds only, generate returns only the new tokens
            pred = ctx.tok.decode(o, skip_special_tokens=True).strip()
            gt = it["target"].strip()
            f, e = score(task, pred, gt)
            fmt += f
            ex += e
            if len(samples) < 3:
                samples.append({"target": gt, "pred": pred[:300]})
    return {"n": len(items), "format_rate": fmt / len(items), "exact": ex, "exact_rate": ex / len(items),
            "samples": samples}


# ----------------------------------------------------------------------------- train
def set_pte(ctx, **kw):
    for m in ctx.pte.values():
        for k, v in kw.items():
            setattr(m, k, v)


def install(ctx, method, seed):
    """Installs the adapter for `method`; returns trainable params."""
    torch.manual_seed(seed)
    m = ctx.model
    if method in ("pte", "random_pte"):
        kw = dict(mode="swap", group_size=32, strategy="norm_diverse", alpha_init=1.5, seed=42)
        if ctx.pte_target == "routed":
            ctx.pte = wrap_routed(ctx.L, ctx.layers, **kw)
        else:
            ctx.pte = {}
            for i in ctx.layers:
                ctx.pte[i] = PTEGatePeriodic(ctx.orig[i], i, **kw)
                set_gate(ctx.L[i], ctx.gt, ctx.pte[i])
        return [p for w in ctx.pte.values() for p in w.parameters() if p.requires_grad]
    if method == "pt3":
        ids = ctx.tok.encode("Output format:", add_special_tokens=False)
        ids = (ids * 3)[:3]
        ctx.soft = nn.Parameter(ctx.E.weight[ids].detach().float().clone())
        ctx.soft_ids = ids
        return [ctx.soft]
    if method.startswith("lora"):
        rank = 1 if method.startswith("lora1") else 8
        layers = [ctx.lora1_layer] if method.endswith("_1L") else ctx.layers
        params = []
        for i in layers:
            lm = LoRAGateLinear(ctx.orig[i], rank)
            set_gate(ctx.L[i], ctx.gt, lm)
            params += [lm.lora_A, lm.lora_B]
        return params
    if method == "base":
        return []
    raise ValueError(method)


def adapter_bytes(ctx, method, kept=None):
    if method in ("pte", "random_pte"):
        return 32 + 8 * len(kept)
    if method == "pt3":
        return ctx.soft.numel() * 2
    if method.startswith("lora"):
        return sum(mm.nbytes_bf16() for mm in (gate_of(ctx.L[i], ctx.gt) for i in ctx.orig)
                   if isinstance(mm, LoRAGateLinear))
    return 0


def train(ctx, method, params, train_items, calib, lr, steps, seed, bs, budget, log):
    model = ctx.model
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = random.Random(seed)            # minibatches: same stream for every method
    rng_kl = random.Random(seed + 10_000)  # PTE's KL calibration texts: separate stream (Dennis)
    enc = [encode_pair(ctx.tok, it) for it in train_items]
    is_pte = method == "pte"
    clip = 2.0 if is_pte else 1.0
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        if is_pte:  # repo schedule: tau 1.0 -> 0.25 geometric, gumbel 0.15 -> 0
            frac = (step - 1) / max(1, steps - 1)
            set_pte(ctx, tau=1.0 * (0.25 ** frac), gumbel_scale=0.15 * max(0.0, 1.0 - frac * 1.25))
        opt.zero_grad(set_to_none=True)
        batch = [rng.choice(enc) for _ in range(bs)]
        s, k = ctx.token_nll([b[0] for b in batch], [b[1] for b in batch])
        loss = s / k
        loss.backward()
        kl_val = 0.0
        if is_pte and step % 2 == 0:  # repo: lambda_kl 0.15 every 2 steps on general calib text
            c = rng_kl.choice(calib)
            inp = torch.tensor([c], device=ctx.dev)
            set_pte(ctx, identity_mode=True)
            with torch.no_grad():
                bp = F.softmax(model(input_ids=inp, use_cache=False).logits.float(), -1)
            set_pte(ctx, identity_mode=False)
            al = model(input_ids=inp, use_cache=False).logits.float()
            kl = F.kl_div(F.log_softmax(al.reshape(-1, al.size(-1)), -1), bp.reshape(-1, bp.size(-1)),
                          reduction="batchmean")
            (0.15 * kl).backward()
            kl_val = float(kl)
        if is_pte:  # repo budget penalty, mu 0.05
            ee = sum(w.expected_active_edits() for w in ctx.pte.values())
            (0.05 * (F.relu(ee - budget) / budget + 0.05 * ee / budget)).backward()
        if step == 1:
            assert sum(float(p.grad.norm()) for p in params if p.grad is not None) > 0, "zero grad at step 1"
        torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        sched.step()
        if step == 1 or step % 50 == 0 or step == steps:
            extra = ""
            if is_pte:
                extra = f" kl={kl_val:.4f} hard={sum(w.count_hard_edits() for w in ctx.pte.values())}"
            log(f"  step {step}/{steps} loss={float(loss):.4f}{extra}")
    if ctx.dev.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="12,15,18,21,24,27,30,33")
    ap.add_argument("--lora1_layer", type=int, default=21)
    ap.add_argument("--phases", default="sweep,main")
    ap.add_argument("--tasks", default="realsql,sql_json,style_math")
    ap.add_argument("--methods", default="base,random_pte,pte,pt3,lora1_1L,lora1_8L,lora8_8L")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--aux_seeds", default="", help="seeds for the tasks other than realsql (default: --seeds)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--budget", type=int, default=4092)
    ap.add_argument("--max_eval", type=int, default=0, help="cap on test/dev items (dry runs)")
    ap.add_argument("--max_new", type=int, default=96)
    ap.add_argument("--wt_chunks", type=int, default=32)
    ap.add_argument("--wt_len", type=int, default=256)
    ap.add_argument("--lr_override", default="", help="method=lr,... skips the sweep choice")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--pte_target", default="gate", choices=["gate", "shared", "routed"],
                    help="gate: dense mlp.gate_proj; shared: MoE shared_expert.gate_proj; routed: each expert's gate half")
    ap.add_argument("--lora_target", default="gate", choices=["gate", "shared"])
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    logf = open(out / "log.txt", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    done = {}
    if res_path.exists():
        for ln in res_path.read_text().splitlines():
            r = json.loads(ln)
            done[r["key"]] = r

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    t0 = time.time()
    # Qwen4 ships a tiktoken tokenizer (Qwen4Tokenizer, custom code); its HF-format twin is in tokenizer-compat/ (run #11)
    import os
    tdir = os.path.join(a.model, "tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(tdir if os.path.isdir(tdir) else a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map=str(dev))  # 114 GB MoE: straight to GPU
    model.config.use_cache = False
    for k in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, k):
            setattr(model.generation_config, k, None)
    for p in model.parameters():
        p.requires_grad_(False)
    layers = [int(x) for x in a.layers.split(",")]
    ctx = Ctx(model, tok, layers, a.lora1_layer, a.pte_target, a.lora_target)
    log(f"loaded {type(model).__name__} {a.model} on {dev} in {time.time() - t0:.1f}s layers={layers} "
        f"lora1={a.lora1_layer} layer_list={ctx.L_name} n={len(ctx.L)} gate_proj={tuple(ctx.orig[layers[0]].weight.shape)}")
    def base_sha():
        d = {i: tensor_sha256(m.weight) for i, m in ctx.orig.items()}
        if a.pte_target == "routed":
            d.update({f"experts{i}": tensor_sha256(ctx.L[i].mlp.experts.gate_up_proj) for i in layers})
        return d
    sha0 = base_sha()

    calib = [tok.encode(t, add_special_tokens=False)[:128] for t in json.loads((DATA / "general_calib.json").read_text())]
    gen_eval = [tok.encode(t, add_special_tokens=False)[:192] for t in json.loads((DATA / "general_eval.json").read_text())]
    gen_eval = [g for g in gen_eval if len(g) >= 8]
    if a.max_eval:
        gen_eval = gen_eval[:2]
    wt = tok.encode((DATA / "wikitext2_test.txt").read_text(), add_special_tokens=False)
    wt_chunks = [wt[i * a.wt_len:(i + 1) * a.wt_len] for i in range(a.wt_chunks)]

    cfg = (f"{Path(a.model).name}|steps{a.steps}|bs{a.bs}|budget{a.budget}|L{a.layers}|l1{a.lora1_layer}"
           f"|me{a.max_eval}|mn{a.max_new}|wt{a.wt_chunks}x{a.wt_len}"
           + (f"|pt{a.pte_target}|lt{a.lora_target}" if (a.pte_target, a.lora_target) != ("gate", "gate") else ""))

    def run(phase, task, method, seed, lr):
        key = f"{cfg}|{phase}|{task}|{method}|{seed}|{lr}"  # config in the key: no resume across configs
        if key in done:
            return done[key]
        tr, dv, te = load_task_dedup(task)
        if a.max_eval:
            te = te[:a.max_eval]
            dv = dv[:a.max_eval] if dv else dv
        log(f"RUN {key}")
        r = {"key": key, "phase": phase, "task": task, "method": method, "seed": seed, "lr": lr}
        params = install(ctx, method, seed)
        kept = None
        if method == "pte":  # bf16 split-matmul check: PTE with identity routing vs the plain layer
            ctx.model.eval()
            probe = (dv or te)[:32]
            r["probe_nll_pte_identity"] = round(eval_nll(ctx, probe), 6)
            set_pte(ctx, identity_mode=True)
            r["probe_nll_base"] = round(eval_nll(ctx, probe), 6)
            set_pte(ctx, identity_mode=False)
            log(f"  identity check: base {r['probe_nll_base']} pte-identity {r['probe_nll_pte_identity']}")
            d = abs(r["probe_nll_pte_identity"] - r["probe_nll_base"])
            if not (math.isfinite(r["probe_nll_base"]) and math.isfinite(r["probe_nll_pte_identity"])) \
                    or d > 0.01 * max(1.0, r["probe_nll_base"]):
                raise SystemExit(f"identity check failed: |delta NLL|={d} (limit 1%): stopping before training")
        try:
            if method in TRAINED:
                r["train_seconds"] = round(train(ctx, method, params, tr, calib, lr, a.steps, seed, a.bs,
                                                 a.budget, log), 1)
            if method == "pte":
                r["raw_active_edits"] = sum(len(w.extract_candidates()) for w in ctx.pte.values())
                kept = prune_to_budget(ctx.pte, a.budget)
                set_pte(ctx, hard_eval=True)
                torch.save({"kept": kept, "layers": layers}, out / f"adapter_{task}_{method}_s{seed}_{phase}.pt")
            if method == "random_pte":
                rng = random.Random(seed + 777)
                groups = [grp for w in ctx.pte.values() for grp in w.all_groups()]
                kept = [(1.0, li, h, g, *rng.sample(range(32), 2), 0, 0)
                        for li, h, g in rng.sample(groups, min(a.budget, len(groups)))]
                for w in ctx.pte.values():
                    w.apply_pruned_edits(kept)
                set_pte(ctx, hard_eval=True)
            if method == "pt3":
                torch.save(ctx.soft.detach().cpu(), out / f"adapter_{task}_{method}_s{seed}_{phase}.pt")
            r["adapter_bytes_theory"] = adapter_bytes(ctx, method, kept)  # theoretical payload, not file size
            if kept is not None:
                r["entries"] = len(kept)
            ctx.model.eval()
            t1 = time.time()
            if phase == "sweep":
                r["dev_nll"] = round(eval_nll(ctx, dv), 5)
            else:
                r["test_nll"] = round(eval_nll(ctx, te), 5)
                r["wikitext_ppl"] = round(eval_ppl_texts(ctx, wt_chunks), 4)
                r["general_ppl"] = round(eval_ppl_texts(ctx, gen_eval), 4)
                g = eval_gen(ctx, task, te, max_new=a.max_new)
                r.update({"exact": g["exact"], "n_test": g["n"], "exact_rate": round(g["exact_rate"], 4),
                          "format_rate": round(g["format_rate"], 4), "samples": g["samples"]})
            r["eval_seconds"] = round(time.time() - t1, 1)
        finally:
            ctx.restore()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        msg = {k: v for k, v in r.items() if k not in ("samples", "key")}
        log(f"DONE {key} {json.dumps(msg)}")
        with open(res_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        done[key] = r
        return r

    methods = a.methods.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    best_lr = {}
    if "sweep" in a.phases:
        for m in methods:
            if m in LR_GRID:
                rs = [run("sweep", "realsql", m, 0, lr) for lr in LR_GRID[m]]
                best_lr[m] = min(rs, key=lambda x: x["dev_nll"])["lr"]
        log(f"best lr from sweep: {best_lr}")
    for kv in filter(None, a.lr_override.split(",")):
        k, v = kv.split("=")
        best_lr[k] = float(v)
    if "main" in a.phases:
        for task in a.tasks.split(","):
            for m in methods:
                if m in ("base",):
                    run("main", task, m, 0, 0.0)
                elif m == "random_pte":
                    run("main", task, m, 0, 0.0)
                else:
                    for s in (seeds if task == "realsql" or not a.aux_seeds else [int(x) for x in a.aux_seeds.split(",")]):
                        run("main", task, m, s, best_lr.get(m, LR_GRID[m][len(LR_GRID[m]) // 2]))
    ctx.restore()
    sha1 = base_sha()
    assert sha0 == sha1, "base weights changed!"
    log(f"ALL DONE in {time.time() - t0:.0f}s; base gate_proj sha256 unchanged")


if __name__ == "__main__":
    main()

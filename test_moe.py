"""Routed-expert PTE on a tiny random Qwen4-MoE: identity exact, grads flow, hard edits == literal page swaps, base unchanged.
Usage: python test_moe.py <config.json of Qwen4-35B-A3B> [cpu|cuda]"""
import json,sys,torch,torch.nn as nn
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import transformers.models.qwen4_moe.modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
print([n for n in dir(M) if n.endswith("ForCausalLM") or n.endswith("Model")])
c=json.load(open(sys.argv[1]))["text_config"]
dev=sys.argv[2] if len(sys.argv)>2 else "cpu"
c.update(num_hidden_layers=4, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
         shared_expert_intermediate_size=64, vocab_size=512, layer_types=["linear_attention"]*3+["full_attention"],
         ngram_vocab_size_base=4096, split_ngram_parts=4, mtp_num_hidden_layers=0)
cfg=Qwen4MoeTextConfig(**{k:v for k,v in c.items() if k not in("model_type",)})
torch.manual_seed(0)
model=M.Qwen4MoeForCausalLM(cfg).to(torch.bfloat16).to(dev).eval()
for p in model.parameters(): nn.init.normal_(p,0,0.02) if p.dim()>1 else None
print("params",sum(p.numel() for p in model.parameters())/1e6,"M")
from pte_bench import find_layers, Ctx, install, set_pte
from pte_moe import PTERoutedExperts
from pte_module import prune_to_budget, tensor_sha256
class Tok: pad_token_id=0; eos_token_id=1
name,L=find_layers(model); print("layers",name,len(L), type(L[0].mlp).__name__)
x=torch.randint(2,512,(2,24),device=dev)
with torch.no_grad(): ref=model(input_ids=x).logits.float()
ctx=Ctx(model,Tok(),[1,2],1,"routed","shared")
sha=tensor_sha256(L[1].mlp.experts.gate_up_proj)
params=install(ctx,"pte",0)
print("pte modules",len(ctx.pte),"params",len(params), type(L[1].mlp.experts).__name__)
set_pte(ctx,identity_mode=True)
with torch.no_grad(): idl=model(input_ids=x).logits.float()
set_pte(ctx,identity_mode=False)
with torch.no_grad(): soft=model(input_ids=x).logits.float()
print("identity maxdiff",(idl-ref).abs().max().item(),"soft-init maxdiff",(soft-ref).abs().max().item())
model.train(); 
for p in params: p.requires_grad_(True)
opt=torch.optim.AdamW(params,lr=0.5)
for s in range(5):
    opt.zero_grad(); loss=model(input_ids=x,labels=x).loss; loss.backward()
    g=sum(float(p.grad.norm()) for p in params if p.grad is not None); opt.step()
print("loss",float(loss),"gradnorm",g, "hard",sum(w.count_hard_edits() for w in ctx.pte.values()))
cands=sum(len(w.extract_candidates()) for w in ctx.pte.values())
kept=prune_to_budget(ctx.pte,10); set_pte(ctx,hard_eval=True); model.eval()
with torch.no_grad(): hard=model(input_ids=x).logits.float()
print("cands",cands,"kept",len(kept),"ids",sorted({k[1] for k in kept})[:6],"hard maxdiff",(hard-ref).abs().max().item())
# literal check: swap pages for real in a copy, compare
from pte_periodic import literal_page_swap
ctx.restore()
assert type(L[1].mlp.experts).__name__!="PTERoutedExperts"
saved={i:L[i].mlp.experts.gate_up_proj.data.clone() for i in (1,2)}
for i in (1,2):
    W=L[i].mlp.experts.gate_up_proj.data
    for e in range(8):
        W[e,:64]=literal_page_swap(W[e,:64],kept,i*1024+e)
with torch.no_grad(): lit=model(input_ids=x).logits.float()
print("literal vs hard maxdiff",(lit-hard).abs().max().item())
for i in (1,2): L[i].mlp.experts.gate_up_proj.data.copy_(saved[i])
assert tensor_sha256(L[1].mlp.experts.gate_up_proj)==sha, "base changed"
tol = 0.0 if dev == "cpu" else 0.05  # GPU: split gate/up GEMMs and grouped_mm may round differently in bf16
assert (lit-hard).abs().max().item() <= tol and (idl-ref).abs().max().item() <= tol and len(kept)==10, "mismatch"
print("test_moe OK")

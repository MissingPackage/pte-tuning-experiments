#!/bin/bash
# Runs on the pod, from /root/bench (copied there by scp). Detached on the pod itself.
# Model: Qwen/Qwen3.8-27B (qwen3_5, dense, 64 layers, hidden 5120, gate_proj 17408x5120).
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1   # ubuntu 24.04 image: PEP 668 blocks system pip (seen 12-19 on run #9)
export USE_HUB_KERNELS=NO   # with kernels uninstalled: from_pretrained must not ask for them (stage0 failure 2, 12-19)
mkdir -p /root/out
exec > >(tee -a /root/out/stdout.txt) 2>&1
echo "start $(date -u)"; nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q "transformers==5.27.1" huggingface_hub hf_transfer
pip install -q flash-linear-attention || true   # fast Gated-DeltaNet kernels; transformers falls back to torch
pip uninstall -y -q kernels || true   # transformers 5.27 kernelizes on model.train() with hub 'fla', which needs triton>3.4 (stage0 failure 12-19)
python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())"
export HF_HUB_ENABLE_HF_TRANSFER=1
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.8-27B', local_dir='/root/models/qwen3.8-27b', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])"
cd /root/bench
python test_periodic.py || { echo "test_periodic FAILED"; touch /root/out/FAILED; exit 1; }
# stage 0 (~5 min): whole pipeline on Qwen3.5-0.8B (same architecture), full 200 steps, small eval.
# Gate: every method finished, PTE kept >0 swaps, base weights unchanged (asserted inside). Else stop.
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.5-0.8B', local_dir='/root/models/qwen3.5-0.8b', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])"
python pte_bench.py --model /root/models/qwen3.5-0.8b --out /root/out/stage0 --layers 8,10,12,14,16,18,20,22 \
  --lora1_layer 14 --phases main --tasks realsql --seeds 0 --max_eval 16 --max_new 48 --wt_chunks 4 \
  --lr_override pte=0.08,pt3=0.01,lora1_1L=0.01,lora1_8L=0.003,lora8_8L=0.003 \
  || { echo "stage0 FAILED"; touch /root/out/FAILED; exit 1; }
python - <<'P' || { echo "stage0 gate FAILED"; touch /root/out/FAILED; exit 1; }
import json
rs = [json.loads(l) for l in open("/root/out/stage0/results.jsonl")]
got = {r["method"] for r in rs}
need = {"base", "random_pte", "pte", "pt3", "lora1_1L", "lora1_8L", "lora8_8L"}
assert need <= got, f"missing {need - got}"
pte = [r for r in rs if r["method"] == "pte"][0]
print("stage0 pte:", {k: pte.get(k) for k in ("raw_active_edits", "entries", "probe_nll_base", "probe_nll_pte_identity", "test_nll", "train_seconds")})
assert pte["raw_active_edits"] > 0, "PTE learned no swap in 200 steps"
P
# H100 secure, cap 12 $ (decision 83): realsql only. Part A = the verdict (PTE vs pt3, swept lr, 3 seeds,
# plus base and random_pte); part B = LoRA references at the grid's middle lr, 2 seeds, unswept.
# Same --out and same config key: part B appends to results.jsonl and reuses nothing it should not.
L="--model /root/models/qwen3.8-27b --out /root/out --layers 21,27,32,37,43,48,53,59 --lora1_layer 37 --tasks realsql"
python pte_bench.py $L --methods base,pte,pt3,random_pte --seeds 0,1,2
touch /root/out/PART_A_DONE
python pte_bench.py $L --methods lora1_1L,lora1_8L,lora8_8L --phases main --seeds 0,1
echo "finished $(date -u)"; touch /root/out/FINISHED

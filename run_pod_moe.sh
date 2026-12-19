#!/bin/bash
# Runs on the pod, from /root/bench. Model: Qwen/Qwen4-35B-A3B (qwen4_moe, 40 layers, hidden 2048,
# 256 experts top-8, fused experts.gate_up_proj [256, 1024, 2048], shared expert gate_proj [512, 2048]).
# 114 GB bf16 (66 GB experts, 41 GB n-gram embeddings): needs an H200 141 GB and >= 200 GB of disk.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1   # ubuntu 24.04 image: PEP 668 (run #9)
export USE_HUB_KERNELS=NO            # hub 'fla' kernel needs triton>3.4 (run #9)
mkdir -p /root/out
exec > >(tee -a /root/out/stdout.txt) 2>&1
echo "start $(date -u)"; nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /root | tail -1
pip install -q "transformers==5.27.1" huggingface_hub hf_transfer accelerate
pip install -q flash-linear-attention || true
pip uninstall -y -q kernels || true
# transformers 5.27 MoE dispatch reads torch.cuda device memory_clock_rate, missing in torch 2.8 (run #11):
# use H200 HBM3e bandwidth (4.8 TB/s); only moves the batched_mm/grouped_mm crossover, both are exact.
python - <<'PY'
import transformers.integrations.moe as m
p = m.__file__; s = open(p).read()
old = "bandwidth = 2 * properties.memory_clock_rate * 1e3 * properties.memory_bus_width / 8"
if old in s:
    open(p, "w").write(s.replace(old, "bandwidth = 4.8e12  # patched: torch 2.8 lacks memory_clock_rate")); print("moe.py patched")
PY
python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())"
export HF_HUB_ENABLE_HF_TRANSFER=1
python -c "from huggingface_hub import hf_hub_download as d; d('Qwen/Qwen4-35B-A3B','config.json',local_dir='/root/models/qwen4-35b-a3b')"
cd /root/bench
# stage 0a (seconds, while nothing is downloaded yet): code checks on tiny random models, on the GPU
python test_periodic.py || { echo "test_periodic FAILED"; touch /root/out/FAILED; exit 1; }
python test_moe.py /root/models/qwen4-35b-a3b/config.json cuda || { echo "test_moe FAILED"; touch /root/out/FAILED; exit 1; }
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen4-35B-A3B', local_dir='/root/models/qwen4-35b-a3b', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])"
echo "downloaded $(date -u)"; nvidia-smi --query-gpu=memory.used --format=csv
# Layers: the 27B's relative depths (0.33..0.92) on 40 layers. PTE on each routed expert's gate half
# (swaps inside one expert); LoRA and pt3 on the shared expert's gate_proj (always active).
L="--model /root/models/qwen4-35b-a3b --layers 13,17,20,23,27,30,33,37 --lora1_layer 23 --tasks realsql --pte_target routed --lora_target shared"
# stage 0b (~5 min): the real model, every method, 20 steps, 8 items. Gate: all finished, PTE kept >0 swaps,
# base weights unchanged (asserted inside), memory fits. Else stop.
python pte_bench.py $L --out /root/out/stage0 --phases main --seeds 0 --steps 20 --max_eval 8 --max_new 48 --wt_chunks 4 \
  --lr_override pte=0.08,pt3=0.01,lora1_1L=0.01,lora1_8L=0.003,lora8_8L=0.003 \
  || { echo "stage0 FAILED"; touch /root/out/FAILED; exit 1; }
python - <<'P' || { echo "stage0 gate FAILED"; touch /root/out/FAILED; exit 1; }
import json
rs = [json.loads(l) for l in open("/root/out/stage0/results.jsonl")]
need = {"base", "random_pte", "pte", "pt3", "lora1_1L", "lora1_8L", "lora8_8L"}
assert need <= {r["method"] for r in rs}, f"missing {need - {r['method'] for r in rs}}"
pte = [r for r in rs if r["method"] == "pte"][0]
print("stage0 pte:", {k: pte.get(k) for k in ("raw_active_edits", "entries", "probe_nll_base", "probe_nll_pte_identity", "train_seconds", "eval_seconds")})
assert pte["raw_active_edits"] > 0, "PTE learned no swap"
P
nvidia-smi --query-gpu=memory.used --format=csv
# Part A = the verdict on this model (PTE vs pt3, swept lr, 3 seeds, + base, random_pte); part B = LoRA, 2 seeds.
python pte_bench.py $L --out /root/out --methods base,pte,pt3,random_pte --seeds 0,1,2
touch /root/out/PART_A_DONE
python pte_bench.py $L --out /root/out --methods lora1_1L,lora1_8L,lora8_8L --phases main --seeds 0,1
touch /root/out/PART_B_DONE
# Part C (only if time is left; may be cut): dense-style PTE on the shared expert's gate_proj, for comparison.
python pte_bench.py --model /root/models/qwen4-35b-a3b --out /root/out/shared --layers 13,17,20,23,27,30,33,37 \
  --lora1_layer 23 --tasks realsql --pte_target shared --lora_target shared --methods pte --seeds 0,1
echo "finished $(date -u)"; touch /root/out/FINISHED

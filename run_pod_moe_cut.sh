#!/bin/bash
# Run #11 cut plan (MoE PTE is ~3 s/step, 6x the 27B): no sweep (27B lrs), base, pte/pt3 x2 seeds, random_pte x1, LoRA x1, no part C.
set -uo pipefail
exec >> /root/out/stdout.txt 2>&1
export USE_HUB_KERNELS=NO
cd /root/bench
L="--model /root/models/qwen4-35b-a3b --layers 13,17,20,23,27,30,33,37 --lora1_layer 23 --tasks realsql --pte_target routed --lora_target shared --phases main"
LR="--lr_override pte=0.08,pt3=0.01,lora1_1L=0.003,lora1_8L=0.001,lora8_8L=0.001"
echo "cut plan start $(date -u)"
python pte_bench.py $L $LR --out /root/out --methods base,pte --seeds 0
python pte_bench.py $L $LR --out /root/out --methods pt3,lora1_1L,lora1_8L,lora8_8L,random_pte --seeds 0
touch /root/out/PART_A_DONE
python pte_bench.py $L $LR --out /root/out --methods pte,pt3 --seeds 1
echo "finished $(date -u)"; touch /root/out/FINISHED

# PTE-tuning at scale

Experiments that take **PTE-tuning** from [alesha-pro/weird-silicon `02-pte-tuning`](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning) to larger models and compare it, at equal training budget, with prompt tuning and small LoRA adapters.

PTE-tuning adapts a frozen model without changing a single weight byte: it learns which 4-KiB memory pages of a layer's `gate_proj` to swap (Gumbel-softmax with a straight-through estimator over swap options inside groups of 32 pages). The adapter is a list of page swaps: 8 bytes each.

## What is here

- `pte_module.py`: the original differentiable page-swap module (from the source repo, lightly adapted).
- `pte_periodic.py`: generalisation to any row width (rows that do not align with 4-KiB pages, e.g. hidden 5120).
- `pte_moe.py`: PTE on the routed experts of a Qwen4-MoE block (fused `experts.gate_up_proj`); one swap space per expert.
- `pte_bench.py`: the benchmark. Methods: `base`, `random_pte` (random swaps, control), `pte`, `pt3` (3-token prompt tuning), `lora1_1L`, `lora1_8L`, `lora8_8L`. Learning rates swept on a dev split, then 2-3 seeds on a 200-item test set with generation.
- `test_periodic.py`, `test_moe.py`: correctness tests (identity routing reproduces the base model exactly; learned hard swaps equal the same pages literally swapped in memory; base weights unchanged).
- `run_pod.sh` (Qwen3.8-27B, one H100 80 GB), `run_pod_moe.sh` (Qwen4-35B-A3B, one H200 141 GB). Each runs a cheap stage 0 first as a gate.
- `data/`: task data from the source repo (`realsql` comes from sql-create-context; wikitext-2 test for perplexity).
- `results/`: raw `results.jsonl` and logs.

## Result: Qwen3.8-27B, task realsql (2026-12-19)

200 training steps, batch 4, 8 layers (21..59), budget 4092 swaps. Mean ± std across seeds; exact = exact-match rate on 200 test items.

| method | seeds | exact | test NLL | wikitext ppl | adapter |
|---|---|---|---|---|---|
| base | 1 | 0.115 | 0.612 | 11.12 | 0 |
| random_pte | 1 | 0.110 | 0.601 | 11.20 | 32.8 KB |
| **pte** | 3 | **0.663 ± 0.012** | 0.088 | 11.13 | 28.6 KB |
| pt3 | 3 | 0.465 ± 0.123 | 0.163 | 14.28 ± 2.05 | 30.7 KB |
| lora1_1L | 2 | 0.663 ± 0.004 | 0.083 | 11.18 | 45.1 KB |
| lora1_8L | 2 | 0.712 ± 0.025 | 0.064 | 11.16 | 360 KB |
| lora8_8L | 2 | 0.720 ± 0.035 | 0.056 | 11.27 | 2.9 MB |

Reading:
- PTE beats 3-token prompt tuning of similar size beyond seed variance (worst PTE seed 0.65 > best pt3 seed 0.555); pt3 is unstable and hurts general perplexity, PTE does not.
- PTE matches a rank-1 LoRA on one layer with 64% of its bytes, and is ~5 points below LoRAs on 8 layers that are 12-100x larger.
- Random swaps do nothing, as they should.
- Costs: PTE trains ~2.5x slower than LoRA; at lr 0.16 the 4092-swap budget saturates.
- Caveats: one task, 2-3 seeds. On the 27B the identity check is not bit-exact (NLL 0.5864 vs 0.5858, bf16 rounding in the split matmul, most likely); on 0.8B it is exact.

## In progress

Qwen4-35B-A3B (MoE): PTE on the routed experts' gate halves; LoRA and prompt tuning on the shared expert's gate.

## Environment notes

RunPod image `runpod/pytorch` (Ubuntu 24.04, torch 2.8, Triton 3.4) with transformers 5.27.1 needs: `PIP_BREAK_SYSTEM_PACKAGES=1`; `pip uninstall kernels` **and** `USE_HUB_KERNELS=NO` (the Hub `fla` kernel requires Triton > 3.4).

## License

The source repository is released under the **MIT + NO CLAUDE License (MITNC-1.0)**, whose Section 2 must flow down to derivative works. This repository contains derived code and data and is therefore distributed under the same license: see `LICENSE` (copyright notice of the original author retained). New files are contributed under the same terms.

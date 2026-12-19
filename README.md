# PTE-tuning at scale

Experiments that take **PTE-tuning** from [alesha-pro/weird-silicon `02-pte-tuning`](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning) to larger models and compare it, at equal training budget, with prompt tuning and small LoRA adapters.

PTE-tuning adapts a frozen model without changing a single weight byte: it learns which 4-KiB memory pages of a layer's `gate_proj` to swap (Gumbel-softmax with a straight-through estimator over swap options inside groups of 32 pages). The adapter is a list of page swaps: 8 bytes each.

## What is here

- `pte_module.py`: the original differentiable page-swap module (from the source repo, lightly adapted).
- `pte_periodic.py`: generalisation to any row width (rows that do not align with 4-KiB pages, e.g. hidden 5120).
- `pte_moe.py`: PTE on the routed experts of a Qwen4-MoE block (fused `experts.gate_up_proj`); one swap space per expert.
- `pte_bench.py`: the benchmark. Methods: `base`, `random_pte` (random swaps, control), `pte`, `pt3` (3-token prompt tuning), `lora1_1L`, `lora1_8L`, `lora8_8L`. Learning rates swept on a dev split, then 2-3 seeds on a 200-item test set with generation.
- `test_periodic.py`, `test_moe.py`: correctness tests (identity routing reproduces the base model exactly; learned hard swaps equal the same pages literally swapped in memory; base weights unchanged).
- `run_pod.sh` (Qwen3.8-27B, one H100 80 GB), `run_pod_moe.sh` (Qwen4-35B-A3B, one H200 141 GB). Each runs a cheap stage 0 first as a gate. `run_pod_moe_cut.sh` is the cut-down plan actually run on the MoE.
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

## Result: Qwen4-35B-A3B (MoE), task realsql (2026-12-19)

Same protocol, 8 layers (13..37), budget 4092 swaps. PTE acts on the gate halves of the 256 **routed** experts (one swap space per expert); LoRA and prompt tuning act on the **shared** expert's gate. One H200, cut-down plan (`run_pod_moe_cut.sh`): **no learning-rate sweep** (rates reused from the 27B: pte 0.08, pt3 0.01, lora1_1L 0.003, lora*_8L 0.001), 2 seeds for pte and pt3, 1 for the rest.

| method | seeds | exact | test NLL | wikitext ppl | adapter | train s |
|---|---|---|---|---|---|---|
| base | 1 | 0.640 | 0.698 | 11.73 | 0 | - |
| random_pte | 1 | 0.635 | 0.694 | 11.81 | 32.8 KB | - |
| **pte** | 2 | **0.685, 0.685** | 0.094 | 11.85, 11.88 | 20.7 KB | ~600 |
| pt3 | 2 | 0.695, 0.690 | 0.098 | 12.58, 14.78 | 12.3 KB | ~48 |
| lora1_1L | 1 | 0.620 | 0.157 | 12.18 | 5.1 KB | 31 |
| lora1_8L | 1 | 0.680 | 0.111 | 11.87 | 41 KB | 37 |
| lora8_8L | 1 | 0.660 | 0.100 | 12.29 | 328 KB | 37 |

Reading:
- The base model already gets 64% exact (the 27B got 11.5%), so the headroom is small: every adapter lands in 0.62-0.70. With 200 items the standard error of one rate is ~3.3 points, so **no method separates from the others**; PTE's +4.5 over base is about 1.4 SE.
- PTE is the most stable (two seeds identical) and, with lora1_1L/lora1_8L, leaves general perplexity almost untouched; pt3 matches it on exact but damages perplexity again (14.78 on seed 1).
- LoRA ran at learning rates tuned on the 27B, unswept here: it is probably under-tuned and this is not a fair loss for LoRA.
- Cost is the real finding: on the MoE, PTE trains **~16x slower than LoRA** (~3 s/step: every step rebuilds the swapped pages of 256 experts in 8 layers).
- Identity check exact on this model (probe NLL 0.682215 = 0.682215); base weights' sha256 unchanged after the run.
- `results/qwen4-35b-a3b/sweep_partial_pte_lr0.04` is an interrupted sweep point (the full plan would have taken ~4.3 h), kept for completeness.

## Environment notes

RunPod image `runpod/pytorch` (Ubuntu 24.04, torch 2.8, Triton 3.4) with transformers 5.27.1 needs: `PIP_BREAK_SYSTEM_PACKAGES=1`; `pip uninstall kernels` **and** `USE_HUB_KERNELS=NO` (the Hub `fla` kernel requires Triton > 3.4).

For Qwen4-MoE also (all in `run_pod_moe.sh`): `accelerate` (for `device_map`); a one-line patch to `transformers/integrations/moe.py`, which reads `memory_clock_rate`, a device property torch 2.8 lacks (replaced by a constant bandwidth); and the HF-format tokenizer in the checkpoint's `tokenizer-compat/` (the native one is tiktoken-based custom code), which `pte_bench.py` picks up when present.

## License

The source repository is released under the **MIT + NO CLAUDE License (MITNC-1.0)**, whose Section 2 must flow down to derivative works. This repository contains derived code and data and is therefore distributed under the same license: see `LICENSE` (copyright notice of the original author retained). New files are contributed under the same terms.

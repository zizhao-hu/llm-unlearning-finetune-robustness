# Unlearning Stability Under Fine-tuning

**Theme:** Career Edge — AI Job Market Portfolio Piece
**One-liner:** A benchmark that tests whether machine unlearning survives subsequent fine-tuning, paired with layer-wise probe analysis that explains *why* some methods hold and others collapse.

## Problem

Machine unlearning papers evaluate the unlearned model in isolation. In real deployment, the unlearned model will almost certainly be further fine-tuned — instruction-tuned, domain-adapted, or RLHF'd. Papers from 2023-2024 showed safety-aligned models can be undone with 100 fine-tuning steps. No systematic work asks the same question of machine unlearning specifically, despite the two mechanisms being structurally different (gradient ascent and representation misdirection operate very differently from RLHF). This gap matters for the EU AI Act's "right to be forgotten" requirements and any lab deploying unlearned models in a real pipeline.

## The sketch

Two unlearning methods (RMU and gradient ascent) are applied to Llama-3 8B on the WMDP forget set (bio/chem/cyber hazard knowledge). Two fine-tuning scenarios follow each: benign instruction-tuning on Alpaca-1k and continued pretraining on 10M tokens of Wikipedia. WMDP accuracy is measured at three checkpoints — pre-unlearning, post-unlearning, post-fine-tuning — yielding a 2×2 stability matrix. The mechanistic layer uses linear probes trained on residual stream activations at each layer, tracking how much WMDP knowledge each layer encodes across the three checkpoints. The hero visual is a per-layer probe-accuracy plot: if RMU's forget-set representation suppression survives fine-tuning while GA's weight-level changes rebound, the plot shows it clearly. A short CLI (`python eval.py --method rmu --finetune alpaca`) reproduces any cell of the matrix.

## Why now

WMDP ships with its own eval harness and forget/retain corpora, eliminating the hardest data-prep work. TransformerLens makes residual stream probing under 100 lines. The "fine-tuning undoes alignment" narrative is well-established in 2025 — this project asks the natural next question and is positioned to land as a short paper or tech report, not just a demo.

## Demo surface

A 2×2 heatmap (method × fine-tuning scenario) showing WMDP accuracy post-fine-tuning, next to two side-by-side layer probe plots showing one method's forget-set encoding rebounding across layers and the other holding flat.

## Risks / honest take

Compute cost for 2 methods × 2 fine-tuning runs × full WMDP eval on 8B is non-trivial without cluster access — this student has CARC, but wall-clock time may compress the mechanistic analysis. The more likely problem: both methods fail equally, which is technically a valid finding but produces a less interesting story than differential robustness.

## Stack guess

Python, HuggingFace Transformers, TransformerLens, WMDP eval harness, Llama-3 8B, matplotlib for probe plots; run on A6000 via SLURM.

---

_Spawned from [auto-brainstorm](https://github.com/zizhao-hu/auto-brainstorm) on 2026-04-26. Theme: `career-edge`. This repo is auto-generated — if no one stars, forks, or files an issue within 7 days, it gets garbage-collected._

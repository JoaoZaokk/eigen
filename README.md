# Eigen (Beta) & Cassandra + PLSS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25133582.svg)](https://doi.org/10.5281/zenodo.25133582)
[![Paper PDF (GitHub Release)](https://img.shields.io/badge/Paper-PDF%20(9%20pages)-b31b1b.svg)](https://github.com/JoaoZaokk/eigen/releases/latest/download/paper_eigen_cassandra_plss.pdf)
[![Status](https://img.shields.io/badge/Harness-Beta_(Programmatic%20CLI)-orange.svg)](#beta-status)
[![Hugging Face Weights](https://img.shields.io/badge/HuggingFace-Cassandra%20%26%20PLSS-FFD21E.svg)](https://huggingface.co/JoaoZaokk/cassandra-jepa-critic)
[![Sanitized Traces](https://img.shields.io/badge/HF%20Dataset-Clean%20Traces-10B981.svg)](https://huggingface.co/datasets/JoaoZaokk/eigen-claude55-clean-traces)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Official code, unit tests, compiled paper PDF, LaTeX source, and sanitized benchmark traces for:

> **Eigen & Cassandra: Zero-Softmax JEPA Trajectory Critics, Pyramid Long Story Short (PLSS), Anti-Spoofing Auto-Calibration, and the Agentic Overthinking Tax**  
> *Joao Zao (December 2026)*  
> **Direct Paper PDF:** [Zenodo DOI (`10.5281/zenodo.25133582`)](https://doi.org/10.5281/zenodo.25133582) · [GitHub Release PDF](https://github.com/JoaoZaokk/eigen/releases/latest/download/paper_eigen_cassandra_plss.pdf) · [In-Repo PDF](paper/main.pdf) · [Hugging Face Mirror](https://huggingface.co/JoaoZaokk/cassandra-jepa-critic/blob/main/paper_eigen_cassandra_plss.pdf)

<a id="beta-status"></a>
> **Beta Status Notice:** `Eigen` is currently released in **Beta** as a **programmatic Python/CLI exoskeleton** (`python -m eigen ...`) covering Layers 0–3: fail-closed `bwrap` sandboxing, AST anti-tamper oracle verification, multi-protocol proxy (`cortex-wire`), behavioral anti-spoofing + 3-level `autocalib`, deterministic `trace_cleaner` / 4-bucket splitter, multi-harness `recipe.yaml` compiler, and a Rich/ANSI control TUI (`/compact`, real git worktree `/rewind`, `/mode`, `/model`, `/clean-trace`). It is **not yet an interactive streaming chat REPL** (plain-text TUI inputs currently record turns/snapshots; live streaming tool-calling inside the TUI is planned post-Beta).

![Eigen & Cassandra + PLSS Architecture](paper/figures/fig1_eigen_cassandra_plss.png)

## Key Empirical Findings (0% Base Weight Mutation)

- **Cassandra Zero-Softmax JEPA Critic (`31.6M–34.0M`, `0` vocab softmax params):** Predicts impending tool errors (`AUROC 0.840`) and reasoning loops (`AUROC 0.859` held-out; `0.917` on chronologically future sessions) directly from `R=8` compressed hidden states in `1.6–5.6 ms`.
- **PLSS (*Pyramid Long Story Short*):** Fixed sharp recent tail + chronological salience-gated bounded spans (`<=8` chunks) + continuous midpoint RoPE + `log(m)` bias. Eliminates the `512:1` telephone-game cliff (`-10.1` to `-15.4 pts` AUROC) while matching/beating `8:1` at **`20–37:1`** (`210–225 KiB` @ 4K–8K = `234×–438×` smaller than LLM KV; `6.97 MiB` projected @ 256K).
- **Neural Steering Falsified vs. `FORK-ON-TRIGGER` (Mode C):** Mid-generation activation steering (Modes A/B) yielded `0%` flips (static steering `-12.5 pp`), whereas clean worktree backtrack (Mode C) gained `+4.2 pp` on `LFM3` and saved **`-14.0%` tokens (`-20,791`) & `-14.2%` wall time (`-54.6s`)** with **`0` false-positive harm** live on `Qwen4-35B-A3B` (`1.64 ms/turn` CPU sidecar).
- **The Agentic Overthinking Tax (`Claude 5.5` 12-Arm Matrix, `66` `bwrap` cases):** `sonnet-5-5 low` hit `6/6 (100%)` in `1,926` thinking tokens (`104.5s`, `$0.196`), `haiku-5-5 medium` hit `6/6` for `$0.043` (`24×` cheaper than `opus medium`), while `max` effort collapsed to `33%–50%` PASS at up to `$7.49` (`174×` cost).
- **Anti-Spoofing & Mini-Cascade GRPO (`KL=0`):** Behavioral fingerprinting caught `4/4 (100%)` live spoof attacks; `AutoCalib` auto-silenced `Sonnet/Opus` to `L0_silent`; and Stage 2B `LFM3-1.7B` LoRA + Phase A Cassandra Anti-Loop GRPO (`KL=0`) jumped from `0/66 → 20/66 (SFT) → 31/66` (`PRJ1+2+3 PASS`, `-51%` tokens, truncations `19 → 2`, PPL `14.45 → 14.42`).

![PLSS Compression Cliff](paper/figures/fig2_plss_compression_cliff.png)

![Agentic Overthinking Tax](paper/figures/fig3_overthinking_tax.png)

![Steering Falsification, FORK-ON-TRIGGER & Cascade](paper/figures/fig4_steering_fork_cascade.png)

## Quick Start (Standalone CLI & Tests)

```bash
# Run full standalone Eigen test suite (Linux with bubblewrap `bwrap` recommended)
pip install -e ".[tui,dev]"
pytest -q tests/

# CLI subcommands (Beta programmatic exoskeleton)
python -m eigen self-check
python -m eigen trace-clean raw_trace.jsonl clean_trace.jsonl
python -m eigen tui --once
```

## Privacy Boundary

The `5,927` internal development logs used to train `Cassandra` are **not** redistributed. This repository and its companion Hugging Face repositories release the complete training/evaluation code, canonical trace schema, 100% vocabulary-free continuous JEPA checkpoints, and sanitized `Claude 5.5` benchmark traces (`0` secrets, `0` held-out leakage).

## Paper, Checkpoints & Companion Releases

- **Compiled Paper PDF (9 pages):** [paper/main.pdf](paper/main.pdf) · [Release Download](https://github.com/JoaoZaokk/eigen/releases/latest/download/paper_eigen_cassandra_plss.pdf)
- **Reproducible LaTeX Source Bundle:** [paper/latex_source_eigen_cassandra_plss.tar.gz](paper/latex_source_eigen_cassandra_plss.tar.gz)
- **Cassandra JEPA / PLSS & Cascade LoRA Checkpoints (HF):** [huggingface.co/JoaoZaokk/cassandra-jepa-critic](https://huggingface.co/JoaoZaokk/cassandra-jepa-critic)
- **Sanitized Claude 5.5 Benchmark Traces (HF Dataset):** [huggingface.co/datasets/JoaoZaokk/eigen-claude55-clean-traces](https://huggingface.co/datasets/JoaoZaokk/eigen-claude55-clean-traces)
- **Companion Paper #1 (`Trace Condition` Sparse Attention & Trace-Tiered KV):** [github.com/JoaoZaokk/trace-condition](https://github.com/JoaoZaokk/trace-condition)
- **Companion Technical Report #3 (`EAGLE-Spark` Speculative Decoding):** [github.com/JoaoZaokk/eagle-spark](https://github.com/JoaoZaokk/eagle-spark)
- **Unified Hugging Face Collection:** [Zero-Mutation Sparse Attention, PLSS & Eigen Stack (2026)](https://huggingface.co/collections/JoaoZaokk/zero-mutation-sparse-attention-plss-and-eigen-stack-2026-6b1d4a0b3ab6ba3f9b2c7696)

## Citation (BibTeX)

```bibtex
@misc{zao2026eigencassandraplss,
  title     = {Eigen \& Cassandra: Zero-Softmax JEPA Trajectory Critics, Pyramid Long Story Short (PLSS), Anti-Spoofing Auto-Calibration, and the Agentic Overthinking Tax},
  author    = {Zao, Joao},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25133582},
  url       = {https://doi.org/10.5281/zenodo.25133582},
  note      = {Code (Beta): https://github.com/JoaoZaokk/eigen | Checkpoints: https://huggingface.co/JoaoZaokk/cassandra-jepa-critic}
}
```

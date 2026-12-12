# Mission `#193` (GPU 0, `$0`): Stage 2B Claude 5.5 Trace Transfer (`LoRA SFT/OPD`) + Mini-Cascade On-Policy GRPO (`KL=0`) on Frozen `LFM3-1.7B` (`[MEDIDO]`)

- **Timestamp (UTC):** `2026-12-11T02:22:36.746224+00:00`
- **Hardware:** `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=0`, `$0` local, Peak `VmHWM = 4.419 GiB <= 12.0 GiB`)
- **0% Base Weight Mutation:** `./models/LFM3-1.7B` SHA-256 identical before, after SFT-KL, after Phase A GRPO, and after Phase B GRPO: **`True`**
- **Clean Train Dataset Audit (`opd_sft_dataset.jsonl`):** `24` rows (`{'claude-sonnet-5-5': 13, 'claude-opus-5-5': 11}`), `61,670` assistant tokens, **`heldout_leakage_rows = 0`**, **`quarantine_leakage_rows = 0`**, **`empty_assistant_turns = 0`**, **`consecutive_assistant_turns = 0`**.
- **LoRA Config:** `r=32, alpha=64.0, dropout=0.0`, `142` layers wrapped (`32,210,944` trainable = `1.86%` of frozen base).
- **`bwrap` Calibration (`PRJ1..PRJ6`):** `6/6 ok=True` (`0/66 -> 66/66`).

---

## Headline Comparison (`PRJ1..PRJ6`, `66` Hidden `bwrap` Oracle Cases)

| Stage / Arm | ALL Projects (`6`) | **ALL Cases (`66`)** | **Train `PRJ1..PRJ4` (`42`)** | **STRICTLY HELD-OUT `PRJ5..PRJ6` (`24`)** | Compiled | Mean Gen Tok | Trunc | Wall (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Bare `LFM3-1.7B` (`0` LoRA) | `0/6` | **`0/66` (0.0%)** | `0/4` (`0/42`, 0.0%) | **`0/2` (`0/24`, 0.0%)** | `0/6` | `8766` | `19` | `522.5` |
| 2a. Stage 2B-1 `+Claude 5.5 LoRA` (Ep 8) | `0/6` | **`2/66` (3.03%)** | `0/4` (`2/42`, 4.76%) | **`0/2` (`0/24`, 0.0%)** | `1/6` | `5755` | `1` | `526.8` |
| 2b. Stage 2B-1 `+Claude 5.5 LoRA` (Ep 15) | `2/6` | **`20/66` (30.3%)** | `2/4` (`20/42`, 47.62%) | **`0/2` (`0/24`, 0.0%)** | `2/6` | `4858` | `4` | `409.4` |
| 3a. Stage 2B-2 `+Mini-Cascade Phase A (Anti-Loop GRPO, KL=0)` | `3/6` | **`31/66` (46.97%)** | `3/4` (`31/42`, 73.81%) | **`0/2` (`0/24`, 0.0%)** | `3/6` | `4269` | `2` | `352.5` |
| **3b. Stage 2B-2 `+Mini-Cascade Phase B (Code RLVR GRPO, KL=0)`** | `2/6` | **`26/66` (39.39%)** | `2/4` (`26/42`, 61.9%) | **`0/2` (`0/24`, 0.0%)** | `3/6` | `3833` | `3` | `313.9` |

## Per-Project Breakdown (`PRJ1..PRJ4` Train vs `PRJ5..PRJ6` Strictly Held-Out)

| Project | Split | Bare `LFM3` | SFT Ep8 | SFT Ep15 | Phase A (Anti-Loop) | **Phase B (Code RLVR)** |
|---|---|---|---|---|---|---|
| `PRJ1_rs_rle_codec_cli` | `train` | `FAIL 0/10` | `FAIL 2/10` | `PASS 10/10` | `PASS 10/10` | `PASS 10/10` |
| `PRJ2_rs_kv_wal_store` | `train` | `FAIL 0/10` | `FAIL 0/10` | `PASS 10/10` | `PASS 10/10` | `PASS 10/10` |
| `PRJ3_py_tx_wal_multifile` | `train` | `FAIL 0/11` | `FAIL 0/11` | `FAIL 0/11` | `PASS 11/11` | `FAIL 6/11` |
| `PRJ4_py_mini_sql_engine` | `train` | `FAIL 0/11` | `FAIL 0/11` | `FAIL 0/11` | `FAIL 0/11` | `FAIL 0/11` |
| `PRJ5_rs_cron_matcher_cli` | `heldout` | `FAIL 0/12` | `FAIL 0/12` | `FAIL 0/12` | `FAIL 0/12` | `FAIL 0/12` |
| `PRJ6_rs_expr_calc_cli` | `heldout` | `FAIL 0/12` | `FAIL 0/12` | `FAIL 0/12` | `FAIL 0/12` | `FAIL 0/12` |

## Mini-Cascade On-Policy GRPO (`KL = 0`, `Nemotron-Cascade arXiv:2512.13607`) Telemetry
- **Mini-Phase A (Anti-Verbosity / Anti-Loop, Cassandra `p_lex_loop`, `KL=0`):** `4` Train groups (`G=4`) -> `4` updated, `0` dynamically filtered (`zero-var`).
- **Mini-Phase B (Code RLVR in `bwrap`, pure objective test-pass reward, `KL=0`):** `8` Train groups (`G=4`) -> `4` updated, `4` dynamically filtered (`zero-var`).
- **Catastrophic-Forgetting NLL Audit (`eval_heldout.bin`, `16K` coding/tool_call/compaction tokens):** `Bare = 2.5287 (PPL 12.5368)` → `SFT Ep8 = 2.6062 (PPL 13.547)` → `SFT Ep15 = 2.671 (PPL 14.454)` → `Phase A = 2.6687 (PPL 14.4211)` → `Phase B GRPO = 2.6666 (PPL 14.3913)`.

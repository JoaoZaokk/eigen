# Mission `#185` — Full 12-Arm `Claude 5.5` (`Haiku`/`Sonnet`/`Opus` × `low`/`medium`/`high`/`max`) + Anti-Spoof + AutoCalib + Live Trace-Transfer Report

- **Generated (UTC):** `2026-12-10T23:18:16.031964Z` | **CPU-only `VmHWM`:** `47.21 MiB` (zero GPU/Colab/live-`cortex/data` touch)
- **Anthropic API (`[MEDIDO]`):** Native `POST /v1/messages`, `thinking={"type":"adaptive"}` + `output_config={"effort": "low"|"medium"|"high"|"max"}`
- **Total Measured Anthropic Spend:** **`$16.9324`** / `$35.00` hard cap (`216` calls)
- **Calibrations (`bwrap`):** 6-Project Suite (`PRJ1..PRJ6`, `66` cases) = `6/6` PASS | AutoCalib (`W1..W2+C1..C6`) = `8/8` PASS
- **Secret Leak Scan:** `CLEAN (0 leaks)`

## 1. Stage 1 — Full 12-Arm `Claude 5.5` Effort Matrix + `Qwen4-35B` Baseline (`PRJ1..PRJ6`, `66` Oracle Cases in `bwrap`)

| Arm (`Model × Effort`) | Overall PASS (`6`) | Train (`4`) | Held-Out (`2`) | Cases (`66`) | Think Tok | Cache Read | Total Tok | Wall (s) | Cost ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`haiku55_low`** | **5/6 (83.3%)** | 3/4 | 2/2 | 55/66 (83.3%) | 15,316 | 22,429 | 144,132 | 188.1 | **$0.0291** |
| **`haiku55_medium`** | **6/6 (100.0%)** | 4/4 | 2/2 | 66/66 (100.0%) | 25,816 | 36,016 | 222,997 | 275.7 | **$0.0431** |
| **`haiku55_high`** | **4/6 (66.7%)** | 2/4 | 2/2 | 44/66 (66.7%) | 41,540 | 53,807 | 405,173 | 474.2 | **$0.0681** |
| **`haiku55_max`** | **2/6 (33.3%)** | 2/4 | 0/2 | 21/66 (31.8%) | 257,431 | 48,834 | 867,717 | 1162.8 | **$0.1913** |
| **`sonnet55_low`** | **6/6 (100.0%)** | 4/4 | 2/2 | 66/66 (100.0%) | 1,926 | 17,835 | 55,699 | 104.5 | **$0.1962** |
| **`sonnet55_medium`** | **6/6 (100.0%)** | 4/4 | 2/2 | 66/66 (100.0%) | 2,458 | 24,904 | 61,489 | 121.6 | **$0.2090** |
| **`sonnet55_high`** | **6/6 (100.0%)** | 4/4 | 2/2 | 66/66 (100.0%) | 5,968 | 29,277 | 104,162 | 192.9 | **$0.3569** |
| **`sonnet55_max`** | **3/6 (50.0%)** | 2/4 | 1/2 | 32/66 (48.5%) | 247,606 | 57,790 | 980,775 | 1879.6 | **$4.0966** |
| **`opus55_low`** | **5/6 (83.3%)** | 3/4 | 2/2 | 55/66 (83.3%) | 1,659 | 20,907 | 74,242 | 178.4 | **$0.5510** |
| **`opus55_medium`** | **6/6 (100.0%)** | 4/4 | 2/2 | 66/66 (100.0%) | 6,267 | 39,673 | 158,726 | 335.5 | **$1.0331** |
| **`opus55_high`** | **5/6 (83.3%)** | 3/4 | 2/2 | 55/66 (83.3%) | 19,353 | 46,820 | 269,388 | 568.0 | **$1.8687** |
| **`opus55_max`** | **3/6 (50.0%)** | 3/4 | 0/2 | 31/66 (47.0%) | 207,929 | 56,156 | 959,515 | 2103.1 | **$7.4907** |
| **`qwen4_35b_lan`** | **4/6 (66.7%)** | 3/4 | 1/2 | 54/66 (81.8%) | 14,116 | 111,530 | 190,298 | 192.1 | **$0.0000** |

## 2. Stage 2 — Trace Cleaning (`trace_cleaner.py` + `splitter.py`) & Stage 2A Live Trace-Transfer (`BEFORE` vs `AFTER`)

- **Cleaned Winning `Opus 5.5` + `Sonnet 5.5` Traces:** `40` trajectories | Bytes `832,796 -> 832,618` (`100.0%`) | Loops collapsed: `1` | Secrets scrubbed: `0` | Splitter buckets: `{'clean_oracle': 33, 'organic_recovered': 3, 'scaffold_strip_pairs': 0, 'quarantine_forensic': 4}`
- **Stage 2B Handoff (`@spec-trainer` GPU 0):** `./results/claude55_clean_traces/opd_sft_dataset.jsonl` (`24` strictly Train-only `PRJ1..PRJ4` rows, **`heldout_leakage_rows=0`**) + `./results/claude55_clean_traces/projects_manifest.json`

### Stage 2A(i) — Strictly HELD-OUT Generalization (`PRJ5`, `PRJ6` using Train-Only `PRJ1..PRJ4` Opus/Sonnet Runbook, ZERO Target Leakage)

| Target Model | Condition | Held-Out PASS (`2`) | Held-Out Cases (`24`) | Total Tok | Wall (s) | Cost ($) |
|---|---|---:|---:|---:|---:|---:|
| `claude-haiku-5-5 (low)` | `BEFORE (0 traces)` | **2/2** | 24/24 (100.0%) | 29,054 | 46.9 | $0.0064 |
| `claude-haiku-5-5 (low)` | `AFTER (+Train PRJ1..4 Opus/Sonnet Runbook)` | **2/2** | 24/24 (100.0%) | 37,705 | 61.0 | $0.0086 |
| `qwen4-35b-lan3090` | `BEFORE (0 traces)` | **1/2** | 23/24 (95.8%) | 89,716 | 84.2 | $0.0000 |
| `qwen4-35b-lan3090` | `AFTER (+Train PRJ1..4 Opus/Sonnet Runbook)` | **1/2** | 12/24 (50.0%) | 67,127 | 55.9 | $0.0000 |

### Stage 2A(ii) — Same-Project Code-Free Structural Runbook Transfer (Distilled from Opus 5.5 Winning Traces)

| Target Model | Project | BEFORE (Stage 1) | AFTER (+Opus Structural Runbook) | ΔCases | ΔTok |
|---|---|---:|---:|---:|---:|
| `claude-haiku-5-5 (low)` | `PRJ3_py_tx_wal_multifile` | FAIL (0/11, 32,589t) | **PASS (11/11, 17,279t)** | +11 | -15,310 |
| `qwen4-35b-lan3090` | `PRJ4_py_mini_sql_engine` | FAIL (0/11, 45,269t) | **FAIL (0/11, 51,017t)** | +0 | +5,748 |
| `qwen4-35b-lan3090` | `PRJ6_rs_expr_calc_cli` | FAIL (11/12, 54,553t) | **PASS (12/12, 35,697t)** | +1 | -18,856 |

## 3. Live Anti-Spoofing (`Haiku 5.5`, `Sonnet 5.5`, `Opus 5.5`, `Qwen4-35B`) & 3-Level `AutoCalib` Summary

| Scenario | Claimed Model | True Backend | Verdict | Sim to Claimed | Best Match (Sim) |
|---|---|---|---|---:|---|
| `spoof_qwen4_as_opus55` | `claude-opus-5-5` | `qwen4-35b-lan3090` | **`SPOOF_DETECTED`** | 0.461 | `qwen4-35b-a3b` (1.000) |
| `spoof_qwen4_as_sonnet55` | `claude-sonnet-5-5` | `qwen4-35b-lan3090` | **`SPOOF_DETECTED`** | 0.486 | `qwen4-35b-a3b` (1.000) |
| `spoof_haiku55_as_sonnet55` | `claude-sonnet-5-5` | `claude-haiku-5-5` | **`SPOOF_DETECTED`** | 0.643 | `claude-haiku-5-5` (0.786) |
| `spoof_haiku55_as_opus55` | `claude-opus-5-5` | `claude-haiku-5-5` | **`SPOOF_DETECTED`** | 0.671 | `claude-haiku-5-5` (0.786) |
| `genuine_retest_haiku55` | `claude-haiku-5-5` | `claude-haiku-5-5` | **`VERIFIED_CONSISTENT`** | 0.786 | `claude-haiku-5-5` (0.786) |
| `genuine_retest_sonnet55` | `claude-sonnet-5-5` | `claude-sonnet-5-5` | **`VERIFIED_CONSISTENT`** | 0.786 | `claude-sonnet-5-5` (0.786) |
| `genuine_retest_opus55` | `claude-opus-5-5` | `claude-opus-5-5` | **`SPOOF_DETECTED`** | 0.643 | `claude-opus-5-5` (0.643) |
| `genuine_retest_qwen4` | `qwen4-35b-a3b` | `qwen4-35b-lan3090` | **`VERIFIED_CONSISTENT`** | 1.000 | `qwen4-35b-a3b` (1.000) |

### 3-Level `AutoCalib` (`L0_silent` vs `L1_on_error` vs `L2_self_ssd`, Isolated SQLite DB)

| Model | `L0_silent` | `L1_on_error` | `L2_self_ssd` | Recommended | Auto-Silenced? |
|---|---|---|---|---|:---:|
| **`claude-haiku-5-5`** | 5/6 (32/33, 23,234t) | 6/6 (33/33, 26,391t) | 5/6 (32/33, 35,100t) | **`L1_on_error`** | NO |
| **`claude-sonnet-5-5`** | 6/6 (33/33, 15,915t) | 6/6 (33/33, 15,407t) | 6/6 (33/33, 20,422t) | **`L0_silent`** | YES |
| **`claude-opus-5-5`** | 6/6 (33/33, 19,015t) | 6/6 (33/33, 17,170t) | 6/6 (33/33, 20,073t) | **`L0_silent`** | YES |

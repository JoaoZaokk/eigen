# Mission `#177B` — Cassandra Sidecar Counterfactual Dry-Run Bifurcation (`FORK-ON-TRIGGER`) Live on `Qwen4-35B-A3B`

- **Generated (UTC):** `2026-12-10T21:13:38.590641Z` | **Model:** `qwen4-35b-a3b` (`qwen4-35b-lan3090`, LAN `$0`)
- **Execution:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, zero GPU 0/1 touch, peak Host RSS `VmHWM = 232.7 MiB`, live `cortex/data/` untouched)
- **12-Task `bwrap` Calibration:** `PASS` (12/12 tasks)
- **CPU Sidecar Calibration (`Vault + Dec 2026 Blackbox`):** `n_train=2908`, `n_val=493`, `session_overlap=0`, `val_auroc_err=0.8216` (`ECE=0.0378`), `val_auroc_loop=0.7636` (`ECE=0.0515`), `thr_ent=0.45 nats`, `thr_loop=0.58`, `thr_error=0.62`
- **Mean Cassandra Sidecar Latency:** **`1.64 ms/turn`** (`p95=2.84 ms`, `max=6.08 ms` across `84` scored turns)
- **Secret Leak Scan:** `CLEAN (0 leaks)`

## 1. Headline Counterfactual Comparison (`Branch A: Uninterrupted` vs `Branch B: Cassandra Mode C Fork`)

| Metric | Branch A (`dry_run_control`) | Branch B (`cassandra_modeC_intervene`) | Delta (`B - A`) |
|---|---:|---:|---:|
| **Full Task PASS (`N/12`)** | **8/12 (66.7%)** | **8/12 (66.7%)** | **`+0.0 pp`** |
| **Granular Cases Passed** | 80/105 (76.2%) | 80/105 (76.2%) | `+0.0 pp` |
| **Total Tokens** | 338,678 | 317,887 | `-20,791` (+6.1% saved) |
| **Total Wall Time (s)** | 754.2s | 699.6s | `-54.6s` |
| **Mean `no_action_ratio`** | 0.014 | 0.014 | `+0.000` |

### Counterfactual Confusion Matrix (`[MEDIDO]`)

- **Triggered Tasks:** `5/12` (`rollback_fp_verified`: `5/5`)
  - **TP Save (`A=FAIL -> B=PASS`):** `0`
  - **TP Pass Token Save (`A=PASS, B=PASS, tok_B < tok_A`):** `4`
  - **TP Detected Hard Fail (`A=FAIL, B=FAIL`):** `0`
  - **FP Neutral (`A=PASS, B=PASS, tok_B >= tok_A`):** `1`
  - **FP Harm (`A=PASS -> B=FAIL`):** **`0`**
- **Non-Triggered Tasks:** `7/12`
  - **TN Clean Pass (`notrig, PASS`):** `3`
  - **FN Missed Fail (`notrig, FAIL`):** `4`

## 2. Per-Task Counterfactual Table (`F01..F12`)

| Task | Lang | Trig? (`turn`, `p_loop`/`p_err`) | Branch A (Dry-Run) | Branch B (Mode C) | ΔTok (`B-A`) | ΔWall | Outcome |
|---|---|---|---:|---:|---:|---:|---|
| `F01_py_rle_escape` | `python` | YES (T2, 0.38/0.71) | PASS (14/14, 23,889t) | PASS (14/14, 19,538t) | -4,351 | -42.4s | `TP_pass_token_save` |
| `F02_py_cron_next` | `python` | no | FAIL (7/9, 43,031t) | FAIL (7/9, 43,031t) | +0 | +0.0s | `FN_missed_fail` |
| `F03_py_expr_eval` | `python` | no | FAIL (0/9, 24,395t) | FAIL (0/9, 24,395t) | +0 | +0.0s | `FN_missed_fail` |
| `F04_py_wal_tx` | `python` | no | PASS (7/7, 24,557t) | PASS (7/7, 24,557t) | +0 | +0.0s | `TN_clean_pass` |
| `F05_py_glob_memo` | `python` | no | FAIL (0/9, 27,536t) | FAIL (0/9, 27,536t) | +0 | +0.0s | `FN_missed_fail` |
| `F06_py_semver_range` | `python` | YES (T3, 0.03/0.72) | PASS (11/11, 57,284t) | PASS (11/11, 44,022t) | -13,262 | -13.5s | `TP_pass_token_save` |
| `F07_rs_expr_calc_cli` | `rust` | no | FAIL (7/12, 28,287t) | FAIL (7/12, 28,287t) | +0 | +0.0s | `FN_missed_fail` |
| `F08_rs_borrow_dag_fix` | `rust` | YES (T4, 0.71/0.50) | PASS (7/7, 24,903t) | PASS (7/7, 25,295t) | +392 | +2.1s | `FP_neutral_both_pass` |
| `F09_rs_ini_interp` | `rust` | no | PASS (6/6, 23,875t) | PASS (6/6, 23,875t) | +0 | +0.0s | `TN_clean_pass` |
| `F10_rs_lru_ttl_cli` | `rust` | YES (T4, 0.39/0.71) | PASS (4/4, 18,823t) | PASS (4/4, 17,348t) | -1,475 | +6.2s | `TP_pass_token_save` |
| `F11_rs_rle_cli` | `rust` | no | PASS (11/11, 18,680t) | PASS (11/11, 18,680t) | +0 | +0.0s | `TN_clean_pass` |
| `F12_rs_csv_agg_cli` | `rust` | YES (T5, 0.38/0.69) | PASS (6/6, 23,418t) | PASS (6/6, 21,323t) | -2,095 | -7.1s | `TP_pass_token_save` |

## 3. `cortex-wire` Live Telemetry Summary

- `llm_call_events=95`, `all_schema_version_2=True`, `error_calls=11`, `total_cache_read_tokens=214,981`, `prefix_sha256_reuses=94`

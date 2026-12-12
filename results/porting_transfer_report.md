# Python → Rust Porting + `muse-ember-1.1` (`low` vs `high`) + Cross-Model SSD Cache Transfer to `LFM3-1.7B` (`[MEDIDO]`)

- **Timestamp (UTC):** `2026-12-09T18:24:51.328242Z`
- **Apps Split (Strict Anti-Leakage):** Experience-Building (`P1_rle_codec_cli`, `P2_kv_wal_store`) | Strictly HELD-OUT Eval (`P3_cron_matcher_cli`, `P4_expr_calc_cli`)
- **SSD Cache Footprint:** **`15.88 KB`** on disk (`db=12288 B`, `jsonl=3968 B`), **`0.0 MiB` extra GPU VRAM**, `zero_heldout_leakage=True`, sources=`['P1_rle_codec_cli', 'P2_kv_wal_store']`
- **Wire Telemetry (`http://127.0.0.1:8789`):** `llm_call_events=116`, `all_schema_version_2=True`, `prefix_sha256_reuses=112`, `muse_ember_efforts={'low': 21, 'high': 24}`

## Experiment 1 & 2 — Big Models Across All 4 Python → Rust Apps (`P1..P4`)

| Arm | Apps Passed | Compiled | Compile 1st Try | Cases Passed | Reasoning Tok | Total Tok | No-Act Ratio | Wall (s) | Cost ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `muse-ember-1.1` (`effort=low`) | 3/4 (75.0%) | 3/4 | 3/4 | 34/44 (77.3%) | 10,026 | 80,491 | 0.000 | 90.4 | $0.00000 |
| `muse-ember-1.1` (`effort=high`) | 2/4 (50.0%) | 2/4 | 2/4 | 24/44 (54.5%) | 27,075 | 152,571 | 0.000 | 183.4 | $0.00000 |
| `qwen4-35b-lan3090` (LAN 3090) | 3/4 (75.0%) | 3/4 | 3/4 | 32/44 (72.7%) | 24,817 | 167,884 | 0.167 | 260.6 | $0.00000 |

## Experiment 3 — Frozen `LFM3-1.7B` Controlled SSD Transfer on Strictly HELD-OUT Apps (`P3`, `P4`)

| Condition | SSD Card Chars | Held-Out Apps Passed | `rustc` Compiled | Parity Cases Passed | Total Tok | No-Act Ratio | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **3a) `LFM3-1.7B` Bare (`L0`, 0 cache)** | 0 | 0/2 (0.0%) | 0/2 | 0/24 (0.0%) | 84,185 | 0.667 | 336.6 |
| **3b) `LFM3-1.7B` + Self-Learned SSD Cache** | 1000 | 0/2 (0.0%) | 0/2 | 0/24 (0.0%) | 58,730 | 1.000 | 209.9 |
| **3c) `LFM3-1.7B` + Big-to-Small SSD CoT Card** | 1797 | 0/2 (0.0%) | 0/2 | 0/24 (0.0%) | 59,348 | 1.000 | 237.1 |

### `LFM3-1.7B` Self-Learning Rounds on Apps 1–2 (`P1`, `P2`)
- **Round 1 (0 cache):** apps=0/2, compiled=0/2, cases=0/20 (0.0%)
- **Round 2 (w/ Round-1 SSD lessons):** apps=0/2, compiled=0/2, cases=0/20 (0.0%)

## Granular Per-App Breakdown

| Arm | App | Split | Compiled | Cases | Passed | Reason Tok | Total Tok | Wall (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `arm1_ember_low` | `P1_rle_codec_cli` | `train` | NO | 0/10 | FAIL | 4,095 | 26,356 | 30.9 |
| `arm1_ember_low` | `P2_kv_wal_store` | `train` | YES | 10/10 | PASS | 1,916 | 19,207 | 17.5 |
| `arm1_ember_low` | `P3_cron_matcher_cli` | `heldout` | YES | 12/12 | PASS | 2,031 | 20,662 | 24.8 |
| `arm1_ember_low` | `P4_expr_calc_cli` | `heldout` | YES | 12/12 | PASS | 1,984 | 14,266 | 17.2 |
| `arm1_ember_high` | `P1_rle_codec_cli` | `train` | NO | 0/10 | FAIL | 4,403 | 30,958 | 33.3 |
| `arm1_ember_high` | `P2_kv_wal_store` | `train` | NO | 0/10 | FAIL | 3,406 | 37,852 | 37.5 |
| `arm1_ember_high` | `P3_cron_matcher_cli` | `heldout` | YES | 12/12 | PASS | 8,493 | 36,433 | 46.9 |
| `arm1_ember_high` | `P4_expr_calc_cli` | `heldout` | YES | 12/12 | PASS | 10,773 | 47,328 | 65.6 |
| `arm2_qwen4` | `P1_rle_codec_cli` | `train` | YES | 10/10 | PASS | 544 | 36,233 | 48.8 |
| `arm2_qwen4` | `P2_kv_wal_store` | `train` | YES | 10/10 | PASS | 9,915 | 37,411 | 60.0 |
| `arm2_qwen4` | `P3_cron_matcher_cli` | `heldout` | YES | 12/12 | PASS | 7,119 | 49,013 | 79.6 |
| `arm2_qwen4` | `P4_expr_calc_cli` | `heldout` | NO | 0/12 | FAIL | 7,239 | 45,227 | 72.2 |
| `arm3a_lfm3_bare` | `P3_cron_matcher_cli` | `heldout` | NO | 0/12 | FAIL | 42,938 | 54,425 | 239.4 |
| `arm3a_lfm3_bare` | `P4_expr_calc_cli` | `heldout` | NO | 0/12 | FAIL | 24,576 | 29,760 | 97.2 |
| `arm3b_lfm3_train_r1` | `P1_rle_codec_cli` | `train` | NO | 0/10 | FAIL | 30,709 | 40,406 | 125.7 |
| `arm3b_lfm3_train_r1` | `P2_kv_wal_store` | `train` | NO | 0/10 | FAIL | 24,576 | 28,404 | 88.7 |
| `arm3b_lfm3_train_r2` | `P1_rle_codec_cli` | `train` | NO | 0/10 | FAIL | 26,216 | 30,707 | 113.0 |
| `arm3b_lfm3_train_r2` | `P2_kv_wal_store` | `train` | NO | 0/10 | FAIL | 24,576 | 28,589 | 89.8 |
| `arm3b_lfm3_self_ssd` | `P3_cron_matcher_cli` | `heldout` | NO | 0/12 | FAIL | 24,576 | 28,675 | 109.9 |
| `arm3b_lfm3_self_ssd` | `P4_expr_calc_cli` | `heldout` | NO | 0/12 | FAIL | 24,576 | 30,055 | 100.0 |
| `arm3c_lfm3_big_transfer` | `P3_cron_matcher_cli` | `heldout` | NO | 0/12 | FAIL | 24,576 | 28,984 | 117.1 |
| `arm3c_lfm3_big_transfer` | `P4_expr_calc_cli` | `heldout` | NO | 0/12 | FAIL | 24,576 | 30,364 | 119.9 |

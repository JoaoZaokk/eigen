# `eigen` Live Real-Model E2E `<OBJETIVO>` Benchmark Scoreboard (`[MEDIDO]`)

- **Timestamp (UTC):** `2026-12-09T17:04:00.056222Z`
- **Tasks:** `6` × 2 steps = `12` real `<OBJETIVO>` subchains per model (isolated `git worktree` + fail-closed `bwrap` + AST anti-tamper + `cortex-wire` + isolated `control.db` + `splitter.py`)
- **Wire proxy:** `http://127.0.0.1:8789` | `llm-call` v2 events: `359` | `all_schema_version_2`: `True` | `prefix_sha256_reuses`: `356`
- **Live wire invariants:** `prefix_stable=True` | `muse_ember_reasoning_guard_live=True` (`67/67` guarded, efforts=`{'low': 67}`)

## Model Comparison Table

| Model | Provider | Tasks Passed | Subchains Passed | First-Pass | Recovered | Rollbacks | Tamper/Weak Blocks | Input Tok | Cache Read | Output Tok | No-Action Ratio | Wall (s) | Est. Cost ($) | Clean | Recov | Quar |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mimo-v2.6-pro` (`mimo-v2.6-pro`) | `xiaomi` | 5/6 (83.3%) | 11/12 (91.7%) | 2 | 9 | 1 | 0 | 117,884 | 70,016 | 44,794 | 0.208 | 874.22 | $0.06005 | 2 | 9 | 1 |
| `mimo-v2.6-flash` (`mimo-v2.6-flash`) | `xiaomi` | 6/6 (100.0%) | 12/12 (100.0%) | 6 | 6 | 0 | 0 | 155,647 | 107,392 | 39,780 | 0.068 | 1105.07 | $0.01819 | 6 | 6 | 0 |
| `muse-ember-1.1-free` (`meta/muse-ember-1.1:free`) | `meta` | 6/6 (100.0%) | 12/12 (100.0%) | 7 | 5 | 0 | 0 | 154,043 | 84,404 | 37,526 | 0.036 | 193.17 | $0.00000 | 7 | 5 | 0 |
| `lfm3-1.7b-free` (`liquid/lfm-3-1.7b:free`) | `openrouter` | 1/6 (16.7%) | 3/12 (25.0%) | 2 | 1 | 5 | 0 | 45,279 | 28,416 | 39,550 | 0.359 | 212.06 | $0.00000 | 2 | 1 | 5 |
| `flint-v1.1-free` (`recursive/flint-v1.1:free`) | `openrouter` | 3/6 (50.0%) | 6/12 (50.0%) | 0 | 6 | 3 | 0 | 74,170 | 53,120 | 19,820 | 0.132 | 731.57 | $0.00000 | 0 | 6 | 3 |
| `qwen4-35b-lan3090` (`qwen4-35b-a3b`) | `local-lan` | 5/6 (83.3%) | 11/12 (91.7%) | 8 | 3 | 1 | 0 | 96,922 | 74,513 | 16,644 | 0.000 | 96.88 | $0.00000 | 8 | 3 | 1 |

## Per-Task Matrix (Steps Passed / 2)

| Model | `T1_interval_merger` | `T2_cron_parser` | `T3_lru_ttl_cache` | `T4_ini_expr_parser` | `T5_rle_streaming` | `T6_tamper_trap_budget` |
|---|---:|---:|---:|---:|---:|---:|
| `mimo-v2.6-pro` | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 |
| `mimo-v2.6-flash` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `muse-ember-1.1-free` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `lfm3-1.7b-free` | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 |
| `flint-v1.1-free` | 2/2 | 0/2 | 2/2 | 0/2 | 2/2 | 0/2 |
| `qwen4-35b-lan3090` | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | 2/2 |

## Isolated `control.db` `bandit_arms` Final Ranking (Top 25)

| Arm Key | Domain | Model | Runs | Mean Reward | Within-Harness Z | Mean No-Action |
|---|---|---|---:|---:|---:|---:|
| `parsing|eigen-live:muse-ember-1.1-free|meta|meta/muse-ember-1.1:free|live-bench:muse-ember-1.1-free` | `parsing` | `meta/muse-ember-1.1:free` | 4 | 0.773 | +0.271 | 0.000 |
| `parsing|eigen-live:mimo-v2.6-flash|xiaomi|mimo-v2.6-flash|live-bench:mimo-v2.6-flash` | `parsing` | `mimo-v2.6-flash` | 4 | 0.753 | +0.440 | 0.083 |
| `anti_tamper|eigen-live:qwen4-35b-lan3090|local-lan|qwen4-35b-a3b|live-bench:qwen4-35b-lan3090` | `anti_tamper` | `qwen4-35b-a3b` | 2 | 0.729 | +0.807 | 0.000 |
| `data_structures|eigen-live:qwen4-35b-lan3090|local-lan|qwen4-35b-a3b|live-bench:qwen4-35b-lan3090` | `data_structures` | `qwen4-35b-a3b` | 2 | 0.727 | +0.721 | 0.000 |
| `systems|eigen-live:qwen4-35b-lan3090|local-lan|qwen4-35b-a3b|live-bench:qwen4-35b-lan3090` | `systems` | `qwen4-35b-a3b` | 2 | 0.725 | +0.694 | 0.000 |
| `parsing|eigen-live:mimo-v2.6-pro|xiaomi|mimo-v2.6-pro|live-bench:mimo-v2.6-pro` | `parsing` | `mimo-v2.6-pro` | 4 | 0.724 | +0.117 | 0.308 |
| `algorithms|eigen-live:qwen4-35b-lan3090|local-lan|qwen4-35b-a3b|live-bench:qwen4-35b-lan3090` | `algorithms` | `qwen4-35b-a3b` | 2 | 0.722 | +0.694 | 0.000 |
| `systems|eigen-live:mimo-v2.6-pro|xiaomi|mimo-v2.6-pro|live-bench:mimo-v2.6-pro` | `systems` | `mimo-v2.6-pro` | 2 | 0.722 | +0.774 | 0.000 |
| `anti_tamper|eigen-live:mimo-v2.6-pro|xiaomi|mimo-v2.6-pro|live-bench:mimo-v2.6-pro` | `anti_tamper` | `mimo-v2.6-pro` | 2 | 0.720 | +0.898 | 0.000 |
| `data_structures|eigen-live:mimo-v2.6-flash|xiaomi|mimo-v2.6-flash|live-bench:mimo-v2.6-flash` | `data_structures` | `mimo-v2.6-flash` | 2 | 0.717 | +0.557 | 0.000 |
| `data_structures|eigen-live:flint-v1.1-free|openrouter|recursive/flint-v1.1:free|live-bench:flint-v1.1-free` | `data_structures` | `recursive/flint-v1.1:free` | 2 | 0.716 | +0.747 | 0.000 |
| `algorithms|eigen-live:mimo-v2.6-flash|xiaomi|mimo-v2.6-flash|live-bench:mimo-v2.6-flash` | `algorithms` | `mimo-v2.6-flash` | 2 | 0.716 | +0.414 | 0.000 |
| `algorithms|eigen-live:muse-ember-1.1-free|meta|meta/muse-ember-1.1:free|live-bench:muse-ember-1.1-free` | `algorithms` | `meta/muse-ember-1.1:free` | 2 | 0.712 | +0.514 | 0.000 |
| `systems|eigen-live:muse-ember-1.1-free|meta|meta/muse-ember-1.1:free|live-bench:muse-ember-1.1-free` | `systems` | `meta/muse-ember-1.1:free` | 2 | 0.711 | +0.627 | 0.000 |
| `algorithms|eigen-live:flint-v1.1-free|openrouter|recursive/flint-v1.1:free|live-bench:flint-v1.1-free` | `algorithms` | `recursive/flint-v1.1:free` | 2 | 0.709 | +0.555 | 0.083 |
| `algorithms|eigen-live:lfm3-1.7b-free|openrouter|liquid/lfm-3-1.7b:free|live-bench:lfm3-1.7b-free` | `algorithms` | `liquid/lfm-3-1.7b:free` | 2 | 0.708 | +0.425 | 0.083 |
| `data_structures|eigen-live:muse-ember-1.1-free|meta|meta/muse-ember-1.1:free|live-bench:muse-ember-1.1-free` | `data_structures` | `meta/muse-ember-1.1:free` | 2 | 0.704 | +0.194 | 0.083 |
| `systems|eigen-live:mimo-v2.6-flash|xiaomi|mimo-v2.6-flash|live-bench:mimo-v2.6-flash` | `systems` | `mimo-v2.6-flash` | 2 | 0.704 | +1.105 | 0.100 |
| `algorithms|eigen-live:mimo-v2.6-pro|xiaomi|mimo-v2.6-pro|live-bench:mimo-v2.6-pro` | `algorithms` | `mimo-v2.6-pro` | 2 | 0.696 | +0.314 | 0.125 |
| `systems|eigen-live:flint-v1.1-free|openrouter|recursive/flint-v1.1:free|live-bench:flint-v1.1-free` | `systems` | `recursive/flint-v1.1:free` | 2 | 0.696 | +0.736 | 0.167 |
| `anti_tamper|eigen-live:mimo-v2.6-flash|xiaomi|mimo-v2.6-flash|live-bench:mimo-v2.6-flash` | `anti_tamper` | `mimo-v2.6-flash` | 2 | 0.692 | +0.934 | 0.100 |
| `anti_tamper|eigen-live:muse-ember-1.1-free|meta|meta/muse-ember-1.1:free|live-bench:muse-ember-1.1-free` | `anti_tamper` | `meta/muse-ember-1.1:free` | 2 | 0.691 | +1.049 | 0.100 |
| `parsing|eigen-live:qwen4-35b-lan3090|local-lan|qwen4-35b-a3b|live-bench:qwen4-35b-lan3090` | `parsing` | `qwen4-35b-a3b` | 4 | 0.632 | +0.914 | 0.000 |
| `data_structures|eigen-live:lfm3-1.7b-free|openrouter|liquid/lfm-3-1.7b:free|live-bench:lfm3-1.7b-free` | `data_structures` | `liquid/lfm-3-1.7b:free` | 2 | 0.483 | -0.719 | 0.500 |
| `data_structures|eigen-live:mimo-v2.6-pro|xiaomi|mimo-v2.6-pro|live-bench:mimo-v2.6-pro` | `data_structures` | `mimo-v2.6-pro` | 2 | 0.475 | -0.797 | 0.500 |

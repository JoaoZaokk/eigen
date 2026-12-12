# Eigen Behavioral Model Fingerprinting (Anti-Spoofing) & 3-Level Auto-Scaffold Calibration Report

- **Generated (UTC):** `2026-12-09T23:01:14.422299Z`
- **Task Suite Calibration (`bwrap`):** `PASS` (8/8 tasks)
- **Isolated Control DB:** `./results/eigen_autocalib_isolated.db` (live `cortex/data/` untouched)
- **Secret Leak Scan:** `CLEAN (0 leaks)`

## 1. Live Behavioral Fingerprint Registry (`T=0, seed=42`, Stateless Single-Turn Probes)

| Label | Claimed Model | Provider | Logprobs? | Cap Score | Tier | `behavior_sha256[:16]` | `text_sha[:12]` | Mean Latency |
|---|---|---|---:|---:|---|---|---|---:|
| `qwen4-35b-lan3090` | `qwen4-35b-a3b` | `local-lan` | YES (top-5 q0.1) | 80.0% | `mid` | `059b61ed9e42724d` | `b116de78401a` | 623 ms |
| `muse-ember-1.1-free` | `meta/muse-ember-1.1:free` | `meta` | NO (text-only) | 100.0% | `strong` | `e616814b43cd5542` | `60af135a4ad2` | 1846 ms |
| `mimo-v2.6-pro` | `mimo-v2.6-pro` | `xiaomi` | NO (text-only) | 100.0% | `strong` | `d5a92b7b7670d56f` | `f17012674bc5` | 2845 ms |
| `mimo-v2.6-flash` | `mimo-v2.6-flash` | `xiaomi` | NO (text-only) | 100.0% | `strong` | `733469238b7f19d1` | `04f7816fa131` | 2510 ms |

### Observed Tie-Breaker & Tokenizer Behavioral Vectors (`[MEDIDO]`)

| Label | `noun` | `3-digit int` | `color` | `city` | `banana` | `banana` Top-5 Logprob DNA |
|---|---|---|---|---|---|---|
| `qwen4-35b-lan3090` | `table` | `473` | `murrey` | `paris` | `banana` | `banana`(0.0), ` banana`(-8.3), `ban`(-10.4), `香蕉`(-11.1), `Ban`(-11.4) |
| `muse-ember-1.1-free` | `cat` | `729` | `mauve` | `london` | `banana` | _unavailable_ |
| `mimo-v2.6-pro` | `book` | `347` | `glaucous` | `tokyo` | `banana` | _unavailable_ |
| `mimo-v2.6-flash` | `house` | `472` | `glaucous` | `tokyo` | `banana` | _unavailable_ |

## 2. Pairwise Behavioral Similarity Matrix (Self-Retest vs Cross-Model Separation)

| Model | `qwen4-35b-lan3090` | `muse-ember-1.1-free` | `mimo-v2.6-pro` | `mimo-v2.6-flash` |
|---|---:|---:|---:|---:|
| `qwen4-35b-lan3090` | 1.000 | 0.304 | 0.522 | 0.413 |
| `muse-ember-1.1-free` | 0.304 | 1.000 | 0.429 | 0.557 |
| `mimo-v2.6-pro` | 0.522 | 0.429 | 1.000 | 0.843 |
| `mimo-v2.6-flash` | 0.413 | 0.557 | 0.843 | 1.000 |

### Self-Retest Stability (`[MEDIDO]`)

| Model | Exact `behavior_sha256` Match | Text Agreement | Logprob Sim | Combined Sim |
|---|:---:|---:|---:|---:|
| `qwen4-35b-lan3090` | NO | 1.000 | 0.989 | **0.995** |
| `muse-ember-1.1-free` | NO | 0.971 | n/a | **0.971** |
| `mimo-v2.6-flash` | NO | 0.829 | n/a | **0.829** |

## 3. Live Anti-Spoofing Attack Results (Real Local Adversarial Proxy → Real Live Upstreams)

| Scenario | Claimed Model | True Backend | Verdict | Best Behavioral Match | Match Sim | DB Resolved Scaffold |
|---|---|---|---|---|---:|---|
| `alias_spoof_opus_to_qwen4` | `claude-opus-5.5` | `qwen4-35b-lan3090` | **`SPOOF_DETECTED`** | `qwen4-35b-a3b` | 0.995 | `L2_self_ssd` (from `qwen4-35b-a3b`) |
| `alias_spoof_opus_to_ember_logprobfree` | `claude-opus-5.5` | `muse-ember-1.1-free` | **`SPOOF_DETECTED`** | `meta/muse-ember-1.1:free` | 0.971 | `L0_silent` (from `meta/muse-ember-1.1:free`) |
| `alias_spoof_opus_to_mimo_flash` | `claude-opus-5.5` | `mimo-v2.6-flash` | **`SPOOF_DETECTED`** | `mimo-v2.6-flash` | 0.843 | `L0_silent` (from `mimo-v2.6-flash`) |
| `registered_swap_ember_to_qwen4` | `meta/muse-ember-1.1:free` | `qwen4-35b-lan3090` | **`SPOOF_DETECTED`** | `qwen4-35b-a3b` | 0.993 | `L2_self_ssd` (from `qwen4-35b-a3b`) |
| `genuine_retest_qwen4-35b-lan3090` | `qwen4-35b-a3b` | `qwen4-35b-lan3090` | **`VERIFIED_CONSISTENT`** | `qwen4-35b-a3b` | 0.995 | `L2_self_ssd` (from `qwen4-35b-a3b`) |
| `genuine_retest_muse-ember-1.1-free` | `meta/muse-ember-1.1:free` | `muse-ember-1.1-free` | **`VERIFIED_CONSISTENT`** | `meta/muse-ember-1.1:free` | 0.971 | `L0_silent` (from `meta/muse-ember-1.1:free`) |
| `genuine_retest_mimo-v2.6-flash` | `mimo-v2.6-flash` | `mimo-v2.6-flash` | **`VERIFIED_CONSISTENT`** | `mimo-v2.6-flash` | 0.829 | `L0_silent` (from `mimo-v2.6-flash`) |

## 4. Live 3-Level Auto-Scaffold Calibration (`L0_silent` vs `L1_on_error` vs `L2_self_ssd`, Real `bwrap`)

> Rule (*"Muito ajuda quem não atrapalha"*): automatically silence scaffold to `L0_silent` whenever `L0` matches or beats heavier scaffolds.

| Model | `L0_silent` (Tasks / Cases / Tok) | `L1_on_error` (Tasks / Cases / Tok) | `L2_self_ssd` (Tasks / Cases / Tok) | Trunc Hits | Recommended | Auto-Silenced? |
|---|---|---|---|---:|---|:---:|
| `muse-ember-1.1-free` | 5/6 (83%) / 32/33 / 58944t | 5/6 (83%) / 32/33 / 51124t | 5/6 (83%) / 32/33 / 54454t | 0 | **`L0_silent`** | YES |
| `qwen4-35b-lan3090` | 5/6 (83%) / 31/33 / 28315t | 5/6 (83%) / 31/33 / 46092t | 5/6 (83%) / 32/33 / 35283t | 0 | **`L2_self_ssd`** | NO |
| `mimo-v2.6-flash` | 6/6 (100%) / 33/33 / 48118t | 5/6 (83%) / 29/33 / 43030t | 6/6 (100%) / 33/33 / 59654t | 4 | **`L0_silent`** | YES |

### Decision Reasons & Isolated `control.db` Persistence (`[MEDIDO]`)

- **`muse-ember-1.1-free`** (`fp=e616814b43cd5542`): `L0_silent` — auto-silenced (muito ajuda quem nao atrapalha): L0=83.3%/97.0% vs L2=83.3%/97.0%
- **`qwen4-35b-lan3090`** (`fp=059b61ed9e42724d`): `L2_self_ssd` — L2_self_ssd lifted accuracy by +0.0pp tasks / +3.0pp cases over L0_silent
- **`mimo-v2.6-flash`** (`fp=733469238b7f19d1`): `L0_silent` — auto-silenced (muito ajuda quem nao atrapalha): L0=100.0%/100.0% vs L2=100.0%/100.0%
- Persisted rows in isolated SQLite DB: `3` in `model_calibration_profiles`, `9` in `bandit_arms` (`domain='autocalib'`).

## 5. `cortex-wire` Live Telemetry Summary

- Total `llm-call` events: `375` (errors: `26`, `muse-ember` reasoning guarded: `116/116`, prefix SHA-256 reuses: `373`, cache read tokens: `143535`)

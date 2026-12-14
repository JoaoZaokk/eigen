# `Qwen4-35B-A3B` Local (`96 tok/s`) — GPT-6.3 Astra + Cassandra + PLSS on Riemann/NS & Real `Lean 4.36.0` Kernel (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-13T23:08:38.376615+00:00` | **Verifier:** `mpmath` 35-digit + `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` (`#print axioms` locked!)

## 1. Suite A: Riemann Zeta & 2D Navier-Stokes (`4` Tasks, `max_tokens=3072`)

| Regime | **Solved** | Mean Best Score | Total Think Tok |
|---|---:|---:|---:|
| `1_oneshot` | **0/4** | `0.0250` | `8,278` |
| **`2_astra_cassandra_plss`** | **`2/4`** | **`0.6000`** | `15,497` |

## 2. Suite B: Real `Lean 4.36.0` Formal Theorem Proving (`10` Theorems, Zero `sorry`, `#print axioms` Locked)

| Regime | **Formally Proven (`Lean 4` Kernel)** | Mean Score | Total Think Tok |
|---|---:|---:|---:|
| `1_oneshot` | **1/10** | `0.3750` | `22,656` |
| **`2_astra_cassandra_plss`** | **`5/10`** | **`0.7000`** | `37,545` |

### Per-Theorem Lean 4 Breakdown

| Theorem | 1-Shot | **Astra + Cassandra + PLSS** |
|---|---|---|
| `L01_gauss_sum` | `fail (0.05)` | fail (0.60) |
| `L02_sum_odds_sq` | `fail (0.20)` | **PROVEN@rd2** |
| `L03_two_pow_gt` | `fail (0.05)` | fail (0.60) |
| `L04_prod_three_div6` | `fail (0.60)` | fail (0.20) |
| `L05_sq_mod4` | `fail (0.60)` | fail (0.30) |
| `L06_list_rev_invol` | `fail (0.05)` | **PROVEN@rd4** |
| `L07_cantor_theorem` | `PROVEN@rd1` | **PROVEN@rd3** |
| `L08_fib_add_identity` | `fail (0.30)` | **PROVEN@rd5** |
| `L09_pow_sum_geom` | `fail (0.30)` | fail (0.30) |
| `L10_euclid_div_sub` | `fail (0.60)` | **PROVEN@rd1** |

# Cassandra-Gated Activation Steering Falsification Report (`LFM3-1.7B`)

- **Verdict:** **`FALSIFIED`** — Best steering arm (arm2a_modeA_gaps_a003) achieved net +0.0pp (flips=0.0%, clean_regress=0.0%, clean_fp_trig=0.0%) vs Mode C net +4.2pp.
- **Base Weight Immutability:** `base_weights_unchanged = True` (`sha256=b027da453514a10b...`)
- **Task Suite Calibration (`bwrap --unshare-all`):** `24/24` starter FAIL, `24/24` reference PASS
- **Live Passive `Cassandra v2` Separation on Unsteered Tasks:** `AUROC = 0.6641` (`active_thr_risk = 0.3809`, `thr_ent = 0.45` nats)

## Head-to-Head Arm Comparison (`[MEDIDO]` in real `bwrap`)

| Arm | Pass | Pass % | Net Δpp | Fail→Pass Flips | Clean Regress | Clean False-Trig | Mean Tok | Mean Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_unsteered` | 8/24 | 33.3% | +0.0 | 0/16 (0.0%) | 0/8 (0.0%) | 0.0% | 439 | 5.73 |
| `arm1_static_gaps_a006` | 5/24 | 20.8% | -12.5 | 0/16 (0.0%) | 3/8 (37.5%) | 0.0% | 435 | 5.37 |
| `arm2a_modeA_gaps_a003` | 8/24 | 33.3% | +0.0 | 0/16 (0.0%) | 0/8 (0.0%) | 0.0% | 439 | 5.58 |
| `arm2b_modeA_gaps_a006` | 8/24 | 33.3% | +0.0 | 0/16 (0.0%) | 0/8 (0.0%) | 0.0% | 438 | 5.58 |
| `arm2c_modeA_gaps_a010` | 8/24 | 33.3% | +0.0 | 0/16 (0.0%) | 0/8 (0.0%) | 0.0% | 438 | 5.70 |
| `arm2d_modeA_gaps_a006_T04` | 8/24 | 33.3% | +0.0 | 0/16 (0.0%) | 0/8 (0.0%) | 0.0% | 438 | 5.08 |
| `arm3_modeB_grad_nudge_e005` | 8/24 | 33.3% | +0.0 | 0/16 (0.0%) | 0/8 (0.0%) | 0.0% | 439 | 5.16 |
| `arm4_modeC_macro_backtrack` | 9/24 | 37.5% | +4.2 | 1/16 (6.2%) | 0/8 (0.0%) | 0.0% | 520 | 5.99 |

## GAPS Top-15% Neuron Attribution Summary (`results/cassandra_neuron_map.json`)

| Layer | Kept Neurons (15%) | τ (`|AUROC-0.5|`) | Max `|AUROC-0.5|` | Good / Bad Split | cos(raw, GAPS) |
|---|---:|---:|---:|---|---:|
| `L14` | 307/2048 | 0.0467 | 0.1001 | 168 good / 139 bad | 0.7951 |
| `L18` | 307/2048 | 0.0448 | 0.0986 | 159 good / 148 bad | 0.7872 |
| `L22` | 307/2048 | 0.0462 | 0.0943 | 160 good / 147 bad | 0.7231 |

# Math / mpmath / Spectral PDE / Core Lean 4.36.0 Textbook School + 80-Agent Swarm — `/home/joaoz/ai/models/LFM3-1.7B` (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-14T12:25:08.930196+00:00` | **GPU:** `NVIDIA GeForce RTX 3090` | **Unfrozen Full-BF16:** `1728.8M` params
- **Cold-Start Historical Baseline (NO Textbooks, 20-Agent Swarm):** `Riemann/NS = 0/4 (0.0375)`, `Core Lean 4 = 0/6 (0.4200)`
- **Total Swarm Compiled/Kernel Rollouts:** `600` | **Peak Swarm Throughput:** `923.4 tok/s`

## 1. Blind 10-Task Riemann / Navier–Stokes / Core Lean 4 Exam Curve (Closed-Book!)

| Stage | **Riemann/NS (`4`)** | Score | **Core Lean 4 (`6`)** | Score | **TOTAL (`10`)** | Mean Think | Nat Close | Agg tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_Base_SOLO_ExoskeletonOFF` | **0/4** | `0.013` | **0/6** | `0.025` | **0/10** | `1023.8` | `0%` | `775.2` |
| `1_AfterGrade1_SOLO_EXO_OFF` | **0/4** | `0.025` | **0/6** | `0.103` | **0/10** | `1023.6` | `0%` | `792.7` |
| `2_AfterGrade2_SOLO_EXO_OFF` | **0/4** | `0.079` | **0/6** | `0.083` | **0/10** | `922.3` | `10%` | `747.2` |
| `3_AfterGrade3_SOLO_EXO_OFF` | **0/4** | `0.050` | **0/6** | `0.358` | **0/10** | `11.2` | `100%` | `171.7` |
| `4_AfterGrade4_SOLO_EXO_OFF` | **0/4** | `0.037` | **0/6** | `0.350` | **0/10** | `119.8` | `90%` | `171.4` |
| `5_Graduated_80Agent_Swarm_Riemann_Lean4` | **0/4** | `0.226` | **1/6** | `0.667` | **1/10** | `-` | `0%` | `496.2` |

## 2. Per-Grade 72-Agent Textbook Class & Mastery Gate Audit

| Grade | Swarm Self-Solved (`6`) | Teacher Seeds | Rollouts | Agg tok/s | Loss | Closed-Book Mastery (`EXO OFF`) |
|---|---:|---:|---:|---:|---:|---:|
| Grade 1 | **2/6** | `4` | `168` | `823.7` | `0.1114` | **6/6** (`100%`) |
| Grade 2 | **5/6** | `1` | `120` | `397.0` | `0.0416` | **5/6** (`83%`) |
| Grade 3 | **5/6** | `1` | `96` | `604.8` | `0.0197` | **2/6** (`33%`) |
| Grade 4 | **0/6** | `6` | `216` | `280.5` | `0.0081` | **6/6** (`100%`) |

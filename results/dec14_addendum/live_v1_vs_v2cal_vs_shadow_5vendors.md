# Live 5-Vendor Head-to-Head: `Base` vs `Cassandra v1 (11.75M)` vs `Cassandra v2 (29.66M Calibrated)` vs `Shadow Continual Arm C (20% Pai)` (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-14T12:49:34.292359+00:00` | **Universal Platt Calibration:** `2-strike debounce` + Temperature/Bias Scaling from `calibration.json`

## 1. Universal Calibration Parameters (`Flash-Next` Val, `1,800` Windows)

| Critic | Close AUC | Close NLL (`Raw -> Cal`) | Loop AUC | Loop NLL (`Raw -> Cal`) | `T_loop / b_loop` | Non-Loop `p95` (`Raw -> Cal`) | Calibrated `loop_thr` |
|---|---:|---|---:|---|---|---|---:|
| `v1_11.75m` | `0.8754` | `0.6179 -> 0.4301` | `0.8659` | `0.5542 -> 0.3641` | `2.279 / +0.42` | `0.6584 -> 0.6155` | **`0.75`** |
| `v2_29.66m` | `0.9083` | `0.5227 -> 0.3705` | `0.8659` | `0.5702 -> 0.3637` | `2.4411 / +0.37` | `0.6451 -> 0.5974` | **`0.75`** |
| `shadow_armC_20pct` | `0.922` | `0.4798 -> 0.3491` | `0.9081` | `0.4159 -> 0.3363` | `1.7406 / +0.45` | `0.4121 -> 0.5136` | **`0.75`** |

## 2. Live 18-Task 6-Domain Results Across 5 Frontier Models (4 Vendors)

| Model (Vendor) | **Base** | **v1 (`11.75M`)** | **v2 (`29.66M`, Calibrated)** | **Shadow Continual (`Arm C 20%`, Calibrated)** |
|---|---:|---:|---:|---:|
| `qwen4-35b-a3b-gguf` (Alibaba Qwen4) | `4/18` (`2465t`) | **`10/18`** (`836t`) | **`7/18`** (`1145t`, nc `100%`) | **`5/18`** (`706t`, nc `100%`) |
| `gemma4-26b-gguf` (Google Gemma4) | `3/18` (`3489t`) | **`10/18`** (`974t`) | **`6/18`** (`1572t`, nc `100%`) | **`8/18`** (`899t`, nc `100%`) |
| `minicpm5-15b-gguf` (OpenBMB MiniCPM5) | `5/18` (`3823t`) | **`7/18`** (`996t`) | **`5/18`** (`1638t`, nc `100%`) | **`6/18`** (`1039t`, nc `100%`) |
| `qwen3.8-27b-gguf` (Alibaba Qwen3.8) | `4/18` (`3777t`) | **`8/18`** (`881t`) | **`7/18`** (`1278t`, nc `100%`) | **`7/18`** (`1047t`, nc `100%`) |
| `nemotron-cascade-2-30b-gguf` (NVIDIA Nemotron) | `8/18` (`2911t`) | **`8/18`** (`934t`) | **`7/18`** (`1537t`, nc `100%`) | **`7/18`** (`949t`, nc `100%`) |
| **TOTAL (5 models, `90` tasks)** | **`24/90` (26.7%)** | **`43/90` (47.8%)** | **`32/90` (35.6%)** | **`33/90` (36.7%)** |

# Technical Addendum (December 14, 2026) — Multi-Vendor Anti-Overthinking, Downward Critic Transfer, Continual Shadow Learning & Exploratory Pilots

All numbers below are **`[MEDIDO]`** (deterministically executed with real compilers, `mpmath` numerical checks, and the `Lean 4.36.0` kernel; `0` LLM-as-a-judge scores). **Binary pass rates (`k/N`) are reported first everywhere.** Results are explicitly separated into **Tier 1 (Larger-N / Multi-Seed Empirical Findings)** and **Tier 2 (Small-N Exploratory Pilots)** so sample-size limits, variance, and open controls remain transparent.

---

## Tier 1 — Larger-N & Multi-Seed Empirical Findings

### 1. Plug-and-Play Anti-Overthinking Across 8 Reasoning GGUFs (4 Vendors, 15B–74B, `N = 144`)

Attaching the frozen `12M` `FlashNext-Cassandra-Close` critic with **0% weight edits** across 8 reasoning GGUFs (`Qwen4-35B-A3B`, `Gemma4-26B`, `Qwen3.8-27B`, `Qwen3.6-35B`, `MiniCPM5-15B`, `Nemotron-Cascade-2-30B`, `Nemotron-Bolt-74B`, `Nemotron-Bolt-Lilicorr`) on an 18-task 6-domain suite (`Python`, `C`, `Rust`, `x86-64 RE`, `3D Geometry`, `Concise`):

- **Aggregate Binary Pass Rate (`N = 144`):** **`34/144 (23.6%) → 62/144 (43.1%)`** (`+19.4 pp` / `+82.4%` relative), with **-73.8% thinking tokens** (`3,529 → 926`) and Natural Close `33% → 100%`.
- **Measured Net Wall-Clock Speedup (Thinking Phase):** Decoding throughput stayed nearly unchanged or rose (`Qwen4: 93.0 → 96.0 tok/s`, `Qwen3.6: 111.5 → 129.4 tok/s`, `Nemotron-Bolt: 69.5 → 74.8 tok/s`, `Gemma4: 119.0 → 104.4 tok/s`, `MiniCPM5: 166.7 → 128.2 tok/s`), yielding **`~2.9×–4.9×` net wall-clock reduction** alongside higher accuracy.
- **Per-Model Breakdown & Run-to-Run Variance Disclosure:** `Gemma4-26B` (`3/18 → 10/18`), `Qwen4-35B-A3B` (`4/18 → 10/18` in the 8-GGUF sweep; `4/18 → 7/18` in a separate `v1 vs v2` head-to-head run on the same 18 tasks — illustrating **`±3`-task (`16.7 pp`) single-seed variance** on `N=18`), `Qwen3.8-27B` (`4/18 → 8/18`), `Nemotron-Bolt-74B` (`3/18 → 7/18`), `Qwen3.6-35B` (`2/18 → 6/18`), `MiniCPM5-15B` (`5/18 → 7/18`), `Nemotron-Bolt-Lilicorr` (`5/18 → 6/18`), `Nemotron-Cascade-2-30B` (`8/18 → 8/18`, `-67.9%` think).

![8 Frontier GGUFs Before vs Live Cassandra-Close](paper/figures/dec14_addendum/fig1_gguf_8x_cassandra_close.png)

### 2. 3-Seed Cross-Modal JEPA Ablation (`37.2M` Matched Capacity) & Negative SFT Control

- **Cross-Modal Asymmetry (`3` seeds, exact `37.2M` capacity controls):** `Vision/Video → Text` improved validation metrics in `3/3` seeds (`-25.63` Val PPL, `+1.08 pp` Close AUROC, non-overlapping seed bands), whereas `Text → Vision` trailed pure visual capacity (`VisionOnly-37M lr=1e-4` achieved **`0.9471 ± 0.0046`** temporal flicker AUROC on `Nano Banana 3` / `Gemini Omni 1.2` video clips).
- **Honest Negative Result — Pure SFT/OPD (`Qwen3.5-4B` & `LFM3-1.7B` on H100):** Training on `Qwen3.8-Flash-Next` traces (`Heavy r=64 122M` or `Full-BF16`) substantially lowered Val NLL (`1.135 → 0.665` on `Qwen3.5-4B`) but **did not cure overthinking** (`Qwen3.5-4B`: `1/18 → 2/18`, `Nat Close 11% → 17%`; `LFM3-1.7B` degraded from **`3/18 → 0/18`**). By contrast, freezing weights and attaching `12M` Cassandra to unmodified `Qwen3.5-4B` reached `3/18` (`Nat Close 72%`).

![3-Seed Cross-Modal JEPA Asymmetry](paper/figures/dec14_addendum/fig3_crossmodal_jepa_asymmetry.png)

![Cassandra Data Scaling & 2x2 Orthogonality](paper/figures/dec14_addendum/fig5_orthogonality_and_scaling.png)

### 3. Continual Shadow Dry-Run (5 Vendors) & Live 5-Vendor Head-to-Head (`N = 90` Tasks/Arm, `360` Runs)

- **Silent Calibration Drift vs. Father Replay:** Continually updating Cassandra on traces from 5 foreign vendors (`LiquidAI → Alibaba → OpenBMB → Google → NVIDIA`) + `Lean 4` with **`0%` father replay (`Arm A`)** lifted cross-model Close AUROC (`0.4377 → 0.7539`), **but silently degraded father Early FPR (`25.3% → 45.9%`)**. Mixing **`5%–20%` father replay (`Arm B / Arm C`)** prevented forgetting and improved the father itself; at final Stage 5, `Arm C (20%)` outperformed `Arm B (5%)` across all metrics (`Father Close AUC 0.8988 vs 0.8952`, `Early FPR 0.1538 vs 0.1712`, `Cross-Model AUC 0.7400 vs 0.6953`, `Lean 4 AUC 0.5674 vs 0.4684`). On the `1,800`-window Platt calibration set, `Arm C` achieved the highest father AUROC (`Close 0.9220`, `Loop 0.9081`, NLL `0.3491 / 0.3363`).
- **Live 5-Vendor Head-to-Head (`90` tasks/arm, `360` runs total):**
  - `Base (No Critic)`: **`24/90 (26.7%)`**, `3,293` mean think tok
  - `v2 (29.66M, Platt Calibrated, 2-strike)`: **`32/90 (35.6%)`**, `1,434` think tok, `100%` NC
  - `Shadow Arm C (20% Father, Platt Calibrated, 2-strike)`: **`33/90 (36.7%)`**, `928` think tok (`-35%` vs `v2_cal`), `100%` NC
  - `v1 (11.75M, original 1-strike policy)`: **`43/90 (47.8%)`**, `924` think tok, `100%` NC
  - **Key Takeaway:** Higher offline AUROC (`v2`/`Shadow`) did **not** automatically beat `v1` live because `v1` used immediate `1-strike` intervention while `v2`/`Shadow` used `2-strike` debouncing — confirming that *detection accuracy ≠ intervention policy*. Equal-policy and large-N (`HumanEval`/`MATH-500`) multi-seed benchmarks are in progress.

![Shadow Continual Cassandra Gain vs Father Forgetting](paper/figures/dec14_addendum/fig6_shadow_continual_father_forgetting.png)

![Live 5-Vendor Head-to-Head](paper/figures/dec14_addendum/fig7_live_5vendors_v1_v2cal_shadow.png)

### 4. Engineering Benchmark: `512K × 20-Agent` NVMe Swap vs. `8K–32K` Synthetic NIAH Recall

These are **two separate measurements** and must not be conflated:
- **Systems / Memory Footprint (`512K × 20 agents` on RTX 3090 + real NVMe `/dev/nvme1n1p2`):** `LFM3-1.7B` `PLSS Q8` KV blob = `174.8 MiB/agent` (`35.2×` smaller than `BF16`), real cold NVMe→VRAM swap = `41.88 ms/turn` (`6.34 GB/s` cold read, SHA-256 `3/3` bit-exact). Architectural projection for `Qwen3.8-Flash-Next` at `1M` context (`PLSS Q4`): `423.1 MiB/agent` (derived from GGUF layer layout, not end-to-end 1M reasoning).
- **Synthetic Multi-Turn State-Tracking / NIAH Recall (`8K / 16K / 32K`, `N = 12` tasks, `LFM3-1.7B`):** `dense_full = 11/12`, `sliding_window_4k = 1/12`, `plss_trace_k1024 = 11/12` (`94.13%` sparsity), `plss_anchor_trace_cassandra = 12/12` (`4` escalations). This validates synthetic retrieval up to `32K`, **not** complex reasoning at `512K`.

---

## Tier 2 — Small-N Exploratory Pilots (Require Larger-N / Multi-Seed Confirmation)

### 5. Downward Critic Transfer Sweep (`14` Models, `5× → 760×`, `N = 18`/model)

Single-seed sweep transferring the `380B`-teacher `12M` critic downward (`74B → 0.5B`) showed positive deltas on `74B → 3B` (`+1` to `+7` of `18` tasks), break-even accuracy with `-34%` think tokens at `1.7B` (`Qwen3-1.7B: 3/18 → 3/18`, `LFM3-1.7B: 2/18 → 2/18`), a `-1`-task dip at `0.6B` (`3/18 → 2/18`), and `0/18` false alarms on non-thinking `0.5B`. Because single-model deltas of `±1` task on `N=18` lie within sampling noise, multi-seed / larger-N replication is required before claiming formal scaling laws.

![SDT 14-Model Sweep](paper/figures/dec14_addendum/fig2_sdt_14model_scaling_law.png)

### 6. Exploratory Pilot: Cloud `Full-BF16` Persistent Training & Exoskeleton-OFF Graduation (`3` Architectures, `N = 8` Recall / `N = 6` Code)

Training small models (`100% Full-BF16` + 50/50 replay) with Cassandra guidance and then **unplugging Cassandra (`EXO OFF`)** showed a consistent directional pattern across 3 architectures (`LFM3-1.7B`, `Nanbeige4.3-3B`, `Qwen3.5-4B`):

| Model (`Full-BF16`) | Recall (`N=8`) `Base → EXO OFF` | Unseen Code (`N=6`) `Base → EXO OFF → +Cass` | Think Tok (`SOLO`) | Nat Close (`SOLO`) | `Eff-Rank (L50)` | Self-Probe AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **`LFM3-1.7B`** | `4/8 → 7/8` | `1/6 → 3/6 → 2/6` | `835 → 513` (`-39%`) | `43% → 71%` | `156 → 135` | `0.74 → 0.60` |
| **`Nanbeige4.3-3B`** | `8/8 → 8/8` | `2/6 → 3/6 → 4/6` | `711 → 485` (`-32%`) | `57% → 79%` | `22 → 12` | `0.53 → 0.64` |
| **`Qwen3.5-4B`** | `5/8 → 7/8` | `3/6 → 4/6 → 1/6` | `721 → 293` (`-59%`) | `50% → 93%` | `159 → 138` | `0.53 → 0.60` |

**Training-Wheels Hypothesis (Distillation, Not Self-Awareness):** Re-attaching the external guard after training *degraded* code on the two models that internalized higher closing discipline (`Qwen3.5-4B: 4/6 → 1/6`, `LFM3-1.7B: 3/6 → 2/6`), while still helping verbose `Nanbeige4.3-3B` (`3/6 → 4/6`). **Caveat:** `N=6` code tasks (1–2 task deltas) and `Eff-Rank` alone cannot prove broad generalization or causal internal circuits; larger-N (`N >= 100`), 3-seed, and causal activation-patching verification are underway.

![3-Model Full-BF16 Graduation Pilot](paper/figures/dec14_addendum/fig8_cloud_fullft_graduation_exoskeleton_off.png)

### 7. Exploratory Pilots: Numerical Math/PDE, Core `Lean 4.36.0`, Legal Corpus Audit & Progressive Textbook Schools

- **Numerical Evaluation (Li's Criterion / 2D Taylor-Green Navier–Stokes) & Core `Lean 4.36.0` (NOT Millennium Proofs):**
  - `Qwen4-35B-A3B` (`Astra + Cassandra + PLSS`): **`0/4 → 2/4`** binary on numerical tasks (`RH02` numerical Cauchy evaluation of $\lambda_1..\lambda_5$; `NS01` 2D Taylor-Green pseudo-spectral FFT+RK4, `err = 1.998e-15`), and **`1/10 → 5/10`** binary on Core `Lean 4.36.0` (`0` sorry). `Qwen3.5-4B`: **`0/4 → 1/4`** (`RH02`).
  - `LFM3-1.7B` cold-start (6-round Astra + 20-agent swarm, no textbooks): **`0/4`** binary numerical (`score 0.0375`), **`0/6`** binary Core `Lean 4.36.0` (`score 0.4200`).
- **Brazilian Legislative Corpus Audit (`3,305` Official Articles `1824–1988`) & `Lean 4.36.0` Tactic Benchmark:**
  - The primary practical artifact is the **deterministic corpus audit** across `CF/88`, `DF`, `SP`, `RJ`, `PR`, historical constitutions (`1824–1967`), and `CDC`, which surfaced real outdated state norms and concrete statutory bugs (notably **`CE/PR Art. 45, § 15`** citing non-existent `CF/88 Art. 44, § 9º`).
  - The `12`-task Lean 4 suite (`MiniCPM5 0/12`, `Gemma4 2/12`, `Nemotron 4/12`, `Qwen4 8/12 → 11/12`) supplied **pre-formalized preludes**; it therefore measures *multi-vendor Lean 4 tactic synthesis*, not end-to-end legal autoformalization from raw text (a zero-prelude autoformalization pipeline is next).
- **Progressive Textbook School Pilots on `LFM3-1.7B` (Single RTX 3090, `0.00 CU`):**
  - **4-Tier Math/Olympiad Ladder (`Full-BF16`, `N=12`):** **`5/12 (41.7%, 0/3 Lean 4) → 11/12 (91.7%, 2/3 Lean 4)`** (small sample, `N=12`).
  - **Math/PDE/Core Lean 4 School (`824` rollouts):** Binary exam remained **`0/4`** on numerical Riemann/NS (`score 0.013 → 0.226`) and rose **`0/6 → 1/6`** on Core `Lean 4.36.0` (`L02_sum_odds_sq`, `score 0.025 → 0.667`). *Leakage audit disclosure:* Grade 3 exercise `M3_01_sum_double` shares the same 4-line induction/omega tactic template as `L02_sum_odds_sq`, and Grade 4 textbook included helper patterns overlapping `L06–L08`.
  - **5-Language Systems School (`Python, C ASan/UBSan, C++20 ASan/UBSan, C# .NET, Rust`, `N=15` real-compiler tasks):**
    - `0_Base_SOLO`: **`0/15 (0.0%)`**
    - `0b_Base + Cassandra`: **`2/15 (13.3%)`** (`C++ 1/3`, `Rust 1/3`)
    - `4_AfterGrade4_SOLO (EXO OFF)`: **`0/15 (0.0%)`** (`NC 0% → 33%`)
    - `5_Graduated + 80-Agent Swarm`: **`9/15 (60.0%)`** (`Python 3/3`, `C ASan 2/3`, `C++20 ASan 2/3`, `C# 1/3`, `Rust 1/3`).
    - *Methodological disclosure:* `10/15` exam tasks test cross-language transfer of algorithms seen in a different language during Grades 1–4 (`5/15`, including `Python 3/3`, are fully novel algorithms), and the `Base + 80-Agent Swarm (no school)` control is being run to isolate school gain vs. `pass@80`.

![Astra Numerical, Lean 4.36.0 & Legal Audit Pilots](paper/figures/dec14_addendum/fig4_astra_riemann_lean4_lexical.png)

![Progressive Textbook School Pilots](paper/figures/dec14_addendum/fig9_progressive_textbook_schools.png)

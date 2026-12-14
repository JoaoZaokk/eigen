# Technical Addendum (December 14, 2026) — Multi-Vendor Anti-Overthinking, SDT Scaling Laws, Continual Shadow Learning, Full-BF16 Exoskeleton-OFF Graduation & Progressive Textbook Schools

All numbers below are strictly **`[MEDIDO]`** (deterministically executed and verified with real compilers, `mpmath` ground truth, and the real `Lean 4.36.0` logical kernel; `0` LLM-as-a-judge scores; negative/boundary findings reported transparently alongside positive gains).

---

## 1. Live Plug-and-Play Anti-Overthinking Across 8 Frontier GGUFs (4 Vendors, 15B–74B)

Attaching the lightweight `12M` `FlashNext-Cassandra-Close` critic with **0% weight edits** to 8 frontier reasoning GGUFs (`Qwen4-35B-A3B`, `Gemma4-26B`, `Qwen3.8-27B`, `Qwen3.6-35B`, `MiniCPM5-15B`, `Nemotron-Cascade-2-30B`, `Nemotron-Bolt-74B`, `Nemotron-Bolt-Lilicorr`) on an 18-task 6-domain suite (`Python`, `C`, `Rust`, `x86-64 RE`, `3D Geometry`, `Concise`):

- **Aggregate Pass Rate:** **`34/144 (23.6%) → 62/144 (43.1%)`** (**`+82.4%` relative**), **-73.8% thinking tokens** (`3,529 → 926`), **Natural Close `33% → 100%`** across all 8 models.
- Top single-model jumps: **`Gemma4-26B`: `3/18 → 10/18` (`+38.9 pp`)**, **`Qwen4-35B-A3B`: `4/18 → 10/18` (`+33.3 pp`)**, **`Qwen3.8-27B`: `4/18 → 8/18`**, **`Nemotron-Bolt-74B`: `3/18 → 7/18`**.

![8 Frontier GGUFs Before vs Live Cassandra-Close](paper/figures/dec14_addendum/fig1_gguf_8x_cassandra_close.png)

---

## 2. Superset Downward Transfer (`SDT`) Phase-Transition Law (14 Models, `5× → 760×`)

Transferring a single `380B`-teacher critic (`12M` params) downward across 14 target models spanning `74B → 0.5B` reveals 4 distinct physical regimes:
1. **Super-Transfer Zone (`5×–127×`, `74B → 3B`):** `+5.6` to `+38.9 pp` pass-rate gain (`Qwen3.5-4B: 0/18 → 3/18`, `Nanbeige4.3-3B: 3/18 → 4/18`).
2. **Exact Break-Even Plateau (`224×`, `1.7B`):** `Qwen3-1.7B` (`3/18 → 3/18`) and `LFM3-1.7B` (`2/18 → 2/18`) preserve accuracy while cutting `-34%` thinking tokens.
3. **Capacity Cliff (`633×`, `0.6B`):** `Qwen3-0.6B` degrades (`3/18 → 2/18`, `-5.6 pp`).
4. **Zero-FPR Guard (`760×`, `0.5B`):** Non-thinking `Qwen2.5-0.5B` triggers `0/18` false alarms (`0%` FPR).

![SDT 14-Model Scaling Law](paper/figures/dec14_addendum/fig2_sdt_14model_scaling_law.png)

---

## 3. 3-Seed Cross-Modal JEPA Ablation & 2×2 Orthogonality (`Heavy r=64` vs `Cassandra`)

- **Asymmetric Cross-Modal Law (`3` seeds, exact `37.2M` capacity controls):** `Vision/Video → Text` consistently helps (`-25.63` Val PPL, `+1.08 pp` Close AUROC, `3/3` seeds), whereas `Text → Vision` loses to pure visual capacity (`VisionOnly-37M lr=1e-4` reaches **`0.9471 ± 0.0046`** temporal flicker detection on live `Nano Banana 3` / `Gemini Omni 1.2` video).
- **2×2 Orthogonality (`Qwen3.5-4B` on H100):** Pure OPD/SFT (`Heavy r=64 122M` or `Full-BF16 4.2B`) reduces Val NLL (`1.135 → 0.665`) but fails to cure overthinking (`1/18 → 2/18`, `Nat Close 11% → 17%`), whereas plugging frozen `12M` Cassandra onto the unmodified base model yields **`3/18 (3×, Nat Close 72%)`**.

![3-Seed Cross-Modal JEPA Asymmetry](paper/figures/dec14_addendum/fig3_crossmodal_jepa_asymmetry.png)

![Cassandra Data Scaling & 2x2 Orthogonality](paper/figures/dec14_addendum/fig5_orthogonality_and_scaling.png)

---

## 4. Continual Shadow Dry-Run Across 5 Vendors & Universal Platt Calibration (`90` Live Tasks/Arm)

- **Silent Calibration Forgetting vs Backward Positive Transfer:** Updating Cassandra sequentially on traces from 5 foreign vendors (`LiquidAI → Alibaba → OpenBMB → Google → NVIDIA`) + `Lean 4` with **`0%` father replay (`Arm A`)** boosts cross-model Close AUROC **`+31.6 pp`** (`0.4377 → 0.7539`), **but silently nearly doubles father Early FPR (`25.3% → 45.9%`)**. Mixing just **`5%–20%` father replay (`Arm B / Arm C`)** triggers **backward positive transfer onto the father itself**: `Shadow Arm C (20% Pai)` beats **both** `v1 (11.75M)` and `v2 (29.66M)` on the father (`Close AUC = 0.9220`, `Loop AUC = 0.9081`, lowest NLL `0.3491 / 0.3363`) while halving Early FPR (`25.3% → 13.4%–15.4%`).
- **Live 5-Vendor Head-to-Head (`90` tasks/arm, `360` live runs):**
  - `Base (No Critic)`: `24/90 (26.7%)`, `3,293` think tok
  - `v2 (29.66M, Platt Calibrated, 2-strike)`: `32/90 (35.6%)`, `1,434` think tok, `100%` NC
  - `Shadow Arm C (20% Pai, Platt Calibrated, 2-strike)`: **`33/90 (36.7%)`**, **`928` think tok (`-35%` vs `v2_cal`!)**, `100%` NC (beats `v2_cal` on `Gemma4 8/18 vs 6/18` and `MiniCPM5 6/18 vs 5/18`)
  - `v1 (11.75M, 1-strike policy)`: **`43/90 (47.8%)`**, `924` think tok, `100%` NC — demonstrating that runtime trigger latency (`1-strike` vs `2-strike`) matters as much as offline AUROC.

![Shadow Continual Cassandra Gain vs Father Forgetting](paper/figures/dec14_addendum/fig6_shadow_continual_father_forgetting.png)

![Live 5-Vendor Head-to-Head](paper/figures/dec14_addendum/fig7_live_5vendors_v1_v2cal_shadow.png)

---

## 5. Cloud 96 GB Blackwell `100% Full-BF16` Persistent Training: Internal X-Ray & Exoskeleton-OFF Graduation (`3/3` Architectures!)

Training small models (`100% Full-BF16` + 50/50 clean replay) inside a persistent Cassandra-guided loop and then **unplugging Cassandra & PLSS completely (`0%` Exoskeleton)** replicated cleanly across **3 independent architectures** (`LiquidAI/LFM3-1.7B` Hybrid Conv/SWA, `Nanbeige/Nanbeige4.3-3B` Verbose Dense, `Qwen/Qwen3.5-4B` Gated DeltaNet):

| Model (`Full-BF16`) | Auto-Recall (`Std Ctx 8`) `Base → EXO OFF` | Unseen Code/PDE (`6`) `Base → EXO OFF → +Cass` | Think Tok (`SOLO`) | Nat Close (`SOLO`) | `Eff-Rank (L50)` | Self-Probe AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **`LFM3-1.7B`** (`1.73B`) | `4/8 → 7/8` (`+37.5 pp`) | **`1/6 → 3/6 (3×)`** → `2/6` | `835 → 513` (`-39%`) | `43% → 71%` | `156 → 135` (`-13%`) | `0.74 → 0.60` |
| **`Nanbeige4.3-3B`** (`4.17B`) | `8/8 → 8/8` (`100%`) | `2/6 → 3/6` → **`4/6 (2×)`** | `711 → 485` (`-32%`) | `57% → 79%` | `22 → 12` (`-47%`) | **`0.53 → 0.64`** (`+11.2 pp`) |
| **`Qwen3.5-4B`** (`4.21B`) | `5/8 → 7/8` (`+25.0 pp`) | **`3/6 → 4/6`** → `1/6` | `721 → 293` (`-59%`) | **`50% → 93%`** (`+43 pp`) | `159 → 138` (`-13%`) | **`0.53 → 0.60`** (`+7.7 pp`) |

**The Exoskeleton Graduation Law ("Training-Wheels Effect"):** Once a model internalizes natural closing (`NC >= 90%`, `Qwen3.5-4B` & `LFM3-1.7B`), re-attaching the external guard *degrades* code completion (`4/6 → 1/6`, `3/6 → 2/6`), whereas on still-verbose models (`Nanbeige4.3-3B`, `NC = 79%`) re-attaching the guard rescues `EXAM02` (`err = 0.000e+00`, `3/6 → 4/6`). This directly validates transitioning `Eigen AutoCalib` to `L0_silent` upon graduation.

![3-Model Full-BF16 Graduation Exoskeleton-OFF](paper/figures/dec14_addendum/fig8_cloud_fullft_graduation_exoskeleton_off.png)

---

## 6. Astra Persistent Reasoning, `Cassandra-Lexical` (`Lean 4.36.0`) & Progressive Textbook Schools (80-Agent Swarms)

- **Frontier Persistent `Astra + Cassandra + PLSS`:** `Qwen4-35B-A3B` climbs from `0/4 → 2/4` on Riemann/Navier–Stokes (`NS01 err = 1.998e-15`), `1/10 → 5/10` on Core `Lean 4.36.0`, and **`8/12 → 11/12` (`91.7%`; `12/12` combined with `LFM3-VL-2B`)** on 12 real Brazilian federal/state/historical constitutional contradictions (`3,305` official articles `1824–1988`) verified in `Lean 4.36.0` (`0` sorry, `0` extra axioms).
- **Progressive Textbook Schools + 80-Agent Real-Compiler Swarms on `LFM3-1.7B` (Single RTX 3090, `0.00` Cloud Units):**
  - **4-Tier Olympiad Ladder (`Full-BF16`):** **`5/12 (41.7%, 0/3 Lean 4) → 11/12 (91.7%, 2/3 Lean 4)`**.
  - **Math / `mpmath` / Spectral PDE / Core `Lean 4.36.0` School (`824` rollouts, peak `923.4 tok/s`):** Cold-start `LFM3-1.7B` without textbooks scored `0/4` Riemann/NS (`0.0375`) and `0/6` Core Lean 4 (`0.4200`) even with a 20-agent swarm; after 4 disjoint Textbook Grades + 80-Agent Swarm, it **broke zero in Core `Lean 4.36.0`** (`L02_sum_odds_sq` formally proven, `0` sorry; Lean 4 score **`26.7×` `0.025 → 0.667`**, Riemann/NS score **`18×` `0.013 → 0.226`**).
  - **5-Language Systems School (`Python, C ASan/UBSan, C++20 ASan/UBSan, C#, Rust` — `776` compiled rollouts, peak `1,019.3 tok/s`):** On 15 strictly unseen blind exam tasks across all 5 real compilers, `LFM3-1.7B` jumped from **`0/15 (0.0%)` Base SOLO → `2/15 (13.3%)` Base+Cassandra → `9/15 (60.0%, 4.5×!)` Graduated + 80-Agent Swarm** (`Python 3/3`, `C ASan 2/3`, `C++20 ASan 2/3`, `C# 1/3`, `Rust 1/3`)!

![Astra Persistent, Lean 4.36.0, Cassandra-Lexical & LFM3 Olympiad](paper/figures/dec14_addendum/fig4_astra_riemann_lean4_lexical.png)

![Progressive Textbook Schools 5-Lang & Math/Lean4](paper/figures/dec14_addendum/fig9_progressive_textbook_schools.png)

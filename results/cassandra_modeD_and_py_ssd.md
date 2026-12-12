# Mission `#127` (GPU 0): Cassandra Mode D ("Tapa na Nuca") + Python SSD Cache Transfer (`[MEDIDO]`)

- **Timestamp (UTC):** `2026-12-09T20:37:22.832660+00:00` | **GPU:** `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=0`)
- **Granular `bwrap --unshare-all` Calibration:** `24/24` (`ok=True`), base weights unchanged=`True`

## Part 1 — Cassandra Mode D ("Tapa na Nuca") vs Mode C vs Selective Bo2 vs Blind Bo2 (`LFM3-1.7B`, 24 Tasks)
- **Cassandra v2 Gate:** `thr_risk=0.3809`, `thr_ent=0.45` nats (`5/16` fail triggered, `0/8` clean FP)

| Arm | Full PASS | Net Δpp | Syntax OK | Case Pass % (Micro / Mean) | Gradient (`0 / ≤.5 / <.9 / <.99 / 1.0`) | Clean Reg | Mean Tok | Rel Cost | Wall (s) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `arm0_bare` | 8/24 (33.3%) | +0.0 | 79.2% | 52.5% / 50.7% | `10 / 1 / 5 / 0 / 8` | 0/8 | 439 | 1.00× | 140.2 |
| `arm5a_modeD_tapa_nuca` | 8/24 (33.3%) | +0.0 | 83.3% | 54.7% / 50.7% | `10 / 1 / 5 / 0 / 8` | 0/8 | 492 | 1.12× | 153.4 |
| `arm4_modeC_backtrack` | 9/24 (37.5%) | +4.2 | 75.0% | 54.5% / 51.8% | `10 / 1 / 4 / 0 / 9` | 0/8 | 520 | 1.18× | 160.6 |
| `arm5b_modeD_tapa_plus_C` | 9/24 (37.5%) | +4.2 | 83.3% | 57.6% / 54.9% | `9 / 1 / 5 / 0 / 9` | 0/8 | 596 | 1.36× | 180.8 |
| `arm5c_selective_bo2` | 8/24 (33.3%) | +0.0 | 83.3% | 54.5% / 52.4% | `9 / 2 / 5 / 0 / 8` | 0/8 | 540 | 1.23× | 168.1 |
| `arm5d_blind_bo2` | 8/24 (33.3%) | +0.0 | 95.8% | 61.5% / 60.7% | `3 / 7 / 6 / 0 / 8` | 0/8 | 906 | 2.07× | 272.9 |

## Part 2 — Python BEFORE vs AFTER SSD Cache (`8` Train `T01..T08` → `16` Strictly Held-Out `T09..T24`, `0.0 MiB` Extra VRAM)
- **Big-to-Small Card Source:** `deterministic_train8_distilled` (`948` chars, `zero_heldout_leakage=True`)

| Model & Condition | SSD KB | Held-Out PASS | Syntax OK | Case Pass % (Micro / Mean) | Gradient (`0 / ≤.5 / <.9 / <.99 / 1.0`) | Trunc | Mean Tok | Wall (s) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **LFM3-1.7B** — Bare (0 SSD) | 0.00 | 5/16 (31.2%) | 68.8% | 46.9% / 48.2% | `7 / 1 / 3 / 0 / 5` | 9/16 | 445 | 93.6 |
| **LFM3-1.7B** — + Self-SSD (T01..T08) | 15.11 | 4/16 (25.0%) | 100.0% | 62.5% / 62.6% | `1 / 5 / 6 / 0 / 4` | 0/16 | 195 | 36.3 |
| **LFM3-1.7B** — + Big-to-Small SSD | 15.11 | 5/16 (31.2%) | 93.8% | 57.8% / 55.5% | `3 / 5 / 3 / 0 / 5` | 3/16 | 407 | 72.4 |
| **Stock LFM3-VL-2B** — Bare (0 SSD) | 0.00 | 1/16 (6.2%) | 93.8% | 41.7% / 39.1% | `4 / 8 / 3 / 0 / 1` | 2/16 | 205 | 42.0 |
| **Stock LFM3-VL-2B** — + Self-SSD (T01..T08) | 14.62 | 2/16 (12.5%) | 100.0% | 45.0% / 43.4% | `4 / 6 / 4 / 0 / 2` | 0/16 | 149 | 31.0 |
| **Stock LFM3-VL-2B** — + Big-to-Small SSD | 14.62 | 1/16 (6.2%) | 87.5% | 26.7% / 23.2% | `9 / 4 / 2 / 0 / 1` | 3/16 | 314 | 57.9 |

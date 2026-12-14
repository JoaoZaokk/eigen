# Cloud Full-BF16 Persistent Training + Internal Latent X-Ray + Exoskeleton-Off Graduation — `Nanbeige/Nanbeige4.3-3B` (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-14T11:51:20.936198+00:00` | **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` | **Unfrozen Full-BF16:** `4169.8M` params
- **Phase 1 Forge Solved:** `2/4` | **Phase 2 Loss:** `0.5896` | **Weight Shift (`early / mid / late`):** `{'early_layers_rel_shift': 0.000765, 'mid_layers_rel_shift': 0.000905, 'late_layers_rel_shift': 0.001009, 'max_rel_shift': 0.002059}`

| Stage | **Auto-Recall (Std Ctx `8`)** | **Unseen Code/Math (`6`)** | Mean Think | Natural Close | **Eff-Rank (`L100`)** | **Loop-Cos** | **Self-Probe AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0_Base_SOLO_NoCassandra` | **8/8** | **2/6** (`0.33`) | `711` | **`57%`** | **`46.94`** | `0.9706` | **`0.5306`** |
| `1_Base_WithCassandraGuard` | **8/8** | **3/6** (`0.50`) | `575` | **`100%`** | **`46.89`** | `0.9711` | **`0.5561`** |
| `2_Graduated_FullFT_SOLO_ExoskeletonOFF` | **8/8** | **3/6** (`0.50`) | `485` | **`79%`** | **`49.18`** | `0.9728` | **`0.6429`** |
| `3_Graduated_FullFT_WithCassandraReattached` | **8/8** | **4/6** (`0.67`) | `409` | **`100%`** | **`48.6`** | `0.9682` | **`0.5918`** |

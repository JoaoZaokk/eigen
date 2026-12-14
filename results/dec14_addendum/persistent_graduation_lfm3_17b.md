# Cloud Full-BF16 Persistent Training + Internal Latent X-Ray + Exoskeleton-Off Graduation — `LiquidAI/LFM3-1.7B` (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-14T11:29:58.198917+00:00` | **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` | **Unfrozen Full-BF16:** `1728.8M` params
- **Phase 1 Forge Solved:** `1/4` | **Phase 2 Loss:** `0.6306` | **Weight Shift (`early / mid / late`):** `{'early_layers_rel_shift': 0.001369, 'mid_layers_rel_shift': 0.001585, 'late_layers_rel_shift': 0.001744, 'max_rel_shift': 0.002145}`

| Stage | **Auto-Recall (Std Ctx `8`)** | **Unseen Code/Math (`6`)** | Mean Think | Natural Close | **Eff-Rank (`L100`)** | **Loop-Cos** | **Self-Probe AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0_Base_SOLO_NoCassandra` | **4/8** | **1/6** (`0.17`) | `835` | **`43%`** | **`140.71`** | `0.7676` | **`0.7449`** |
| `1_Base_WithCassandraGuard` | **7/8** | **1/6** (`0.17`) | `608` | **`100%`** | **`141.74`** | `0.7593` | **`0.7092`** |
| `2_Graduated_FullFT_SOLO_ExoskeletonOFF` | **7/8** | **3/6** (`0.50`) | `513` | **`71%`** | **`122.61`** | `0.8391` | **`0.602`** |
| `3_Graduated_FullFT_WithCassandraReattached` | **7/8** | **2/6** (`0.33`) | `355` | **`100%`** | **`121.92`** | `0.853` | **`0.6224`** |

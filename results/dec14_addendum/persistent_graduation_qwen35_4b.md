# Cloud Full-BF16 Persistent Training + Internal Latent X-Ray + Exoskeleton-Off Graduation — `Qwen/Qwen3.5-4B` (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-14T11:35:07.179242+00:00` | **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` | **Unfrozen Full-BF16:** `4205.8M` params
- **Phase 1 Forge Solved:** `1/4` | **Phase 2 Loss:** `0.2397` | **Weight Shift (`early / mid / late`):** `{'early_layers_rel_shift': 0.002409, 'mid_layers_rel_shift': 0.002806, 'late_layers_rel_shift': 0.002754, 'max_rel_shift': 0.003777}`

| Stage | **Auto-Recall (Std Ctx `8`)** | **Unseen Code/Math (`6`)** | Mean Think | Natural Close | **Eff-Rank (`L100`)** | **Loop-Cos** | **Self-Probe AUROC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0_Base_SOLO_NoCassandra` | **5/8** | **3/6** (`0.50`) | `721` | **`50%`** | **`125.59`** | `0.7699` | **`0.5255`** |
| `1_Base_WithCassandraGuard` | **7/8** | **3/6** (`0.50`) | `585` | **`100%`** | **`125.83`** | `0.7637` | **`0.8316`** |
| `2_Graduated_FullFT_SOLO_ExoskeletonOFF` | **7/8** | **4/6** (`0.67`) | `293` | **`93%`** | **`108.43`** | `0.772` | **`0.602`** |
| `3_Graduated_FullFT_WithCassandraReattached` | **7/8** | **1/6** (`0.17`) | `226` | **`100%`** | **`110.65`** | `0.795` | **`0.551`** |

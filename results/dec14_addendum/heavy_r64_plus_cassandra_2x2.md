# 2×2 Orthogonal Synergy Proof: H100 Heavy `r=64` LoRA (`233 MB`) × Live `FlashNext-Cassandra-Close` (`Qwen3.5-4B`, `[MEDIDO]`)

- **Updated (UTC):** `2026-12-14T00:01:48.393443+00:00` | **Restored Tensors:** `400/400` (`121.9M` params)

| Arm | **Pass (`18` tasks)** | Mean Think | Hesitations | Natural Close | Interventions |
|---|---:|---:|---:|---:|---:|
| 1. Base `Qwen3.5-4B` | **1/18 (5.6%)** | `1929` | `4.7` | **`11%`** | `0/18` |
| 2. Base + Live Cassandra (`12M`) | **3/18 (16.7%)** | `1283` | `2.7` | **`72%`** | `16/18` |
| 3. H100 Heavy `r=64` (`233 MB`) alone | **2/18 (11.1%)** | `1867` | `3.8` | **`17%`** | `0/18` |
| **4. H100 Heavy `r=64` + Live Cassandra** | **2/18 (11.1%)** | `1332` | `2.7` | **`78%`** | `13/18` |

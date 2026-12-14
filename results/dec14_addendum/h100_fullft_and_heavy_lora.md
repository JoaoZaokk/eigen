# H100 80GB HBM3 Heavy Training: Full-Parameter BF16 Fine-Tuning vs Heavy Rank-64 LoRA (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-13T22:52:16.581842+00:00` | **Corpus:** `{'raw_rows': 6400, 'clean_intact': 2246, 'train_pairs': 2067, 'val_pairs': 179}`

| Run (`model :: mode`) | Trainable Params | Peak HBM3 | Tokens Seen (Packed / Sup) | Val NLL (`B → A`) | **Pass (`B → A`)** | Δ Pass | Think (`B → A`) | Nat Close (`B → A`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen3.5-4b::heavy_lora_r64` | `121.9M` | `37.1 GiB` | `3.93M / 2.35M` | `1.135 → 0.665` | **1/18 → 2/18** | `+5.6 pp` | 1915 → 1908 | 17% → 11% | **IMPROVED** |
| `qwen3.5-4b::full_bf16` | `4205.8M` | `52.3 GiB` | `3.93M / 2.35M` | `1.135 → 0.666` | **1/18 → 2/18** | `+5.6 pp` | 1915 → 1862 | 17% → 17% | **IMPROVED** |
| `minicpm5-15b::heavy_lora_r64` | `52.9M` | `35.8 GiB` | `3.60M / 2.16M` | `0.847 → 0.630` | **3/18 → 2/18** | `-5.6 pp` | 1765 → 1792 | 17% → 17% | **REGRESSED** |
| `minicpm5-15b::full_bf16` | `15002.6M` | `60.1 GiB` | `1.80M / 1.07M` | `0.847 → 0.630` | **3/18 → 2/18** | `-5.6 pp` | 1765 → 1885 | 17% → 11% | **REGRESSED** |
| `qwen3.8-27b::heavy_lora_r64` | `435.2M` | `35.0 GiB` | `3.60M / 2.01M` | `0.628 → 0.545` | **3/18 → 3/18** | `+0.0 pp` | 1820 → 1812 | 17% → 17% | **NEUTRAL** |
| `qwen4-35b-a3b::heavy_lora_r64` | ERROR: `The checkpoint you are trying to load has model type `qwen4_moe` ` | — | — | — | — | — | — | — | ERROR |

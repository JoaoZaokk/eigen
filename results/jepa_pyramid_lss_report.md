# Mission `#132` Item 2 (GPU 0): `Cassandra v3-Pyramid` ("Long Story Short") Report (`[MEDIDO]`)

- **Timestamp (UTC):** `2026-12-09T23:17:49.472937+00:00` | **GPU:** `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=0`)
- **Zero-Leakage Audit:** `sessions={'train': 2373, 'val': 486, 'test': 536}`, `session_overlaps={'train_val': 0, 'train_test': 0, 'val_test': 0}`, `dropped_c1_shards=11539`, `SYNTH_CONT_PAT_hits=0`
- **Post-Unload Base VRAM:** `0.0000 GiB` | **Vocab Softmax Params:** `0` across ALL schemes

## Compression Cliff @ 4,096 Tokens (`512` R=8 Chunks) — Held-Out Test

| Scheme | Tokens | Ratio | Cache (KiB) | vs LFM3 KV | B=1 (ms) | `p_err` AUROC / AUPRC / ECE | `p_loop` AUROC / AUPRC / ECE |
|---|---:|---:|---:|---:|---:|---|---|
| `uniform_8to1` | 512.0 | **8.0:1** | 516.0 | 95.3× | 14.88 | **0.8889** / 0.7718 / 0.0780 | **0.8506** / 0.5712 / 0.0516 |
| `lss_adaptive_p20` | 208.1 | **19.7:1** | 209.7 | 234.4× | 3.83 | **0.8912** / 0.7787 / 0.0777 | **0.8516** / 0.5556 / 0.0506 |
| `lss_compact_p10` | 118.6 | **34.5:1** | 119.6 | 411.1× | 3.69 | **0.8812** / 0.7587 / 0.0792 | **0.8384** / 0.5443 / 0.0625 |
| `blind_64to1` | 64.0 | **64.0:1** | 64.5 | 762.0× | 2.75 | **0.8644** / 0.6960 / 0.1005 | **0.8199** / 0.5178 / 0.0735 |
| `blind_512to1` | 8.0 | **512.0:1** | 8.1 | 6098.3× | 3.62 | **0.8364** / 0.6325 / 0.1013 | **0.8076** / 0.4540 / 0.0359 |
| `lss_random_keep_ctrl` | 216.3 | — | — | — | — | 0.8892 / 0.7691 / 0.0766 | 0.8486 / 0.5552 / 0.0391 |

## Compression Cliff @ 8,192 Tokens (`1,024` R=8 Chunks) — Held-Out Test

| Scheme | Tokens | Ratio | Cache (KiB) | vs LFM3 KV | B=1 (ms) | `p_err` AUROC / AUPRC / ECE | `p_loop` AUROC / AUPRC / ECE |
|---|---:|---:|---:|---:|---:|---|---|
| `uniform_8to1` | 1024.0 | **8.0:1** | 1032.0 | 95.3× | 4.18 | **0.8592** / 0.7047 / 0.0911 | **0.8336** / 0.5393 / 0.0667 |
| `lss_adaptive_p20` | 399.4 | **20.5:1** | 402.5 | 244.2× | 4.68 | **0.8569** / 0.6822 / 0.0806 | **0.8244** / 0.4716 / 0.0530 |
| `lss_compact_p10` | 222.7 | **36.8:1** | 224.5 | 437.9× | 4.66 | **0.8556** / 0.7152 / 0.0982 | **0.8319** / 0.5305 / 0.0504 |
| `blind_64to1` | 128.0 | **64.0:1** | 129.0 | 762.0× | 6.47 | **0.8491** / 0.6719 / 0.1146 | **0.8042** / 0.5019 / 0.0731 |
| `blind_512to1` | 16.0 | **512.0:1** | 16.1 | 6098.3× | 3.77 | **0.8106** / 0.5694 / 0.0860 | **0.7330** / 0.2975 / 0.0514 |
| `lss_random_keep_ctrl` | 417.0 | — | — | — | — | 0.8605 / 0.6949 / 0.0861 | 0.8310 / 0.4954 / 0.0608 |

## Compression Cliff @ 16,384 Tokens (`2,048` R=8 Chunks) — Non-Train Long Stress Test

| Scheme | Tokens | Ratio | Cache (KiB) | vs LFM3 KV | B=1 (ms) | `p_err` AUROC / AUPRC / ECE | `p_loop` AUROC / AUPRC / ECE |
|---|---:|---:|---:|---:|---:|---|---|
| `uniform_8to1` | 2048.0 | **8.0:1** | 2064.0 | 95.3× | 8.95 | **0.7447** / 0.6820 / 0.2655 | **0.7835** / 0.7347 / 0.2748 |
| `lss_adaptive_p20` | 773.7 | **21.2:1** | 779.8 | 252.1× | 5.58 | **0.7055** / 0.6473 / 0.3048 | **0.7734** / 0.6938 / 0.2993 |
| `lss_compact_p10` | 429.8 | **38.1:1** | 433.1 | 453.9× | 5.71 | **0.6914** / 0.6582 / 0.2806 | **0.7330** / 0.6770 / 0.2836 |
| `blind_64to1` | 256.0 | **64.0:1** | 258.0 | 762.0× | 4.04 | **0.7504** / 0.6356 / 0.2197 | **0.7648** / 0.6542 / 0.2551 |
| `blind_512to1` | 32.0 | **512.0:1** | 32.2 | 6096.4× | 4.11 | **0.6606** / 0.5914 / 0.3029 | **0.6291** / 0.5143 / 0.3118 |
| `lss_random_keep_ctrl` | 818.7 | — | — | — | — | 0.7321 / 0.6708 / 0.3115 | 0.7893 / 0.7090 / 0.2969 |

## Sample Chronological `Long-Story-Short` Merge Trace (`8K` Session)
- `orig_r8_chunks=1024`, `mixed_tokens=407` (`kept_8to1=224`, `merged_spans=183`, ratio **`20.13:1`**)
- First 12 chronological ops: `['merge(0..1)', 'keep(2)', 'keep(3)', 'merge(4..11)', 'merge(12..14)', 'keep(15)', 'merge(16..20)', 'keep(21)', 'merge(22..22)', 'keep(23)', 'keep(24)', 'merge(25..26)']`

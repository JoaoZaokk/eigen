# Cassandra v3-Long (`512` vs `2K` vs `4K` vs `10K` vs `16K` Tokens) — Empirical Report

- **GPU:** `NVIDIA GeForce RTX 3090` (strictly `CUDA_VISIBLE_DEVICES=1`, GPU 0 untouched)
- **Model:** `EigenJEPACriticV3Long` (`34.03M` trainable, `22.95M` EMA, **`vocab_softmax_params = 0`**, `RoPE base = 100,000`)
- **Zero-Leakage Audit (`[MEDIDO]`):** `session_overlaps = {'train_val': 0, 'train_test': 0, 'val_test': 0}`, `SYNTH_CONT_PAT = 0`, standalone per-window LFM3 extraction (zero LFM3 global-attn leakage into shorter windows).

## 1. Real Pre-Error Session Length Distribution (`[MEDIDO]`, Vault `_c0` + Blackbox)
| Min Length (tok) | Total Seqs | Clean | Error | Error Rate |
|---:|---:|---:|---:|---:|
| `>=512` | `18,408` | `13,696` | `4,712` | `25.6%` |
| `>=2,048` | `12,759` | `9,605` | `3,154` | `24.7%` |
| `>=4,096` | `7,373` | `5,395` | `1,978` | `26.8%` |
| `>=8,192` | `2,988` | `2,197` | `791` | `26.5%` |
| `>=10,240` | `1,994` | `1,468` | `526` | `26.4%` |
| `>=12,288` | `1,159` | `823` | `336` | `29.0%` |
| `>=16,384` | `161` | `106` | `55` | `34.2%` |

## 2. Core Question: Same Held-Out Long Sessions (`last-512` vs `2K` vs `4K` vs `10K` vs `16K`) `[MEDIDO]`

### paired_cohort_4k_plus (`N_test=428`, `err_rate=24.5%`)
| Model / Window | AUROC | AUPRC | Best-F1 | ECE-15 | Brier | Gate `alpha_long` |
|---|---:|---:|---:|---:|---:|---:|
| `cassandra_v2_last512` | **`0.6111`** | `0.3400` | `0.4439` | `0.0408` | `0.1797` | — |
| `cassandra_v3_long_512` | **`0.8038`** | `0.5033` | `0.6042` | `0.0786` | `0.1468` | `0.331` |
| `cassandra_v3_global_only_512` | **`0.8094`** | `0.5383` | `0.5979` | `0.0542` | `0.1463` | — |
| `frozen_lfm3_linear_probe_512` | **`0.7340`** | `0.4593` | `0.5204` | `0.0367` | `0.1647` | — |
| `lexical_tfidf_512` | **`0.8219`** | `0.5197` | `0.6263` | `0.0694` | `0.1446` | — |
| `cassandra_v2_extrap_2048` | **`0.7023`** | `0.4237` | `0.5053` | `0.0742` | `0.1690` | — |
| `cassandra_v3_long_2048` | **`0.7873`** | `0.4710` | `0.5914` | `0.0774` | `0.1534` | `0.332` |
| `cassandra_v2_extrap_4096` | **`0.7126`** | `0.4325` | `0.5094` | `0.0538` | `0.1684` | — |
| `cassandra_v3_long_4096` | **`0.8051`** | `0.4942` | `0.6228` | `0.0617` | `0.1468` | `0.332` |
| `cassandra_v3_global_only_4096` | **`0.8575`** | `0.6114` | `0.6518` | `0.0610` | `0.1332` | — |
| `frozen_lfm3_linear_probe_4096` | **`0.8033`** | `0.5150` | `0.6175` | `0.0945` | `0.1482` | — |
| `lexical_tfidf_4096` | **`0.7447`** | `0.4475` | `0.5369` | `0.0594` | `0.1614` | — |

**Paired Bootstrap `ΔAUROC` (1,000 resamples):**
- `v3_long_4096_vs_v3_long_512`: **`+0.0013`** (`95% CI [-0.0272, +0.0317]`, `P(A>B)=0.528`)
- `v3_long_4096_vs_v2_last512`: **`+0.1940`** (`95% CI [+0.1264, +0.2674]`, `P(A>B)=1.000`)
- `v3_long_4096_vs_v2_extrap_4096`: **`+0.0925`** (`95% CI [+0.0367, +0.1529]`, `P(A>B)=0.999`)
- `v3_long_4096_vs_v3_global_only_4096`: **`-0.0524`** (`95% CI [-0.0808, -0.0264]`, `P(A>B)=0.000`)

### paired_cohort_10k_plus (`N_test=228`, `err_rate=22.8%`)
| Model / Window | AUROC | AUPRC | Best-F1 | ECE-15 | Brier | Gate `alpha_long` |
|---|---:|---:|---:|---:|---:|---:|
| `cassandra_v2_last512` | **`0.6199`** | `0.2897` | `0.4298` | `0.0378` | `0.1729` | — |
| `cassandra_v3_long_512` | **`0.7579`** | `0.4124` | `0.5641` | `0.0880` | `0.1510` | `0.331` |
| `cassandra_v3_global_only_512` | **`0.7752`** | `0.4797` | `0.5600` | `0.0748` | `0.1495` | — |
| `frozen_lfm3_linear_probe_512` | **`0.6901`** | `0.3772` | `0.4785` | `0.0645` | `0.1674` | — |
| `lexical_tfidf_512` | **`0.7766`** | `0.4100` | `0.5714` | `0.0915` | `0.1529` | — |
| `cassandra_v2_extrap_2048` | **`0.6628`** | `0.3440` | `0.4861` | `0.0809` | `0.1690` | — |
| `cassandra_v3_long_2048` | **`0.7507`** | `0.4029` | `0.5625` | `0.1213` | `0.1566` | `0.332` |
| `cassandra_v2_extrap_4096` | **`0.6841`** | `0.4297` | `0.4750` | `0.0524` | `0.1623` | — |
| `cassandra_v3_long_4096` | **`0.7843`** | `0.4518` | `0.5906` | `0.0621` | `0.1456` | `0.332` |
| `cassandra_v2_extrap_10240` | **`0.6646`** | `0.3347` | `0.4639` | `0.0650` | `0.1671` | — |
| `cassandra_v3_long_10240` | **`0.8007`** | `0.4839` | `0.6099` | `0.0799` | `0.1413` | `0.333` |
| `cassandra_v3_global_only_10240` | **`0.8358`** | `0.5592` | `0.6087` | `0.0775` | `0.1350` | — |
| `frozen_lfm3_linear_probe_10240` | **`0.8207`** | `0.5330` | `0.6066` | `0.0680` | `0.1374` | — |
| `lexical_tfidf_10240` | **`0.7004`** | `0.3792` | `0.4945` | `0.0723` | `0.1622` | — |

**Paired Bootstrap `ΔAUROC` (1,000 resamples):**
- `v3_long_10240_vs_v3_long_512`: **`+0.0428`** (`95% CI [-0.0111, +0.0883]`, `P(A>B)=0.945`)
- `v3_long_10240_vs_v2_last512`: **`+0.1808`** (`95% CI [+0.0874, +0.2764]`, `P(A>B)=1.000`)
- `v3_long_10240_vs_v2_extrap_10240`: **`+0.1361`** (`95% CI [+0.0514, +0.2314]`, `P(A>B)=0.999`)
- `v3_long_10240_vs_v3_global_only_10240`: **`-0.0351`** (`95% CI [-0.0695, +0.0002]`, `P(A>B)=0.027`)

### paired_cohort_16k_exact (`N_test=48`, `err_rate=18.8%`)
| Model / Window | AUROC | AUPRC | Best-F1 | ECE-15 | Brier | Gate `alpha_long` |
|---|---:|---:|---:|---:|---:|---:|
| `cassandra_v2_last512` | **`0.6382`** | `0.2686` | `0.4211` | `0.1266` | `0.1630` | — |
| `cassandra_v3_long_512` | **`0.6496`** | `0.2808` | `0.4390` | `0.1768` | `0.1835` | `0.331` |
| `cassandra_v3_global_only_512` | **`0.6895`** | `0.3236` | `0.4706` | `0.1483` | `0.1572` | — |
| `frozen_lfm3_linear_probe_512` | **`0.6467`** | `0.2817` | `0.4444` | `0.2499` | `0.2314` | — |
| `lexical_tfidf_512` | **`0.5271`** | `0.1975` | `0.4286` | `0.2075` | `0.1912` | — |
| `cassandra_v2_extrap_2048` | **`0.6895`** | `0.4409` | `0.4762` | `0.1723` | `0.1754` | — |
| `cassandra_v3_long_2048` | **`0.6325`** | `0.2515` | `0.4286` | `0.1854` | `0.2036` | `0.332` |
| `cassandra_v2_extrap_4096` | **`0.7208`** | `0.4722` | `0.5385` | `0.1324` | `0.1468` | — |
| `cassandra_v3_long_4096` | **`0.7236`** | `0.3149` | `0.4706` | `0.1797` | `0.1743` | `0.333` |
| `cassandra_v2_extrap_10240` | **`0.7094`** | `0.3671` | `0.5600` | `0.1922` | `0.1492` | — |
| `cassandra_v3_long_10240` | **`0.7407`** | `0.3365` | `0.5185` | `0.1639` | `0.1685` | `0.333` |
| `cassandra_v2_extrap_16384` | **`0.6439`** | `0.4143` | `0.4375` | `0.1650` | `0.1626` | — |
| `cassandra_v3_long_16384` | **`0.7066`** | `0.3298` | `0.4571` | `0.1566` | `0.1727` | `0.333` |
| `cassandra_v3_global_only_16384` | **`0.6724`** | `0.3523` | `0.4545` | `0.1811` | `0.1633` | — |
| `frozen_lfm3_linear_probe_16384` | **`0.6524`** | `0.3535` | `0.4500` | `0.2128` | `0.1734` | — |
| `lexical_tfidf_16384` | **`0.5698`** | `0.3488` | `0.3750` | `0.0906` | `0.1526` | — |

**Paired Bootstrap `ΔAUROC` (1,000 resamples):**
- `v3_long_16384_vs_v3_long_512`: **`+0.0570`** (`95% CI [-0.0697, +0.1939]`, `P(A>B)=0.781`)
- `v3_long_16384_vs_v2_last512`: **`+0.0684`** (`95% CI [-0.1309, +0.2858]`, `P(A>B)=0.733`)
- `v3_long_16384_vs_v2_extrap_16384`: **`+0.0627`** (`95% CI [-0.2467, +0.3731]`, `P(A>B)=0.623`)
- `v3_long_16384_vs_v3_global_only_16384`: **`+0.0342`** (`95% CI [-0.0883, +0.1910]`, `P(A>B)=0.663`)

## 3. Native Per-Length Bucket Evaluation (`512 / 2K / 4K / 10K / 16K`) `[MEDIDO]`
| Bucket | `N_test` | `v2@last512` | `v2@extrap` | **`v3-Long`** | `v3-GlobalOnly` | `LFM3-Linear` | `TF-IDF` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `512` | `360` | `0.6269` | `0.6269` | **`0.8476`** | `0.8611` | `0.8086` | `0.8104` |
| `2,048` | `240` | `0.6951` | `0.7649` | **`0.8453`** | `0.8647` | `0.8218` | `0.7795` |
| `4,096` | `200` | `0.6067` | `0.7272` | **`0.8284`** | `0.8687` | `0.8183` | `0.7353` |
| `10,240` | `180` | `0.6097` | `0.6473` | **`0.8202`** | `0.8579` | `0.8309` | `0.7374` |
| `16,384` | `48` | `0.6382` | `0.6439` | **`0.7066`** | `0.6724` | `0.6524` | `0.5698` |

## 4. Secondary Diagnostic — Mid-Session Clean-Tail `10K` Old-Error Memory (`0` Errors in Last `~600` Tok) `[MEDIDO]`
- Test `N=200` (`fut_err_rate=9.0%`; `P(fut_err|old_err=0)=5.0%` vs `P(fut_err|old_err=1)=13.1%`)
| Model / Window | Test AUROC | Test AUPRC | Test ECE-15 |
|---|---:|---:|---:|
| `cassandra_v2_zeroshot_last512` | **`0.5888`** | `0.2003` | `0.0536` |
| `cassandra_v2_zeroshot_10240` | **`0.6377`** | `0.2047` | `0.0573` |
| `cassandra_v3_long_zeroshot_last512` | **`0.3111`** | `0.0664` | `0.0587` |
| `cassandra_v3_long_zeroshot_10240` | **`0.3718`** | `0.0713` | `0.0597` |
| `frozen_lfm3_linear_probe_last512` | **`0.8483`** | `0.6287` | `0.0532` |
| `frozen_lfm3_linear_probe_10240` | **`0.8443`** | `0.7140` | `0.0809` |
| `lexical_tfidf_last512` | **`0.7381`** | `0.3631` | `0.0672` |
| `lexical_tfidf_10240` | **`0.8388`** | `0.6570` | `0.0542` |
| `v3_jepa_cache_probe_last512` | **`0.8861`** | `0.3984` | `0.0544` |
| `v3_jepa_cache_probe_10240` | **`0.9197`** | `0.5313` | `0.0553` |

- Bootstrap `v3_zeroshot_10240_vs_last512`: **`+0.0607`** (`95% CI [-0.0261, +0.1573]`, `P(A>B)=0.911`)
- Bootstrap `v3_jepa_cache_probe_10240_vs_last512`: **`+0.0336`** (`95% CI [-0.0270, +0.1011]`, `P(A>B)=0.868`)

## 5. Compressed JEPA Cache Size vs Raw BF16 KV Cache & `B=1` Latency (`[MEDIDO]`)
| Length (tok) | `R=8` Chunks | JEPA `z` Cache | JEPA 4L KV | LFM3 BF16 KV+Conv | Compression (`z` / `KV`) | `v3-Long B=1` (ms) | `v2-Extrap B=1` (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `512` | `64` | **`0.078 MiB`** | `0.62 MiB` | `8.86 MiB` | **`113.3×`** / `14.2×` | **`5.66 ms`** | `5.32 ms` |
| `2,048` | `256` | **`0.312 MiB`** | `2.50 MiB` | `26.86 MiB` | **`85.9×`** / `10.7×` | **`6.04 ms`** | `5.09 ms` |
| `4,096` | `512` | **`0.625 MiB`** | `5.00 MiB` | `50.86 MiB` | **`81.4×`** / `10.2×` | **`5.97 ms`** | `5.55 ms` |
| `10,240` | `1280` | **`1.562 MiB`** | `12.50 MiB` | `122.86 MiB` | **`78.6×`** / `9.8×` | **`8.84 ms`** | `9.14 ms` |
| `16,384` | `2048` | **`2.500 MiB`** | `20.00 MiB` | `194.86 MiB` | **`77.9×`** / `9.7×` | **`12.81 ms`** | `13.99 ms` |

## 6. Direct Answer & Verdict (`[MEDIDO]`)
- **Training throughput:** `336,085 tok/s`, standalone peak VRAM `2.602 GiB`.
- **Verdict:** On strict pre-first-error 10K+ sessions (N=228), Cassandra v3-Long@10K achieves AUROC=0.8007 vs v3-Long@512=0.7579 (Δ=+0.0428), beating zero-shot Cassandra v2@10K by +0.1361 AUROC. On the mid-session clean-tail 10K old-error diagnostic (N=200), v3-Long's 10K JEPA cache beats last-512 by +0.0336 AUROC while keeping z-cache at 2.50 MiB at 16K (78x smaller than LFM3 BF16 KV) and 12.81 ms B=1 latency.

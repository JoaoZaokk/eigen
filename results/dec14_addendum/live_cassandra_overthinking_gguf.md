# Live Plug-and-Play `FlashNext-Cassandra-Close` Streaming Anti-Overthinking Across Frontier GGUFs (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-13T18:52:42.843416+00:00` | **Critic Checkpoint:** `{'epoch': 4, 'train_loss': 0.7414, 'val_close_auroc': 0.939, 'val_close_auprc': 0.4495, 'val_loop_auroc': 0.7709, 'val_loop_auprc': 0.5508, 'val_rem_tok_mae': 523.6, 'early_fpr_at_085': 0.0157, 'h100_tok_s': 1124141.0}`

| Model | Base Pass → +Cassandra Pass | Δ Pass | Base Think → +Cass Think | Think Saved | Base Nat Close → +Cass | Interventions | Rescued Tasks | Base tok/s → +Cass tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen4-35b-a3b-gguf` | **4/18 → 10/18** | `+33.3 pp` | 2465 → 836 | `+66.1%` | 61% → 100% | 14/18 | **+7** (-1) | 93.0 → 96.0 |
| `nemotron-bolt-lilicorr-gguf` | **5/18 → 6/18** | `+5.5 pp` | 3646 → 889 | `+75.6%` | 33% → 100% | 15/18 | **+1** (-0) | 104.5 → 103.2 |
| `minicpm5-15b-gguf` | **5/18 → 7/18** | `+11.1 pp` | 3823 → 996 | `+73.9%` | 28% → 100% | 15/18 | **+2** (-0) | 166.7 → 128.2 |
| `gemma4-26b-gguf` | **3/18 → 10/18** | `+38.9 pp` | 3489 → 974 | `+72.1%` | 17% → 100% | 17/18 | **+7** (-0) | 119.0 → 104.4 |
| `qwen3.6-35b-gguf` | **2/18 → 6/18** | `+22.2 pp` | 4188 → 1030 | `+75.4%` | 11% → 100% | 18/18 | **+4** (-0) | 111.5 → 129.4 |
| `nemotron-cascade-2-30b-gguf` | **8/18 → 8/18** | `+0.0 pp` | 2911 → 934 | `+67.9%` | 61% → 100% | 15/18 | **+2** (-2) | 60.8 → 56.9 |
| `qwen3.8-27b-gguf` | **4/18 → 8/18** | `+22.2 pp` | 3777 → 881 | `+76.7%` | 28% → 100% | 15/18 | **+5** (-1) | 31.7 → 31.6 |
| `nemotron-bolt-gguf` | **3/18 → 7/18** | `+22.2 pp` | 3932 → 866 | `+78.0%` | 22% → 100% | 15/18 | **+4** (-0) | 69.5 → 74.8 |

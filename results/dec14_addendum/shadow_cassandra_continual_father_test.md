# Shadow Dry-Run Continual Cassandra — Cross-Model Improvement vs Father (`Flash-Next`) Forgetting (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-14T00:22:24.688954+00:00` | **Original Father Untouched:** `/home/joaoz/projetos/ia/eigen-spec/checkpoints/flashnext_h100/flashnext_cassandra_critic_h100.pt`
- **Distinct Models Absorbed:** `6` (`169` raw trajectories across GGUFs, HF models & Lean 4 runs)
- **Live Shadow Dry-Run Logged Traces:** `273`

## 1. Continual Trajectory: Does Absorbing Other Models + Lean 4 Improve Cross-Model or Forget the Father (`Flash-Next`)?

| Arm & Stage | **Father (`Flash-Next`) Close AUC** | Father `Early FPR` | **Cross-Model Close AUC** | Cross-Model `Loop AUC` | **Lean 4 Close AUC** |
|---|---:|---:|---:|---:|---:|
| `armA_pure_stream_0pct_father` :: `0_untouched_father` | **0.8576** | `0.2531` | **0.4377** | `0.9166` | **0.4594** |
| `armA_pure_stream_0pct_father` :: `stage1_liquidai_lfm3` | **0.8453** | `0.3424` | **0.6759** | `0.856` | **0.5622** |
| `armA_pure_stream_0pct_father` :: `stage2_alibaba_qwen4_lean4` | **0.8437** | `0.3201` | **0.6628** | `0.908` | **0.6284** |
| `armA_pure_stream_0pct_father` :: `stage3_openbmb_minicpm5` | **0.8555** | `0.3797` | **0.7158** | `0.9455` | **0.4091** |
| `armA_pure_stream_0pct_father` :: `stage4_google_gemma4` | **0.8649** | `0.3797` | **0.6759** | `0.9284` | **0.4778** |
| `armA_pure_stream_0pct_father` :: `stage5_nvidia_nemotron` | **0.8489** | `0.4591` | **0.7539** | `0.88` | **0.6749** |
| `armB_micro_anchor_5pct_father` :: `0_untouched_father` | **0.8576** | `0.2531` | **0.4377** | `0.9166` | **0.4594** |
| `armB_micro_anchor_5pct_father` :: `stage1_liquidai_lfm3` | **0.9084** | `0.134` | **0.6941** | `0.8731` | **0.5945** |
| `armB_micro_anchor_5pct_father` :: `stage2_alibaba_qwen4_lean4` | **0.8908** | `0.1712` | **0.7137** | `0.9495` | **0.7526** |
| `armB_micro_anchor_5pct_father` :: `stage3_openbmb_minicpm5` | **0.9042** | `0.134` | **0.7641** | `0.9561` | **0.5832** |
| `armB_micro_anchor_5pct_father` :: `stage4_google_gemma4` | **0.8945** | `0.1663` | **0.7518** | `0.9549` | **0.5383** |
| `armB_micro_anchor_5pct_father` :: `stage5_nvidia_nemotron` | **0.8952** | `0.1712` | **0.6953** | `0.9488` | **0.4684** |
| `armC_anchored_20pct_father` :: `0_untouched_father` | **0.8576** | `0.2531` | **0.4377** | `0.9166` | **0.4594** |
| `armC_anchored_20pct_father` :: `stage1_liquidai_lfm3` | **0.905** | `0.1365` | **0.702** | `0.9312` | **0.5964** |
| `armC_anchored_20pct_father` :: `stage2_alibaba_qwen4_lean4` | **0.8795** | `0.2407` | **0.6357** | `0.9556` | **0.6623** |
| `armC_anchored_20pct_father` :: `stage3_openbmb_minicpm5` | **0.9024** | `0.1563` | **0.7253** | `0.967` | **0.561** |
| `armC_anchored_20pct_father` :: `stage4_google_gemma4` | **0.9074** | `0.1439` | **0.7665** | `0.9603` | **0.6062** |
| `armC_anchored_20pct_father` :: `stage5_nvidia_nemotron` | **0.8988** | `0.1538` | **0.74** | `0.939` | **0.5674** |

## 2. Live Shadow Dry-Run Audit Across Lean 4 & Curriculum Runs (Zero Interference!)

| Model Observed in Dry-Run | Traces Logged | Host Passed | Shadow Would Have Intervened | Mean `p_close@95%` | Mean `p_loop@95%` |
|---|---:|---:|---:|---:|---:|
| `lfm3-vl-2b` | `107` | `13` | `0` | `0.1658` | `0.7679` |
| `lfm3-1.7b` | `78` | `54` | `0` | `0.4954` | `0.1299` |
| `qwen4-35b-a3b-gguf` | `34` | `19` | `14` | `0.4705` | `0.2687` |
| `minicpm5-15b-gguf` | `18` | `2` | `16` | `0.6201` | `0.7169` |
| `gemma4-26b-gguf` | `18` | `3` | `16` | `0.7669` | `0.5519` |
| `nemotron-cascade-2-30b-gguf` | `18` | `5` | `15` | `0.7079` | `0.3419` |

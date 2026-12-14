# Surgical Cross-Modal JEPA Ablation: `VisionOnly-37M` vs `Omni-37.2M` vs `Core-36.9M` (`[MEDIDO]`, 3 Seeds)

- **Updated (UTC):** `2026-12-13T21:24:44.119629+00:00` | **GPU:** `NVIDIA GeForce RTX 3090` | **Seeds:** `[42, 137, 2026]`
- **Design:** Exact same 6L `RoPE+SwiGLU` `d=512` (`37.2M` params) architecture across `VisionOnly-37M`, `VisionOnly-37M+VisJEPA`, and `Cassandra-Omni`, controlling 100% for capacity (`37M` vs `69K`), optimizer, and vision steps (`450`).

## 1. Vision + Temporal Video Flicker (Isolating `Text -> Vision` Transfer vs Pure `37M` Capacity)

| Arm | Params | Car Seg (ZS) | PCB Seg (ZS) | Omni1.2 Vid Seg (ZS) | **Mean Seg** | Depth Flicker | Vid Seg Flicker (ZS) | 3-Panel Flicker (ZS) | **Mean Flicker** |
|---|---:|---|---|---|---|---|---|---|---|
| 1. `Cassandra-Vision` (69K MLP) | `69,378` | **0.9925** ± 0.0009 | **0.9960** ± 0.0026 | **0.9927** ± 0.0019 | **0.9937** ± 0.0008 | **0.8853** ± 0.0195 | **0.7651** ± 0.0340 | **0.8012** ± 0.0270 | **0.8172** ± 0.0266 |
| 2. `VisionOnly-37M` (0 text, lr=5e-4 exact) | `37,181,190` | **0.9819** ± 0.0025 | **0.9362** ± 0.0140 | **0.9600** ± 0.0182 | **0.9594** ± 0.0111 | **0.9352** ± 0.0048 | **0.8559** ± 0.0450 | **0.8563** ± 0.0471 | **0.8825** ± 0.0307 |
| 3. `VisionOnly-37M` (0 text, lr=1e-4 best@150/300/450) | `37,181,190` | **0.9877** ± 0.0050 | **0.9929** ± 0.0012 | **0.9938** ± 0.0003 | **0.9915** ± 0.0015 | **0.9564** ± 0.0033 | **0.9334** ± 0.0073 | **0.9517** ± 0.0062 | **0.9471** ± 0.0046 |
| 4. `VisionOnly-37M + VisJEPA` (0 text, +Tile-JEPA/VICReg) | `37,181,190` | **0.9842** ± 0.0013 | **0.9664** ± 0.0063 | **0.9611** ± 0.0165 | **0.9706** ± 0.0068 | **0.9515** ± 0.0026 | **0.9243** ± 0.0064 | **0.9190** ± 0.0131 | **0.9316** ± 0.0069 |
| 5. **`Cassandra-Omni` (37.2M, Joint Text+Vision)** | `37,181,190` | **0.9877** ± 0.0012 | **0.9627** ± 0.0214 | **0.9794** ± 0.0087 | **0.9766** ± 0.0097 | **0.9126** ± 0.0080 | **0.8531** ± 0.0483 | **0.8694** ± 0.0182 | **0.8784** ± 0.0241 |

## 2. Text / Spec / JEPA / Critic (Confirming `Vision -> Text` Transfer at Identical `37M` Size)

| Arm | Params | Close AUROC | Loop AUROC | KV-Gate AUROC | **`Val PPL (t+1)`** | **`E[τ@K=4]`** | Top-5 `t+1` % | JEPA cos | `h_std` |
|---|---:|---|---|---|---|---|---|---|---|
| 1. `Cassandra-Core` (36.9M, Text-Only) | `36,907,268` | **0.8626** ± 0.0035 | **0.7322** ± 0.0097 | **0.9996** ± 0.0002 | **347.12** ± 9.12 | **1.151** ± 0.003 | **30.87** ± 0.36 | **0.9124** ± 0.0040 | **0.8541** ± 0.0075 |
| 2. **`Cassandra-Omni` (37.2M, Joint Text+Vision)** | `37,181,190` | **0.8734** ± 0.0065 | **0.7285** ± 0.0115 | **0.9999** ± 0.0000 | **321.49** ± 13.41 | **1.160** ± 0.004 | **31.85** ± 0.44 | **0.9097** ± 0.0012 | **0.8618** ± 0.0070 |

## 3. Direct Cross-Modal Transfer Deltas (`Omni-37.2M` minus Matched Controls)

- `Omni-37.2M` vs `Vision-69K`: **Mean Flicker `+0.0612`**, Mean Seg `-0.0171`
- `Omni-37.2M` vs `VisionOnly-37M (exact lr=5e-4)`: **Mean Flicker `-0.0041`**, Mean Seg `+0.0172`
- `Omni-37.2M` vs `VisionOnly-37M (tuned lr=1e-4 best)`: **Mean Flicker `-0.0687`**, Mean Seg `-0.0149`
- `Omni-37.2M` vs `VisionOnly-37M + VisJEPA`: **Mean Flicker `-0.0532`**, Mean Seg `+0.0060`
- `Omni-37.2M` vs `Core-36.9M (Text-Only)`: **Val PPL `-25.63`** (`347.12 -> 321.49`), **`E[τ@K=4]` `+0.0087`**, Close AUROC `+0.0108`

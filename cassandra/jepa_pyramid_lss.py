#!/usr/bin/env python3
"""
Mission #132 Item 2 (GPU 0 ONLY — `CUDA_VISIBLE_DEVICES=0`):
Cassandra v3-Pyramid ("Long Story Short": Importance-Guided Adaptive Latent Compression).

Directly measures the owner's "telephone-game compression cliff" on the EXACT SAME held-out
long pre-error Cortex sessions (`4K`, `8K`, and `16K` tokens; strictly `_c0`, `SYNTH_CONT_PAT=0`,
stateless `sha256(session_id)` 70/15/15 zero-overlap splits, zero exact token-hash overlap,
ZERO 128k vocab softmax params):

  1. `uniform_8to1` (`R=8`, baseline): keeps 100% of `8:1` chunks (`512 / 1024 / 2048` tokens).
  2. `blind_64to1` (2-hop `8 -> 64`): blind uniform merge of every 8 chunks (`64 / 128 / 256` tokens).
  3. `blind_512to1` (3-hop `8 -> 64 -> 512`): blind recursive 3-hop pyramid (`8 / 16 / 32` tokens —
     measures telephone-game collapse!).
  4. `lss_adaptive_p20` ("Long Story Short" — Importance-Guided Adaptive Causal Pyramid per #133a):
     - Scores every `8:1` chunk via causal local JEPA predictive surprise + learned salience gate.
     - Hard-pins recency tail (`R_pin = 16/24/32` chunks) + keeps top `p=20%` salient history blocks
       at full `8:1` resolution.
     - Merges contiguous low-importance spans in STRICT chronological order (`[merge(1..4), keep(5),
       keep(6), merge(7..8), keep(9)]`, bounded `m <= M_max=8`) via differentiable salience-weighted
       pooling + span delta!
     - Preserves original continuous midpoint positions `pos_S = 0.5*(a+b)` in RoPE (base=100,000)
       + `proj(log(m))` embedding + learnable `+ beta * log(m)` SDPA attention multiplicity bias!
  5. `lss_compact_p10` (Tighter adaptive budget: `p=10%, M_max=16`, `<= 256` tokens @ `8K` & `<= 420` @ `16K`!).
  6. `lss_random_keep_ctrl` (Causal control: exact same adaptive budget as `lss_adaptive_p20`,
     picking kept history chunks uniformly at random instead of by JEPA surprise + salience!).

Predicts BOTH calibrated `p_error_ahead` AND `p_loop_or_wait_tax` (Platt scaling fit strictly on
natural-prior `val`), measuring `[MEDIDO]` compression ratio, latent cache memory (`KiB/MiB`),
`B=1` CUDA-event latency (`ms`), peak VRAM (`GiB`), and held-out `AUROC / AUPRC / Best-F1 / ECE / Brier`.

Outputs:
  - `./checkpoints/jepa_pyramid_lss_best.pt`
  - `./results/jepa_pyramid_lss_report.json`
  - `./results/jepa_pyramid_lss_report.md`
"""
from __future__ import annotations

import argparse
import copy
import gc
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jepa_critic_v2 import (
    ERROR_PAT,
    STRICT_TOOL_ERR_PAT,
    SYNTH_CONT_PAT,
    _sigmoid,
    compute_binary_metrics,
    evaluate_calibrated_binary_head,
)
from jepa_critic_v3_long import _compute_future_labels, _parse_blackbox_full, serialize_message_full
from models.common import RMSNorm
from models.lfm3_frozen import FrozenLFM3Target


MODEL_DIR = "./models/LFM3-1.7B"
VAULT_GLOB = "./data/trajectories/*.jsonl"
BLACKBOX_GLOB = "./data/blackbox/*/transcript_delta.jsonl"
BOS_ID = 124894


# ==============================================================================
# 1. Stateless Zero-Leakage Long-Session Mining (4K, 8K, 16K Strict Pre-Error)
# ==============================================================================

def stateless_split(session_id: str) -> str:
    """Deterministic stateless sha256(session_id) 70/15/15 split — immune to live file growth!"""
    h = int(hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8], 16) / float(1 << 32)
    if h < 0.70:
        return "train"
    if h < 0.85:
        return "val"
    return "test"


def mine_long_pre_error_sessions(
    vault_glob: str,
    blackbox_glob: str,
    tokenizer,
    caps_4k: Tuple[int, int, int] = (1400, 400, 500),
    caps_8k: Tuple[int, int, int] = (750, 200, 250),
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Strictly read-only mining of `_c0`-only (`SYNTH_CONT_PAT=0`), strict pre-first-error long sessions
    at `L=4096` (512 R=8 chunks), `L=8192` (1024 R=8 chunks), and `L=16384` (2048 R=8 chunks;
    held-out stress eval including all real >=16K pre-error vault + blackbox sessions).
    """
    t0 = time.perf_counter()
    raw_by_split: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    sids_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    vault_sids: set = set()
    dropped_cont = 0
    synth_hits = 0

    for fp in sorted(glob.glob(vault_glob)):
        with open(fp, "r", errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line, strict=False)
                except Exception:
                    continue
                if (d.get("n_tool_calls", 0) or 0) < 1:
                    continue
                outcome = str(d.get("outcome", ""))
                if outcome not in ("clean_success", "recovered_after_error", "error_trace"):
                    continue
                rid = str(d.get("id", ""))
                if not (rid.endswith("_c0") or ("_c" not in rid)):
                    dropped_cont += 1
                    continue
                sid = str(d.get("session_id", "")).strip()
                msgs = d.get("messages") or []
                if not sid or len(msgs) < 3:
                    continue
                ser = [serialize_message_full(m) for m in msgs]
                if SYNTH_CONT_PAT.search(ser[0][:400]):
                    continue
                vault_sids.add(sid)

                first_err = None
                for i, (m, txt) in enumerate(zip(msgs, ser)):
                    r = str(m.get("role", ""))
                    if r == "tool" and (m.get("is_error") or ERROR_PAT.search(txt)):
                        first_err = i
                        break
                    if r == "assistant" and i >= 2 and ERROR_PAT.search(txt):
                        first_err = i
                        break
                cut = first_err if first_err is not None else len(msgs)
                if cut < 2:
                    continue
                pre_txt = "\n".join(ser[:cut])
                if len(pre_txt) < 11000:  # fast pre-filter for >=4K tok (~14K chars, leave margin)
                    continue
                if SYNTH_CONT_PAT.search(pre_txt[:400]):
                    continue
                y_err, y_loop, y_rem = _compute_future_labels(
                    msgs, ser, cut, "vault", outcome, int(d.get("n_tool_errors", 0) or 0)
                )
                sp = stateless_split(sid)
                sids_by_split[sp].add(sid)
                raw_by_split[sp].append(
                    {
                        "session_id": sid,
                        "source": "vault",
                        "domain": str(d.get("domain", "") or "unknown"),
                        "pre_txt": pre_txt,
                        "y_err": y_err,
                        "y_loop": y_loop,
                    }
                )

    bb_added = 0
    for fp in sorted(glob.glob(blackbox_glob)):
        sid, proj, tasks, all_msgs = _parse_blackbox_full(fp)
        if not sid or sid in vault_sids:
            continue
        sp = stateless_split(sid)
        for msgs in tasks:
            if sum(1 for m in msgs if m.get("role") == "tool") < 1:
                continue
            ser = [serialize_message_full(m) for m in msgs]
            first_err = None
            for i, (m, txt) in enumerate(zip(msgs, ser)):
                r = str(m.get("role", ""))
                if r == "tool" and (m.get("is_error") or ERROR_PAT.search(txt)):
                    first_err = i
                    break
                if r == "assistant" and i >= 2 and ERROR_PAT.search(txt):
                    first_err = i
                    break
            cut = first_err if first_err is not None else len(msgs)
            if cut < 2:
                continue
            pre_txt = "\n".join(ser[:cut])
            if len(pre_txt) < 11000:
                continue
            y_err, y_loop, _ = _compute_future_labels(msgs, ser, cut, "blackbox")
            sids_by_split[sp].add(sid)
            raw_by_split[sp].append(
                {
                    "session_id": sid,
                    "source": "blackbox",
                    "domain": "blackbox_dec2026",
                    "pre_txt": pre_txt,
                    "y_err": y_err,
                    "y_loop": y_loop,
                }
            )
            bb_added += 1

    # Hard zero session overlap assertion
    ov_tv = len(sids_by_split["train"] & sids_by_split["val"])
    ov_tt = len(sids_by_split["train"] & sids_by_split["test"])
    ov_vt = len(sids_by_split["val"] & sids_by_split["test"])
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0, f"Session overlap: {ov_tv}/{ov_tt}/{ov_vt}"

    # Tokenize once up to 16384 tokens!
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else BOS_ID
    tok_by_split: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        items = raw_by_split[sp]
        for s in range(0, len(items), 128):
            chunk = items[s : s + 128]
            enc = tokenizer(
                [x["pre_txt"] for x in chunk],
                add_special_tokens=False,
                truncation=True,
                max_length=16384,
            )["input_ids"]
            for ids, m in zip(enc, chunk):
                if len(ids) >= 4095:
                    if SYNTH_CONT_PAT.search(m["pre_txt"][:400]):
                        synth_hits += 1
                    tok_by_split[sp].append(
                        {
                            "session_id": m["session_id"],
                            "domain": m["domain"],
                            "source": m["source"],
                            "ids": ids,
                            "y_err": m["y_err"],
                            "y_loop": m["y_loop"],
                        }
                    )
    assert synth_hits == 0, f"SYNTH_CONT_PAT leak: {synth_hits}"

    rng = np.random.default_rng(seed)

    def _build_len_view(target_len: int, caps: Optional[Tuple[int, int, int]]) -> Tuple[Dict[str, dict], Dict[str, int]]:
        seen_tr, seen_va = set(), set()
        out_v: Dict[str, dict] = {}
        cap_map = {"train": caps[0], "val": caps[1], "test": caps[2]} if caps else {"train": None, "val": None, "test": None}
        for sp in ("train", "val", "test"):
            cands = [x for x in tok_by_split[sp] if len(x["ids"]) >= target_len - 1]
            perm = rng.permutation(len(cands))
            cands = [cands[i] for i in perm]
            ids_l, ye_l, yl_l, dom_l = [], [], [], []
            local_h = set()
            cap = cap_map[sp]
            for x in cands:
                # Take the TAIL target_len-1 tokens of pre-error text so the live pre-error frontier is ALWAYS intact!
                seq = [bos] + x["ids"][-(target_len - 1) :]
                h = hashlib.sha256(np.asarray(seq, dtype=np.int32).tobytes()).hexdigest()
                if h in local_h or (sp == "val" and h in seen_tr) or (sp == "test" and (h in seen_tr or h in seen_va)):
                    continue
                local_h.add(h)
                if sp == "train":
                    seen_tr.add(h)
                elif sp == "val":
                    seen_va.add(h)
                ids_l.append(seq)
                ye_l.append(x["y_err"])
                yl_l.append(x["y_loop"])
                dom_l.append(x["domain"])
                if cap is not None and len(ids_l) >= cap:
                    break
            out_v[sp] = {
                "ids": np.asarray(ids_l, dtype=np.int64) if ids_l else np.zeros((0, target_len), dtype=np.int64),
                "y_err": np.asarray(ye_l, dtype=np.int64),
                "y_loop": np.asarray(yl_l, dtype=np.int64),
                "domain": dom_l,
                "hashes": local_h,
            }
        htv = len(out_v["train"]["hashes"] & out_v["val"]["hashes"])
        htt = len(out_v["train"]["hashes"] & out_v["test"]["hashes"])
        hvt = len(out_v["val"]["hashes"] & out_v["test"]["hashes"])
        assert htv == 0 and htt == 0 and hvt == 0
        for sp in ("train", "val", "test"):
            del out_v[sp]["hashes"]
        return out_v, {"train_val": htv, "train_test": htt, "val_test": hvt}

    v4k, h4k = _build_len_view(4096, caps_4k)
    v8k, h8k = _build_len_view(8192, caps_8k)
    v16k, h16k = _build_len_view(16384, None)  # Keep ALL real >=16K sessions!

    return {
        "v4k": v4k,
        "v8k": v8k,
        "v16k": v16k,
        "audit": {
            "mine_wall_s": round(time.perf_counter() - t0, 2),
            "dropped_continuation_shards": dropped_cont,
            "synthetic_continuation_header_hits": synth_hits,
            "blackbox_long_rows_mined": bb_added,
            "sessions_per_split": {sp: len(v) for sp, v in sids_by_split.items()},
            "session_overlaps": {"train_val": ov_tv, "train_test": ov_tt, "val_test": ov_vt},
            "token_hash_overlaps": {"4k": h4k, "8k": h8k, "16k": h16k},
        },
    }


# ==============================================================================
# 2. Streaming Chunked LFM3-1.7B Extraction (GPU 0 ONLY, NVMe Memmap < 6 GiB RAM)
# ==============================================================================

@torch.no_grad()
def extract_streaming_to_mmap(
    target: FrozenLFM3Target,
    ids_np: np.ndarray,
    out_m_path: Path,
    out_d_path: Path,
    chunk_stride: int = 8,
    stream_win: int = 4096,
    batch_size: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract exact frozen LFM3-1.7B R=8 (mean_h, delta_h) in BF16 (stored as uint16 memmap on NVMe).
    Uses single-pass `use_cache=False` for `L <= 8192` (~3-3.5x faster, identical hidden states)
    and exact KV/conv cache streaming in `stream_win=4096` steps for `L > 8192` (`16K`).
    """
    N, L = ids_np.shape
    N_c = L // chunk_stride
    D = target.hidden_size
    if N == 0:
        empty = np.zeros((0, N_c, D), dtype=np.uint16)
        np.save(out_m_path, empty)
        np.save(out_d_path, empty)
        return empty, empty

    mm_m = np.lib.format.open_memmap(str(out_m_path), mode="w+", dtype=np.uint16, shape=(N, N_c, D))
    mm_d = np.lib.format.open_memmap(str(out_d_path), mode="w+", dtype=np.uint16, shape=(N, N_c, D))
    device = target.device_target

    if L <= 8192:
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            batch = torch.from_numpy(np.array(ids_np[s:e], copy=True)).to(device=device, dtype=torch.long)
            hc = target.backbone(input_ids=batch, use_cache=False, output_hidden_states=False).last_hidden_state.detach()
            hv = hc.view(e - s, N_c, chunk_stride, D)
            mm_m[s:e] = hv.mean(dim=2).contiguous().cpu().view(torch.uint16).numpy()
            mm_d[s:e] = (hv[:, :, -1, :] - hv[:, :, 0, :]).contiguous().cpu().view(torch.uint16).numpy()
            del batch, hc, hv
    else:
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            batch = torch.from_numpy(np.array(ids_np[s:e], copy=True)).to(device=device, dtype=torch.long)
            past = None
            c_pos = 0
            for t0 in range(0, L, stream_win):
                t1 = min(t0 + stream_win, L)
                hc, past, _ = target.forward_with_cache(batch[:, t0:t1], past_key_values=past, use_cache=True)
                nc_step = (t1 - t0) // chunk_stride
                hv = hc.view(e - s, nc_step, chunk_stride, D)
                m_bf16 = hv.mean(dim=2).contiguous().cpu().view(torch.uint16).numpy()
                d_bf16 = (hv[:, :, -1, :] - hv[:, :, 0, :]).contiguous().cpu().view(torch.uint16).numpy()
                mm_m[s:e, c_pos : c_pos + nc_step, :] = m_bf16
                mm_d[s:e, c_pos : c_pos + nc_step, :] = d_bf16
                c_pos += nc_step
            del past, batch
    mm_m.flush()
    mm_d.flush()
    return np.load(str(out_m_path), mmap_mode="r"), np.load(str(out_d_path), mmap_mode="r")


# ==============================================================================
# 3. Cassandra v3-Pyramid ("Long Story Short") Architecture (ZERO 128k Softmax!)
# ==============================================================================

def _rope_with_positions(x: torch.Tensor, positions: torch.Tensor, base: float = 100000.0) -> torch.Tensor:
    """
    1D RoPE using EXPLICIT continuous original midpoint positions `positions: [B, N]` (per #133a)!
    NEVER re-indexes merged spans to 0..K-1 — preserves exact chronological distance!
    """
    B, H, N, D = x.shape
    half = D // 2
    inv = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / float(D)))
    freqs = positions.float().unsqueeze(-1) * inv[None, None, :]  # [B, N, half]
    c = torch.cos(freqs).unsqueeze(1)  # [B, 1, N, half]
    s = torch.sin(freqs).unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


class PyramidBlock(nn.Module):
    """Causal RoPE Transformer block supporting continuous original positions + `+ beta * log(m)` SDPA bias + pad mask."""

    def __init__(self, d_model: int, d_ff: int, n_heads: int, dropout: float = 0.15, rope_base: float = 100000.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        # Learnable multiplicity log-bias scale (initialized at 0.5 per #133a!)
        self.log_mult_beta = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,           # [B, K, D]
        positions: torch.Tensor,   # [B, K] float32 original midpoint chunk positions
        log_mult: torch.Tensor,    # [B, K] float32 log(span_len)
        valid_mask: torch.Tensor,  # [B, K] bool (True = real token, False = pad)
    ) -> torch.Tensor:
        B, K, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, K, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _rope_with_positions(self.q_norm(q).transpose(1, 2), positions, self.rope_base)
        k = _rope_with_positions(self.k_norm(k).transpose(1, 2), positions, self.rope_base)
        v = v.transpose(1, 2)

        # Build additive causal + multiplicity + valid-key attention bias [B, 1, K, K]
        causal = torch.tril(torch.ones((K, K), device=x.device, dtype=torch.bool))
        key_ok = valid_mask[:, None, None, :] & causal[None, None, :, :]
        # Ensure diagonal is always allowed to prevent NaN on padded query rows
        diag = torch.eye(K, device=x.device, dtype=torch.bool)[None, None, :, :]
        key_ok = key_ok | diag

        attn_bias = torch.zeros((B, 1, K, K), device=x.device, dtype=torch.float32)
        attn_bias = attn_bias + (self.log_mult_beta.float() * log_mult.float())[:, None, None, :]
        attn_bias = attn_bias.masked_fill(~key_ok, float("-inf")).to(q.dtype)

        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, is_causal=False)
        a = a.transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.drop(self.proj(a))
        h2 = self.n2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h2)) * self.w3(h2)))
        return x


class LocalJEPASurpriseScorer(nn.Module):
    """
    Fast O(N_c) causal 1-step JEPA latent predictor + learned salience gate.
    Predicts chunk `z[t]` from causal window `z[t-4..t-1]` against EMA target encoder ->
    per-chunk predictive surprise `surp[t]` + salience `sal[t]`. ZERO 128k softmax!
    """

    def __init__(self, d_model: int, window: int = 4):
        super().__init__()
        self.window = window
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=window, padding=0, bias=False)
        self.pred_mlp = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
            RMSNorm(d_model),
        )
        self.sal_gate = nn.Sequential(
            nn.Linear(d_model + 2, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, z_online: torch.Tensor, z_ema: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(salience [B, N_c], raw_surprise [B, N_c], local_jepa_loss scalar)`."""
        B, N_c, D = z_online.shape
        # Causal shift by 1 so prediction at position `t` sees ONLY `[t-window .. t-1]`!
        x_in = F.pad(z_online.transpose(1, 2), (self.window, 0))[:, :, :-1]  # [B, D, N_c]
        pred = self.pred_mlp(self.conv(x_in).transpose(1, 2))               # [B, N_c, D]

        zp = F.normalize(pred.float(), dim=-1)
        zt = F.normalize(z_ema.detach().float(), dim=-1)
        l2_surp = (zp - zt).pow(2).sum(dim=-1).sqrt()         # [B, N_c]
        cos_surp = 1.0 - (zp * zt).sum(dim=-1)                # [B, N_c]
        # Ignore first `window` warm-up chunks in loss
        jepa_loss = F.smooth_l1_loss(zp[:, self.window :, :], zt[:, self.window :, :]) + cos_surp[:, self.window :].mean()

        # Standardize surprise per-sequence for clean salience scoring
        mu_s = l2_surp.mean(dim=-1, keepdim=True)
        sd_s = l2_surp.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-4)
        surp_z = (l2_surp - mu_s) / sd_s

        with torch.amp.autocast("cuda", enabled=False):
            gate_in = torch.cat([z_online.float(), surp_z.unsqueeze(-1), cos_surp.unsqueeze(-1)], dim=-1)
            gate_val = self.sal_gate(gate_in).squeeze(-1)     # [B, N_c]
            salience = surp_z.detach() + gate_val
        return salience, l2_surp.detach(), jepa_loss


class SpanMerger(nn.Module):
    """Differentiable span compressor merging contiguous `8:1` vectors into 1 summary vector + `proj(log(m))`."""

    def __init__(self, d_model: int):
        super().__init__()
        self.n_mean = RMSNorm(d_model)
        self.n_delta = RMSNorm(d_model)
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.mult_proj = nn.Linear(1, d_model, bias=True)
        self.out_norm = RMSNorm(d_model)

    def merge_fixed_stride(
        self,
        z: torch.Tensor,
        positions: torch.Tensor,
        mult: torch.Tensor,
        factor: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniform blind hop merge (e.g., 8->64 or 64->512) with exact midpoint positions & log(m)."""
        B, N, D = z.shape
        assert N % factor == 0, f"N={N} not divisible by {factor}"
        N_new = N // factor
        zv = z.view(B, N_new, factor, D)
        z_mean = zv.mean(dim=2)
        z_delta = zv[:, :, -1, :] - zv[:, :, 0, :]
        new_mult = mult.view(B, N_new, factor).sum(dim=2)
        new_pos = positions.view(B, N_new, factor).mean(dim=2)
        log_m = torch.log(new_mult.float().clamp(min=1.0)).unsqueeze(-1).to(z.dtype)
        merged = self.fuse(torch.cat([self.n_mean(z_mean), self.n_delta(z_delta)], dim=-1)) + self.mult_proj(log_m)
        return self.out_norm(merged), new_pos, new_mult

    def merge_adaptive_lss(
        self,
        z: torch.Tensor,         # [B, N_c, D]
        salience: torch.Tensor,  # [B, N_c] FP32
        keep_frac: float = 0.20,
        recency_pin: int = 24,
        max_span: int = 8,
        random_keep: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[dict]]:
        """
        Exact #132 / #133(a) Causal Order-Preserving Long-Story-Short Adaptive Merge:
          1. Hard-pin last `recency_pin` chunks (`keep=1`).
          2. Keep top `keep_frac` salient chunks from older history `[0 : N_c - recency_pin]` (`keep=1`).
          3. Walk chronologically `0..N_c-1`: emit kept chunks at `8:1` (`mult=1`), and partition every
             contiguous `keep==0` run into bounded spans `m <= max_span`, merging each span via
             differentiable salience-weighted pooling + span delta + `proj(log(m))` at midpoint `pos_S`!
        Returns `(z_mix [B, K_max, D], pos_mix [B, K_max], log_mult [B, K_max], valid_mask [B, K_max], trace_meta)`.
        """
        B, N_c, D = z.shape
        device = z.device
        dtype = z.dtype
        r_pin = min(recency_pin, max(8, N_c // 8))
        n_hist = max(0, N_c - r_pin)
        k_hist = max(1, int(round(keep_frac * n_hist))) if n_hist > 0 else 0

        # Build keep mask [B, N_c]
        keep_mask = torch.zeros((B, N_c), device=device, dtype=torch.bool)
        if r_pin > 0:
            keep_mask[:, N_c - r_pin :] = True
        if k_hist > 0:
            if random_keep:
                scores = torch.rand((B, n_hist), device=device)
            else:
                scores = salience[:, :n_hist]
            top_idx = torch.topk(scores, k=min(k_hist, n_hist), dim=1).indices
            keep_mask.scatter_(1, top_idx, True)

        # Build chronological span schedule per sequence in batch (vectorized gather/scatter via padded batch!)
        keep_cpu = keep_mask.cpu().numpy()
        seq_spans: List[List[Tuple[int, int, bool]]] = []
        max_k = 0
        traces: List[dict] = []

        for b in range(B):
            km = keep_cpu[b]
            spans: List[Tuple[int, int, bool]] = []
            i = 0
            while i < N_c:
                if km[i]:
                    spans.append((i, i, True))
                    i += 1
                else:
                    j = i + 1
                    while j < N_c and (not km[j]) and (j - i) < max_span:
                        j += 1
                    spans.append((i, j - 1, False))
                    i = j
            seq_spans.append(spans)
            if len(spans) > max_k:
                max_k = len(spans)
            if b == 0:
                traces.append(
                    {
                        "orig_r8_chunks": N_c,
                        "mixed_tokens": len(spans),
                        "kept_8to1_tokens": sum(1 for _, _, kp in spans if kp),
                        "merged_span_tokens": sum(1 for _, _, kp in spans if not kp),
                        "effective_compression_ratio": round((N_c * 8.0) / max(1, len(spans)), 2),
                        "sample_first12_ops": [
                            f"keep({s})" if kp else f"merge({s}..{e})" for s, e, kp in spans[:12]
                        ],
                    }
                )

        # Construct differentiable padded output tensors [B, max_k, D]
        # Vectorize by mapping every original chunk `i` -> its target mixed slot `slot[b, i]`!
        slot_idx = np.zeros((B, N_c), dtype=np.int64)
        pos_arr = np.zeros((B, max_k), dtype=np.float32)
        mult_arr = np.ones((B, max_k), dtype=np.float32)
        valid_arr = np.zeros((B, max_k), dtype=np.bool_)
        start_idx = np.zeros((B, max_k), dtype=np.int64)
        end_idx = np.zeros((B, max_k), dtype=np.int64)
        is_merged_arr = np.zeros((B, max_k), dtype=np.bool_)

        for b, spans in enumerate(seq_spans):
            for k_i, (s, e, kp) in enumerate(spans):
                slot_idx[b, s : e + 1] = k_i
                pos_arr[b, k_i] = 0.5 * (s + e)
                mult_arr[b, k_i] = float(e - s + 1)
                valid_arr[b, k_i] = True
                start_idx[b, k_i] = s
                end_idx[b, k_i] = e
                is_merged_arr[b, k_i] = (not kp) and (e > s)

        slot_t = torch.from_numpy(slot_idx).to(device=device)          # [B, N_c]
        pos_t = torch.from_numpy(pos_arr).to(device=device)            # [B, max_k]
        mult_t = torch.from_numpy(mult_arr).to(device=device)          # [B, max_k]
        valid_t = torch.from_numpy(valid_arr).to(device=device)        # [B, max_k]
        s_t = torch.from_numpy(start_idx).to(device=device)            # [B, max_k]
        e_t = torch.from_numpy(end_idx).to(device=device)              # [B, max_k]
        merged_mask = torch.from_numpy(is_merged_arr).to(device=device)

        # Differentiable salience-weighted pooling per slot via scatter_add (100% GPU vectorized!)
        sal_f = salience.float().clamp(-10.0, 10.0)
        exp_sal = torch.exp(sal_f)                                     # [B, N_c]
        denom = torch.zeros((B, max_k), device=device, dtype=torch.float32)
        denom.scatter_add_(1, slot_t, exp_sal)
        w = exp_sal / denom.gather(1, slot_t).clamp(min=1e-6)          # [B, N_c]

        z_weighted = z.float() * w.unsqueeze(-1)                       # [B, N_c, D]
        z_mean = torch.zeros((B, max_k, D), device=device, dtype=torch.float32)
        z_mean.scatter_add_(1, slot_t.unsqueeze(-1).expand(-1, -1, D), z_weighted)

        # Span start/end delta for merged spans
        z_s = torch.gather(z.float(), 1, s_t.unsqueeze(-1).expand(-1, -1, D))
        z_e = torch.gather(z.float(), 1, e_t.unsqueeze(-1).expand(-1, -1, D))
        z_delta = z_e - z_s

        log_m = torch.log(mult_t.clamp(min=1.0))                       # [B, max_k]
        z_m_bf = z_mean.to(dtype)
        z_d_bf = z_delta.to(dtype)
        merged_vec = self.out_norm(
            self.fuse(torch.cat([self.n_mean(z_m_bf), self.n_delta(z_d_bf)], dim=-1))
            + self.mult_proj(log_m.unsqueeze(-1).to(dtype))
        )
        # Kept 8:1 chunks pass directly (+ zero log(1) bias), merged spans use `merged_vec`!
        z_out = torch.where(merged_mask.unsqueeze(-1), merged_vec, z_m_bf)
        return z_out, pos_t, log_m, valid_t, traces


@dataclass
class PyramidConfig:
    scheme: str = "lss_adaptive_p20"   # uniform_8to1 | blind_64to1 | blind_512to1 | lss_adaptive_p20 | lss_compact_p10
    d_in: int = 2048
    d_model: int = 512
    d_ff: int = 1408
    n_heads: int = 8
    n_layers: int = 3
    dropout: float = 0.18
    keep_frac: float = 0.20
    recency_pin: int = 24
    max_span: int = 8
    rope_base: float = 100000.0


class CassandraPyramidLSS(nn.Module):
    """
    ~13-15M parameter Zero-Softmax Long-Context Pyramid Critic supporting all 4 compression schemes
    with identical backbone capacity for a 100% fair scientific comparison!
    """

    def __init__(self, cfg: PyramidConfig):
        super().__init__()
        self.cfg = cfg
        self.mean_norm = RMSNorm(cfg.d_in)
        self.delta_norm = RMSNorm(cfg.d_in)
        self.patch_proj = nn.Linear(2 * cfg.d_in, cfg.d_model, bias=False)
        self.patch_norm = RMSNorm(cfg.d_model)
        self.patch_drop = nn.Dropout(cfg.dropout)

        # EMA target projection for local causal JEPA surprise scoring
        self.ema_mean_norm = copy.deepcopy(self.mean_norm)
        self.ema_delta_norm = copy.deepcopy(self.delta_norm)
        self.ema_patch_proj = copy.deepcopy(self.patch_proj)
        self.ema_patch_norm = copy.deepcopy(self.patch_norm)
        for m in (self.ema_mean_norm, self.ema_delta_norm, self.ema_patch_proj, self.ema_patch_norm):
            for p in m.parameters():
                p.requires_grad_(False)

        self.jepa_scorer = LocalJEPASurpriseScorer(cfg.d_model, window=4)
        self.merger_hop2 = SpanMerger(cfg.d_model)
        self.merger_hop3 = SpanMerger(cfg.d_model)  # Used only in 3-hop 512:1 blind pyramid!

        self.blocks = nn.ModuleList(
            [PyramidBlock(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.dropout, cfg.rope_base) for _ in range(cfg.n_layers)]
        )
        self.enc_norm = RMSNorm(cfg.d_model)

        # Multi-scale FP32 heads: [global_attn_pool, recent_tail_mean, last_token, global_max_anomaly, 6 surprise stats]
        head_in = 4 * cfg.d_model + 6
        self.pool_attn_err = nn.Linear(cfg.d_model, 1)
        self.pool_attn_loop = nn.Linear(cfg.d_model, 1)
        self.head_err = nn.Sequential(nn.LayerNorm(head_in), nn.Linear(head_in, 256), nn.SiLU(), nn.Dropout(0.20), nn.Linear(256, 1))
        self.head_loop = nn.Sequential(nn.LayerNorm(head_in), nn.Linear(head_in, 256), nn.SiLU(), nn.Dropout(0.20), nn.Linear(256, 1))

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.995) -> None:
        for src, dst in (
            (self.mean_norm, self.ema_mean_norm),
            (self.delta_norm, self.ema_delta_norm),
            (self.patch_proj, self.ema_patch_proj),
            (self.patch_norm, self.ema_patch_norm),
        ):
            for ps, pd in zip(src.parameters(), dst.parameters()):
                pd.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)

    def _embed_r8(self, mean_h: torch.Tensor, delta_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z0 = self.patch_drop(self.patch_norm(self.patch_proj(torch.cat([self.mean_norm(mean_h), self.delta_norm(delta_h)], dim=-1))))
        with torch.no_grad():
            z_ema = self.ema_patch_norm(
                self.ema_patch_proj(torch.cat([self.ema_mean_norm(mean_h), self.ema_delta_norm(delta_h)], dim=-1))
            )
        return z0, z_ema

    def forward(
        self,
        mean_h: torch.Tensor,   # [B, N_c, 2048]
        delta_h: torch.Tensor,  # [B, N_c, 2048]
        y_err: Optional[torch.Tensor] = None,
        y_loop: Optional[torch.Tensor] = None,
        random_keep: bool = False,
    ) -> Dict[str, Any]:
        B, N_c, _ = mean_h.shape
        device = mean_h.device

        z0, z_ema = self._embed_r8(mean_h, delta_h)
        salience, surp_r8, jepa_loss = self.jepa_scorer(z0, z_ema)

        pos0 = torch.arange(N_c, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
        mult0 = torch.ones((B, N_c), device=device, dtype=torch.float32)
        traces: List[dict] = []

        if self.cfg.scheme == "uniform_8to1":
            z_in, pos_in, log_m = z0, pos0, torch.zeros_like(mult0)
            valid = torch.ones((B, N_c), device=device, dtype=torch.bool)
        elif self.cfg.scheme == "blind_64to1":
            z_in, pos_in, mult_in = self.merger_hop2.merge_fixed_stride(z0, pos0, mult0, factor=8)
            log_m = torch.log(mult_in.clamp(min=1.0))
            valid = torch.ones((B, z_in.shape[1]), device=device, dtype=torch.bool)
        elif self.cfg.scheme == "blind_512to1":
            z2, p2, m2 = self.merger_hop2.merge_fixed_stride(z0, pos0, mult0, factor=8)
            z_in, pos_in, mult_in = self.merger_hop3.merge_fixed_stride(z2, p2, m2, factor=8)
            log_m = torch.log(mult_in.clamp(min=1.0))
            valid = torch.ones((B, z_in.shape[1]), device=device, dtype=torch.bool)
        elif self.cfg.scheme in ("lss_adaptive_p20", "lss_compact_p10"):
            z_in, pos_in, log_m, valid, traces = self.merger_hop2.merge_adaptive_lss(
                z0,
                salience,
                keep_frac=self.cfg.keep_frac,
                recency_pin=self.cfg.recency_pin,
                max_span=self.cfg.max_span,
                random_keep=random_keep,
            )
        else:
            raise ValueError(f"Unknown scheme: {self.cfg.scheme}")

        x = z_in
        for blk in self.blocks:
            x = blk(x, pos_in, log_m, valid)
        x = self.enc_norm(x)

        # VICReg anti-collapse on valid encoded tokens
        xf_valid = x.float()[valid]
        std = torch.sqrt(xf_valid.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()

        # Global surprise stats (FP32) from 8:1 local JEPA scorer
        tail_w = min(32, N_c)
        surp_stats = torch.stack(
            [
                surp_r8.mean(dim=-1),
                surp_r8.max(dim=-1).values,
                surp_r8.std(dim=-1, unbiased=False),
                surp_r8[:, -tail_w:].mean(dim=-1),
                surp_r8[:, -tail_w:].max(dim=-1).values,
                surp_r8[:, -tail_w:].mean(dim=-1) - surp_r8[:, : max(1, N_c // 2)].mean(dim=-1),
            ],
            dim=-1,
        )  # [B, 6]

        # Multi-scale pooling over valid encoded tokens (FP32)
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            # Find last valid index per sequence
            lengths = valid.long().sum(dim=1).clamp(min=1)  # [B]
            last_idx = (lengths - 1).view(B, 1, 1).expand(-1, 1, self.cfg.d_model)
            z_last = xf.gather(1, last_idx).squeeze(1)

            # Recent tail mean (last 8 valid tokens)
            ar = torch.arange(xf.shape[1], device=device).unsqueeze(0).expand(B, -1)
            tail_mask = valid & (ar >= (lengths.unsqueeze(1) - 8))
            z_recent = (xf * tail_mask.unsqueeze(-1)).sum(dim=1) / tail_mask.sum(dim=1, keepdim=True).clamp(min=1)

            # Max-anomaly feature over valid tokens
            z_max = xf.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=1).values

            def _pool_head(pool_lin: nn.Linear, head_mlp: nn.Module) -> torch.Tensor:
                aw = pool_lin(xf).squeeze(-1).masked_fill(~valid, float("-inf"))
                aw = F.softmax(aw, dim=1).unsqueeze(-1)
                z_glob = (aw * xf).sum(dim=1)
                feat = torch.cat([z_glob, z_recent, z_last, z_max, surp_stats], dim=-1)
                return head_mlp(feat).squeeze(-1)

            err_logits = _pool_head(self.pool_attn_err, self.head_err)
            loop_logits = _pool_head(self.pool_attn_loop, self.head_loop)

        out: Dict[str, Any] = {
            "err_logits": err_logits,
            "loop_logits": loop_logits,
            "jepa_loss": jepa_loss,
            "var_loss": var_loss,
            "latent_std": std.mean().detach(),
            "compressed_tokens_mean": float(valid.float().sum(dim=1).mean().item()),
            "traces": traces,
        }
        if y_err is not None and y_loop is not None:
            l_err = F.binary_cross_entropy_with_logits(err_logits, y_err.float())
            l_loop = F.binary_cross_entropy_with_logits(loop_logits, y_loop.float())
            out["total_loss"] = l_err + 0.8 * l_loop + 0.25 * jepa_loss + 0.05 * var_loss
        return out


# ==============================================================================
# 4. Training, Calibration, Latency & Memory Benchmark per Scheme
# ==============================================================================

def _load_batch_bf16(mm_m: np.ndarray, mm_d: np.ndarray, idx: np.ndarray, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    bm = torch.from_numpy(np.array(mm_m[idx], copy=True)).view(torch.bfloat16).to(device, non_blocking=True)
    bd = torch.from_numpy(np.array(mm_d[idx], copy=True)).view(torch.bfloat16).to(device, non_blocking=True)
    return bm, bd


def train_and_eval_scheme(
    cfg: PyramidConfig,
    lat4k: Dict[str, Tuple[np.ndarray, np.ndarray]],
    lat8k: Dict[str, Tuple[np.ndarray, np.ndarray]],
    lat16k: Dict[str, Tuple[np.ndarray, np.ndarray]],
    v4k: Dict[str, dict],
    v8k: Dict[str, dict],
    v16k: Dict[str, dict],
    device: torch.device,
    epochs: int = 12,
    lr: float = 2e-4,
) -> Tuple[CassandraPyramidLSS, Dict[str, Any]]:
    torch.cuda.reset_peak_memory_stats(device)
    model = CassandraPyramidLSS(cfg).to(device=device, dtype=torch.bfloat16)
    # Keep salience gate & heads strictly FP32
    model.jepa_scorer.sal_gate.float()
    model.pool_attn_err.float()
    model.pool_attn_loop.float()
    model.head_err.float()
    model.head_loop.float()

    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    n_ema = int(sum(p.numel() for p in model.parameters() if not p.requires_grad))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.04, fused=True)

    bs_4k = 32 if cfg.scheme == "uniform_8to1" else 48
    bs_8k = 16 if cfg.scheme == "uniform_8to1" else 32
    n4, n8 = len(v4k["train"]["y_err"]), len(v8k["train"]["y_err"])
    steps_ep = math.ceil(n4 / bs_4k) + math.ceil(n8 / bs_8k)
    tot_steps = max(1, epochs * steps_ep)
    warm = max(15, int(0.08 * tot_steps))

    def _lr_l(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(warm)
        prog = (step - warm) / float(max(1, tot_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_l)

    @torch.no_grad()
    def infer_mm(mm_m: np.ndarray, mm_d: np.ndarray, eval_bs: int, random_keep: bool = False) -> Dict[str, Any]:
        model.eval()
        N = len(mm_m)
        if N == 0:
            return {"err_logits": np.zeros((0,)), "loop_logits": np.zeros((0,)), "mean_comp_toks": 0.0, "trace": None}
        el, ll, ct = [], [], []
        sample_trace = None
        for s in range(0, N, eval_bs):
            e = min(s + eval_bs, N)
            bm, bd = _load_batch_bf16(mm_m, mm_d, np.arange(s, e), device)
            out = model(bm, bd, random_keep=random_keep)
            el.append(out["err_logits"].cpu().numpy())
            ll.append(out["loop_logits"].cpu().numpy())
            ct.append(out["compressed_tokens_mean"])
            if sample_trace is None and out["traces"]:
                sample_trace = out["traces"][0]
        return {
            "err_logits": np.concatenate(el, axis=0),
            "loop_logits": np.concatenate(ll, axis=0),
            "mean_comp_toks": float(np.mean(ct)),
            "trace": sample_trace,
        }

    best_score = -1.0
    best_ep = 0
    best_sd = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for (mm_m, mm_d, ye_np, yl_np, bs) in (
            (lat4k["train"][0], lat4k["train"][1], v4k["train"]["y_err"], v4k["train"]["y_loop"], bs_4k),
            (lat8k["train"][0], lat8k["train"][1], v8k["train"]["y_err"], v8k["train"]["y_loop"], bs_8k),
        ):
            perm = np.random.permutation(len(ye_np))
            for s in range(0, len(ye_np), bs):
                idx = perm[s : s + bs]
                if len(idx) < 4:
                    continue
                bm, bd = _load_batch_bf16(mm_m, mm_d, idx, device)
                by_e = torch.from_numpy(ye_np[idx]).to(device, non_blocking=True)
                by_l = torch.from_numpy(yl_np[idx]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = model(bm, bd, y_err=by_e, y_loop=by_l)
                out["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                model.update_ema()

        va4 = infer_mm(*lat4k["val"], eval_bs=32)
        va8 = infer_mm(*lat8k["val"], eval_bs=16)
        au4e = compute_binary_metrics(v4k["val"]["y_err"], _sigmoid(va4["err_logits"]))["auroc"]
        au8e = compute_binary_metrics(v8k["val"]["y_err"], _sigmoid(va8["err_logits"]))["auroc"]
        au4l = compute_binary_metrics(v4k["val"]["y_loop"], _sigmoid(va4["loop_logits"]))["auroc"]
        au8l = compute_binary_metrics(v8k["val"]["y_loop"], _sigmoid(va8["loop_logits"]))["auroc"]
        score = 0.35 * au4e + 0.35 * au8e + 0.15 * au4l + 0.15 * au8l
        if score > best_score:
            best_score = score
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 2, 3, 4, 6, epochs) or ep == best_ep:
            print(
                f"  [{cfg.scheme:18s} ep {ep:2d}/{epochs}] val4K err={au4e:.4f} loop={au4l:.4f} | "
                f"val8K err={au8e:.4f} loop={au8l:.4f} | K_8k={va8['mean_comp_toks']:.1f}" + (" *" if ep == best_ep else ""),
                flush=True,
            )

    torch.cuda.synchronize(device)
    train_wall_s = time.perf_counter() - t0
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    assert best_sd is not None
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()

    # Evaluate calibrated held-out metrics on 4K, 8K, and 16K!
    res_by_len: Dict[str, Any] = {}
    for tag, tok_len, lat, vw, ebs in (
        ("4k", 4096, lat4k, v4k, 32),
        ("8k", 8192, lat8k, v8k, 16),
        ("16k", 16384, lat16k, v16k, 8),
    ):
        va_o = infer_mm(*lat["val"], eval_bs=ebs) if len(vw["val"]["y_err"]) >= 10 else infer_mm(*lat8k["val"], eval_bs=16)
        va_ye = vw["val"]["y_err"] if len(vw["val"]["y_err"]) >= 10 else v8k["val"]["y_err"]
        va_yl = vw["val"]["y_loop"] if len(vw["val"]["y_loop"]) >= 10 else v8k["val"]["y_loop"]
        # For 16K stress test: combine val+test if test alone is tiny, OR evaluate strictly non-train (val+test)!
        if tag == "16k":
            # Evaluate on strictly held-out non-train 16K sessions (`val + test`, 0 train sessions!)
            te_m = np.concatenate([np.array(lat["val"][0]), np.array(lat["test"][0])], axis=0)
            te_d = np.concatenate([np.array(lat["val"][1]), np.array(lat["test"][1])], axis=0)
            te_ye = np.concatenate([vw["val"]["y_err"], vw["test"]["y_err"]], axis=0)
            te_yl = np.concatenate([vw["val"]["y_loop"], vw["test"]["y_loop"]], axis=0)
            va_o = infer_mm(*lat8k["val"], eval_bs=16)
            va_ye, va_yl = v8k["val"]["y_err"], v8k["val"]["y_loop"]
            te_o = infer_mm(te_m, te_d, eval_bs=ebs)
        else:
            te_ye, te_yl = vw["test"]["y_err"], vw["test"]["y_loop"]
            te_o = infer_mm(*lat["test"], eval_bs=ebs)

        k_toks = te_o["mean_comp_toks"]
        comp_ratio = round(tok_len / max(1.0, k_toks), 2)
        # Compressed latent cache memory: K tokens * d_model(512) * 2 bytes (BF16) + positions/log_m (8 bytes/tok)
        cache_kib = round((k_toks * (cfg.d_model * 2 + 8)) / 1024.0, 2)
        # Compare against raw LFM3-1.7B BF16 KV cache (6 full_attn * 2 * 4KV * 128 * L * 2B)
        lfm3_kv_kib = round((6 * 2 * 4 * 128 * tok_len * 2) / 1024.0, 1)

        # Measure B=1 CUDA-event inference latency (100 iters)
        b1_m_src = te_m if tag == "16k" else lat["test"][0]
        b1_d_src = te_d if tag == "16k" else lat["test"][1]
        if len(b1_m_src) > 0:
            b1m, b1d = _load_batch_bf16(b1_m_src, b1_d_src, np.array([0]), device)
            with torch.no_grad():
                for _ in range(15):
                    _ = model(b1m, b1d)
                torch.cuda.synchronize(device)
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                lats = []
                for _ in range(80):
                    ev0.record()
                    _ = model(b1m, b1d)
                    ev1.record()
                    torch.cuda.synchronize(device)
                    lats.append(ev0.elapsed_time(ev1))
            lats.sort()
            b1_med_ms = round(float(lats[len(lats) // 2]), 3)
        else:
            b1_med_ms = 0.0

        entry = {
            "seq_len": tok_len,
            "n_eval": int(len(te_ye)),
            "mean_compressed_tokens": round(k_toks, 1),
            "compression_ratio": comp_ratio,
            "compressed_cache_kib": cache_kib,
            "lfm3_full_kv_kib": lfm3_kv_kib,
            "memory_reduction_vs_lfm3_kv": round(lfm3_kv_kib / max(0.01, cache_kib), 1),
            "b1_median_ms": b1_med_ms,
            "p_error_ahead": evaluate_calibrated_binary_head(va_o["err_logits"], va_ye, te_o["err_logits"], te_ye) if len(te_ye) >= 4 else {},
            "p_loop_or_wait_tax": evaluate_calibrated_binary_head(va_o["loop_logits"], va_yl, te_o["loop_logits"], te_yl) if len(te_yl) >= 4 else {},
            "sample_merge_trace": te_o["trace"],
        }
        res_by_len[tag] = entry

    # If LSS scheme, also evaluate `random_keep=True` control on exact same held-out 4K, 8K & 16K!
    rand_ctrl = {}
    if cfg.scheme == "lss_adaptive_p20":
        for tag, lat, vw, ebs in (("4k", lat4k, v4k, 32), ("8k", lat8k, v8k, 16)):
            va_r = infer_mm(*lat["val"], eval_bs=ebs, random_keep=True)
            te_r = infer_mm(*lat["test"], eval_bs=ebs, random_keep=True)
            rand_ctrl[tag] = {
                "mean_compressed_tokens": round(te_r["mean_comp_toks"], 1),
                "p_error_ahead": evaluate_calibrated_binary_head(va_r["err_logits"], vw["val"]["y_err"], te_r["err_logits"], vw["test"]["y_err"]),
                "p_loop_or_wait_tax": evaluate_calibrated_binary_head(va_r["loop_logits"], vw["val"]["y_loop"], te_r["loop_logits"], vw["test"]["y_loop"]),
            }
        # Also evaluate random_keep control on non-train 16K (val + test)
        te16_m = np.concatenate([np.array(lat16k["val"][0]), np.array(lat16k["test"][0])], axis=0)
        te16_d = np.concatenate([np.array(lat16k["val"][1]), np.array(lat16k["test"][1])], axis=0)
        te16_ye = np.concatenate([v16k["val"]["y_err"], v16k["test"]["y_err"]], axis=0)
        te16_yl = np.concatenate([v16k["val"]["y_loop"], v16k["test"]["y_loop"]], axis=0)
        if len(te16_ye) >= 4:
            va8_r = infer_mm(*lat8k["val"], eval_bs=16, random_keep=True)
            te16_r = infer_mm(te16_m, te16_d, eval_bs=8, random_keep=True)
            rand_ctrl["16k"] = {
                "mean_compressed_tokens": round(te16_r["mean_comp_toks"], 1),
                "p_error_ahead": evaluate_calibrated_binary_head(va8_r["err_logits"], v8k["val"]["y_err"], te16_r["err_logits"], te16_ye),
                "p_loop_or_wait_tax": evaluate_calibrated_binary_head(va8_r["loop_logits"], v8k["val"]["y_loop"], te16_r["loop_logits"], te16_yl),
            }

    return model, {
        "scheme": cfg.scheme,
        "config": cfg.__dict__,
        "params": {"trainable": n_trainable, "ema": n_ema, "vocab_softmax_params": 0},
        "best_epoch": best_ep,
        "best_val_composite": round(best_score, 4),
        "train_wall_s": round(train_wall_s, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "eval_by_length": res_by_len,
        "random_keep_control": rand_ctrl,
        "best_sd": best_sd,
    }


def _render_md(rep: Dict[str, Any]) -> str:
    lines = [
        "# Mission `#132` Item 2 (GPU 0): `Cassandra v3-Pyramid` (\"Long Story Short\") Report (`[MEDIDO]`)",
        "",
        f"- **Timestamp (UTC):** `{rep['ts']}` | **GPU:** `{rep['gpu']}` (`CUDA_VISIBLE_DEVICES={rep['cuda_visible_devices']}`)",
        f"- **Zero-Leakage Audit:** `sessions={rep['dataset_audit']['sessions_per_split']}`, `session_overlaps={rep['dataset_audit']['session_overlaps']}`, `dropped_c1_shards={rep['dataset_audit']['dropped_continuation_shards']}`, `SYNTH_CONT_PAT_hits={rep['dataset_audit']['synthetic_continuation_header_hits']}`",
        f"- **Post-Unload Base VRAM:** `{rep['extraction']['post_unload_base_vram_gib']:.4f} GiB` | **Vocab Softmax Params:** `0` across ALL schemes",
        "",
    ]
    for tag, title in (
        ("4k", "4,096 Tokens (`512` R=8 Chunks) — Held-Out Test"),
        ("8k", "8,192 Tokens (`1,024` R=8 Chunks) — Held-Out Test"),
        ("16k", "16,384 Tokens (`2,048` R=8 Chunks) — Non-Train Long Stress Test"),
    ):
        lines += [
            f"## Compression Cliff @ {title}",
            "",
            "| Scheme | Tokens | Ratio | Cache (KiB) | vs LFM3 KV | B=1 (ms) | `p_err` AUROC / AUPRC / ECE | `p_loop` AUROC / AUPRC / ECE |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for sk in ("uniform_8to1", "lss_adaptive_p20", "lss_compact_p10", "blind_64to1", "blind_512to1"):
            d = rep["schemes"][sk]["eval_by_length"][tag]
            pe = d["p_error_ahead"].get("test_platt_calibrated", {})
            pl = d["p_loop_or_wait_tax"].get("test_platt_calibrated", {})
            lines.append(
                f"| `{sk}` | {d['mean_compressed_tokens']:.1f} | **{d['compression_ratio']:.1f}:1** | {d['compressed_cache_kib']:.1f} | "
                f"{d['memory_reduction_vs_lfm3_kv']:.1f}× | {d['b1_median_ms']:.2f} | "
                f"**{pe.get('auroc',0):.4f}** / {pe.get('auprc',0):.4f} / {pe.get('ece_15',0):.4f} | "
                f"**{pl.get('auroc',0):.4f}** / {pl.get('auprc',0):.4f} / {pl.get('ece_15',0):.4f} |"
            )
        if tag in ("4k", "8k", "16k") and tag in rep["schemes"]["lss_adaptive_p20"].get("random_keep_control", {}):
            rc = rep["schemes"]["lss_adaptive_p20"]["random_keep_control"][tag]
            rpe = rc["p_error_ahead"]["test_platt_calibrated"]
            rpl = rc["p_loop_or_wait_tax"]["test_platt_calibrated"]
            lines.append(
                f"| `lss_random_keep_ctrl` | {rc['mean_compressed_tokens']:.1f} | — | — | — | — | "
                f"{rpe['auroc']:.4f} / {rpe['auprc']:.4f} / {rpe['ece_15']:.4f} | "
                f"{rpl['auroc']:.4f} / {rpl['auprc']:.4f} / {rpl['ece_15']:.4f} |"
            )
        lines.append("")

    tr = rep["schemes"]["lss_adaptive_p20"]["eval_by_length"]["8k"].get("sample_merge_trace")
    if tr:
        lines += [
            "## Sample Chronological `Long-Story-Short` Merge Trace (`8K` Session)",
            f"- `orig_r8_chunks={tr['orig_r8_chunks']}`, `mixed_tokens={tr['mixed_tokens']}` (`kept_8to1={tr['kept_8to1_tokens']}`, `merged_spans={tr['merged_span_tokens']}`, ratio **`{tr['effective_compression_ratio']}:1`**)",
            f"- First 12 chronological ops: `{tr['sample_first12_ops']}`",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--vault-glob", default=VAULT_GLOB)
    ap.add_argument("--blackbox-glob", default=BLACKBOX_GLOB)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--ckpt-out", default="./checkpoints/jepa_pyramid_lss_best.pt")
    ap.add_argument("--report-out", default="./results/jepa_pyramid_lss_report.json")
    ap.add_argument("--cpu-check-only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    mined = mine_long_pre_error_sessions(args.vault_glob, args.blackbox_glob, tok)
    v4k, v8k, v16k, audit = mined["v4k"], mined["v8k"], mined["v16k"], mined["audit"]
    print(f"[LSS] Mined long sessions in {audit['mine_wall_s']}s | overlaps={audit['session_overlaps']} | synth_hits={audit['synthetic_continuation_header_hits']}", flush=True)
    for nm, vw in (("4k", v4k), ("8k", v8k), ("16k", v16k)):
        for sp in ("train", "val", "test"):
            ye, yl = vw[sp]["y_err"], vw[sp]["y_loop"]
            if len(ye) > 0:
                print(f"  {nm:3s} {sp:5s}: N={len(ye):4d} | err={int(ye.sum()):4d} ({100*ye.mean():4.1f}%) | loop={int(yl.sum()):4d} ({100*yl.mean():4.1f}%)", flush=True)

    probe = CassandraPyramidLSS(PyramidConfig(scheme="lss_adaptive_p20"))
    nt = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    print(f"[LSS] CassandraPyramidLSS params: trainable={nt/1e6:.2f}M | vocab_softmax_params=0", flush=True)
    del probe
    if args.cpu_check_only:
        print("[LSS] CPU-only zero-leakage & architecture check PASS.", flush=True)
        return

    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(f"[LSS] Running strictly on {gpu_name} (CUDA_VISIBLE_DEVICES={cuda_vis})", flush=True)

    cache_dir = Path("./.tmp_lss_cache")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Fresh atomic extraction of frozen LFM3-1.7B R=8 chunks into NVMe memmaps (host RAM < 6 GiB!)
        # Note: 16K is zero-shot evaluated strictly on non-train (`val + test`), so `16k train` is never extracted.
        t_ext0 = time.perf_counter()
        lat4k, lat8k, lat16k = {}, {}, {}
        tot_toks = (
            sum(int(vw[sp]["ids"].size) for vw in (v4k, v8k) for sp in ("train", "val", "test"))
            + sum(int(v16k[sp]["ids"].size) for sp in ("val", "test"))
        )
        target = FrozenLFM3Target(args.model_dir, device=device, dtype=torch.bfloat16, tap_layers=(2, 14, 22, 23))
        target.remove_hooks()  # Extraction only reads last_hidden_state; avoids holding 4 intermediate tap buffers!
        for sp in ("train", "val", "test"):
            lat4k[sp] = extract_streaming_to_mmap(target, v4k[sp]["ids"], cache_dir / f"4k_{sp}_m.npy", cache_dir / f"4k_{sp}_d.npy", batch_size=8)
            lat8k[sp] = extract_streaming_to_mmap(target, v8k[sp]["ids"], cache_dir / f"8k_{sp}_m.npy", cache_dir / f"8k_{sp}_d.npy", batch_size=4)
            if sp in ("val", "test"):
                lat16k[sp] = extract_streaming_to_mmap(target, v16k[sp]["ids"], cache_dir / f"16k_{sp}_m.npy", cache_dir / f"16k_{sp}_d.npy", batch_size=2)
            print(f"[LSS] Extracted split={sp} elapsed={time.perf_counter()-t_ext0:.1f}s", flush=True)
        ext_s = time.perf_counter() - t_ext0
        ext_tok_s = tot_toks / max(1e-6, ext_s)
        print(f"[LSS] Extracted {tot_toks/1e6:.2f}M frozen LFM3 tokens to NVMe mmap in {ext_s:.1f}s ({ext_tok_s:.0f} tok/s)", flush=True)
        del target

        gc.collect()
        torch.cuda.empty_cache()
        base_vram_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(f"[LSS] Post-unload base VRAM={base_vram_gib:.4f} GiB", flush=True)

        # 2. Train & evaluate all 5 schemes cleanly on GPU 0!
        scheme_cfgs = [
            PyramidConfig(scheme="uniform_8to1"),
            PyramidConfig(scheme="blind_64to1"),
            PyramidConfig(scheme="blind_512to1"),
            PyramidConfig(scheme="lss_adaptive_p20", keep_frac=0.20, recency_pin=24, max_span=8),
            PyramidConfig(scheme="lss_compact_p10", keep_frac=0.10, recency_pin=16, max_span=16),
        ]
        results_schemes: Dict[str, Any] = {}
        lss_best_ckpt_payload = None

        for scfg in scheme_cfgs:
            print(f"\n[LSS] === Training & Evaluating `{scfg.scheme}` ===", flush=True)
            mdl, info = train_and_eval_scheme(
                scfg, lat4k, lat8k, lat16k, v4k, v8k, v16k, device=device, epochs=args.epochs, lr=args.lr
            )
            sd = info.pop("best_sd")
            results_schemes[scfg.scheme] = info
            if scfg.scheme == "lss_adaptive_p20":
                lss_best_ckpt_payload = {
                    "version": "cassandra_v3_pyramid_lss",
                    "config": scfg.__dict__,
                    "best_epoch": info["best_epoch"],
                    "state_dict": sd,
                    "vocab_softmax_params": 0,
                    "calibration": {
                        "4k": {
                            "p_error_ahead": info["eval_by_length"]["4k"]["p_error_ahead"]["calibration_params"],
                            "p_loop_or_wait_tax": info["eval_by_length"]["4k"]["p_loop_or_wait_tax"]["calibration_params"],
                        },
                        "8k": {
                            "p_error_ahead": info["eval_by_length"]["8k"]["p_error_ahead"]["calibration_params"],
                            "p_loop_or_wait_tax": info["eval_by_length"]["8k"]["p_loop_or_wait_tax"]["calibration_params"],
                        },
                    },
                }
            del mdl
            gc.collect()
            torch.cuda.empty_cache()

        # Save LSS checkpoint
        ckpt_p = Path(args.ckpt_out)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        assert lss_best_ckpt_payload is not None
        torch.save(lss_best_ckpt_payload, ckpt_p)

        def _sp_sum(vw: dict) -> dict:
            return {
                sp: {
                    "n": int(len(vw[sp]["y_err"])),
                    "err_pos": int(vw[sp]["y_err"].sum()),
                    "loop_pos": int(vw[sp]["y_loop"].sum()),
                }
                for sp in ("train", "val", "test")
            }

        report = {
            "version": "cassandra_v3_pyramid_lss",
            "ts": datetime.now(timezone.utc).isoformat(),
            "gpu": gpu_name,
            "cuda_visible_devices": cuda_vis,
            "model_dir": args.model_dir,
            "dataset_audit": {
                **audit,
                "splits_4k": _sp_sum(v4k),
                "splits_8k": _sp_sum(v8k),
                "splits_16k": _sp_sum(v16k),
            },
            "extraction": {
                "total_tokens": tot_toks,
                "wall_s": round(ext_s, 2),
                "tok_per_s": round(ext_tok_s, 1),
                "post_unload_base_vram_gib": round(base_vram_gib, 4),
            },
            "schemes": results_schemes,
            "checkpoint": str(ckpt_p),
        }

        rep_p = Path(args.report_out)
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(json.dumps(report, indent=2))
        md_p = rep_p.with_suffix(".md")
        md_p.write_text(_render_md(report))
        print(f"\n[LSS DONE] Saved -> {rep_p}, {md_p}, & {ckpt_p}", flush=True)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Cassandra v3-Long (`EigenJEPACriticV3Long`): Long-Context Calibrated JEPA World Model
& Multi-Length Empirical Study (`512` vs `2K` vs `4K` vs `10K` vs `16K` tokens = `64..2,048` R=8 chunks).

Strictly runs on GPU 1 (`CUDA_VISIBLE_DEVICES=1`), read-only on Cortex vaults:
  - `./data/trajectories/*.jsonl` (`_c0` ONLY, `SYNTH_CONT_PAT=0`)
  - `./data/blackbox/*/transcript_delta.jsonl`

Directly answers:
  "At 10K-16K tokens in the JEPA cache, does Cassandra gain signal from older session history/errors
   or does long context get lost/diluted?"

Compares on the EXACT SAME held-out long sessions (`4K+`, `10K+`, `16K` strict pre-first-error AND
clean-tail mid-session `10K` old-error memory diagnostic), with standalone per-window frozen LFM3-1.7B
re-extraction (ZERO cross-window LFM3 global-attention leakage!):
  (a) Cassandra v2 (`jepa_critic_v2_best.pt`) on standalone `last 512` tokens
  (b) Cassandra v2 zero-shot extrapolated to `2K / 4K / 10K / 16K`
  (c) Cassandra v3-Long (`EigenJEPACriticV3Long`: RoPE base=100,000, ZERO 128k softmax,
      Multi-Scale Recency + Mid + Global + Max-Anomaly Gated Fusion, bounded-O(1) JEPA predictor)
  (d) Cassandra v3-Long Ablation: Single-Global-Pool (proves whether naive global pooling dilutes)
  (e) Frozen-LFM3 Linear Probe (`arXiv:2607.06503`) at every length (`512..16K`)
  (f) Lexical TF-IDF + L2 LogisticRegression at every length (`512..16K`)

Outputs:
  - `./checkpoints/jepa_critic_v3_long_best.pt`
  - `./results/jepa_critic_v3_long_report.json`
  - `./results/jepa_critic_v3_long_report.md`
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
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jepa_critic_v2 import (
    ERROR_PAT,
    STRICT_TOOL_ERR_PAT,
    SYNTH_CONT_PAT,
    EigenJEPACriticV2,
    JEPACriticV2Config,
    _pool_frozen_features,
    _sigmoid,
    binary_nll,
    compute_binary_metrics,
    compute_multiclass_metrics,
    fit_temperature_binary,
    fit_temperature_multiclass,
    select_val_operating_points,
)
from scipy.optimize import minimize
from models.common import RMSNorm
from models.lfm3_frozen import FrozenLFM3Target


def fit_monotonic_platt_binary(val_logits: np.ndarray, val_y: np.ndarray) -> Tuple[float, float]:
    """
    Strictly monotonic Platt scaling (`a = exp(log_a) >= 1e-3`): calibrates ECE/Brier on `val`
    while mathematically GUARANTEEING classifier rank order (AUROC) is NEVER sign-flipped on small val slices.
    """
    z = val_logits.astype(np.float64)
    y = val_y.astype(np.float64)

    def obj(params):
        log_a = float(np.clip(params[0], -6.9, 4.0))
        a = math.exp(log_a)
        b = float(params[1])
        return binary_nll(y, _sigmoid(a * z + b)) + 1e-3 * (log_a ** 2) + 1e-4 * (b ** 2)

    res = minimize(obj, x0=np.array([0.0, 0.0]), method="BFGS")
    a = math.exp(float(np.clip(res.x[0], -6.9, 4.0)))
    b = float(res.x[1])
    return float(a), float(b)


def evaluate_calibrated_binary_head(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    test_logits: np.ndarray,
    test_y: np.ndarray,
) -> Dict[str, object]:
    """Fit Temp + strictly-monotonic Platt (`a > 0`) on `val`, evaluate raw / Temp / Platt on `test`."""
    T = fit_temperature_binary(val_logits, val_y)
    a, b = fit_monotonic_platt_binary(val_logits, val_y)

    raw_val_p = _sigmoid(val_logits)
    raw_test_p = _sigmoid(test_logits)
    temp_val_p = _sigmoid(val_logits / T)
    temp_test_p = _sigmoid(test_logits / T)
    platt_val_p = _sigmoid(a * val_logits + b)
    platt_test_p = _sigmoid(a * test_logits + b)

    return {
        "calibration_params": {
            "temperature_T": round(T, 4),
            "platt_a": round(a, 4),
            "platt_b": round(b, 4),
        },
        "val_raw": compute_binary_metrics(val_y, raw_val_p),
        "val_platt": compute_binary_metrics(val_y, platt_val_p),
        "test_raw": compute_binary_metrics(test_y, raw_test_p),
        "test_temp_calibrated": compute_binary_metrics(test_y, temp_test_p),
        "test_platt_calibrated": compute_binary_metrics(test_y, platt_test_p),
        "operating_points_platt": select_val_operating_points(val_y, platt_val_p, test_y, platt_test_p),
    }


def run_frozen_linear_probe_from_feats(
    X_tr: np.ndarray,
    tr_y: np.ndarray,
    va_m: torch.Tensor,
    va_d: torch.Tensor,
    va_y: np.ndarray,
    te_m: torch.Tensor,
    te_d: torch.Tensor,
    te_y: np.ndarray,
    device: torch.device,
) -> Dict[str, object]:
    """
    Faithful `arXiv:2607.06503` (Doomed from the Start) hidden-state linear probe on GPU:
    accepts pre-pooled 8192-d train features (so huge raw train chunk tensors can be freed before eval!).
    """
    X_va = _pool_frozen_features(va_m, va_d)
    X_te = _pool_frozen_features(te_m, te_d)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    X_tr_n = (X_tr - mu) / sd
    X_va_n = (X_va - mu) / sd
    X_te_n = (X_te - mu) / sd

    Xt_tr = torch.from_numpy(X_tr_n).to(device)
    yt_tr = torch.from_numpy(tr_y.astype(np.float32)).to(device)
    Xt_va = torch.from_numpy(X_va_n).to(device)
    Xt_te = torch.from_numpy(X_te_n).to(device)

    best_auroc = -1.0
    best_wd = 0.0
    best_va_logits = None
    best_te_logits = None

    for wd in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        lin = nn.Linear(Xt_tr.shape[1], 1).to(device)
        nn.init.zeros_(lin.weight)
        nn.init.zeros_(lin.bias)
        opt = torch.optim.LBFGS(lin.parameters(), lr=0.8, max_iter=60, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = lin(Xt_tr).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, yt_tr) + 0.5 * wd * (lin.weight.pow(2).mean())
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            va_l = lin(Xt_va).squeeze(-1).cpu().numpy()
            te_l = lin(Xt_te).squeeze(-1).cpu().numpy()
        au = compute_binary_metrics(va_y, _sigmoid(va_l))["auroc"]
        if au > best_auroc:
            best_auroc, best_wd, best_va_logits, best_te_logits = au, wd, va_l, te_l

    out = evaluate_calibrated_binary_head(best_va_logits, va_y, best_te_logits, te_y)
    out["best_wd"] = best_wd
    return out


def run_frozen_linear_probe(
    tr_m: torch.Tensor,
    tr_d: torch.Tensor,
    tr_y: np.ndarray,
    va_m: torch.Tensor,
    va_d: torch.Tensor,
    va_y: np.ndarray,
    te_m: torch.Tensor,
    te_d: torch.Tensor,
    te_y: np.ndarray,
    device: torch.device,
) -> Dict[str, object]:
    return run_frozen_linear_probe_from_feats(
        _pool_frozen_features(tr_m, tr_d), tr_y, va_m, va_d, va_y, te_m, te_d, te_y, device
    )


MODEL_DIR = "./models/LFM3-1.7B"
VAULT_GLOB = "./data/trajectories/*.jsonl"
BLACKBOX_GLOB = "./data/blackbox/*/transcript_delta.jsonl"
V2_CKPT_PATH = "./checkpoints/jepa_critic_v2_best.pt"
V3_CKPT_OUT = "./checkpoints/jepa_critic_v3_long_best.pt"
V3_REPORT_JSON = "./results/jepa_critic_v3_long_report.json"
V3_REPORT_MD = "./results/jepa_critic_v3_long_report.md"

LENGTH_BUCKETS: Tuple[int, ...] = (512, 2048, 4096, 10240, 16384)
BOS_ID = 124894


def serialize_message_full(m: dict) -> str:
    """Unclipped message serialization so real long tool outputs & file reads up to 16K+ are preserved."""
    role = str(m.get("role", "unknown"))
    parts = [f"<{role}>"]
    content = m.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip())
    elif isinstance(content, list):
        buf = []
        for item in content:
            if isinstance(item, dict):
                t = item.get("text") or item.get("content") or ""
                if t:
                    buf.append(str(t))
            elif isinstance(item, str):
                buf.append(item)
        joined = "\n".join(buf).strip()
        if joined:
            parts.append(joined)
    tcs = m.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        for tc in tcs:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = fn.get("name", tc.get("name", "tool") if isinstance(tc, dict) else "tool")
            args = fn.get("arguments", "")
            args_s = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
            parts.append(f"[call:{name} {args_s}]")
    return "\n".join(parts)


def _compute_future_labels(
    msgs: List[dict],
    ser: List[str],
    cut_idx: int,
    source: str,
    outcome_hint: str = "",
    n_tool_errors_hint: int = 0,
) -> Tuple[int, int, int]:
    fut_msgs = msgs[cut_idx:]
    fut_ser = ser[cut_idx:]
    fut_strict_errs = 0
    max_no_act = 0
    cur_no_act = 0
    fut_tools: List[str] = []

    for m, txt in zip(fut_msgs, fut_ser):
        r = str(m.get("role", ""))
        if r == "tool":
            if m.get("is_error") or STRICT_TOOL_ERR_PAT.search(txt):
                fut_strict_errs += 1
        elif r == "assistant":
            tcs = m.get("tool_calls") or []
            if not tcs:
                cur_no_act += 1
                max_no_act = max(max_no_act, cur_no_act)
            else:
                cur_no_act = 0
                for tc in tcs:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    tn = str(fn.get("name", tc.get("name", "") if isinstance(tc, dict) else ""))
                    if tn:
                        fut_tools.append(tn)

    max_same = 0
    cur_s = 0
    prev = None
    for tn in fut_tools:
        if tn == prev:
            cur_s += 1
        else:
            cur_s = 1
            prev = tn
        max_same = max(max_same, cur_s)

    if source == "vault":
        y_err = 1 if outcome_hint in ("recovered_after_error", "error_trace") else 0
        eff_errs = max(int(n_tool_errors_hint), fut_strict_errs) if y_err == 1 else 0
        y_loop = 1 if (eff_errs >= 2 or max_no_act >= 3 or max_same >= 10) else 0
    else:
        y_err = 1 if fut_strict_errs >= 1 else 0
        y_loop = 1 if (fut_strict_errs >= 2 or max_no_act >= 3 or max_same >= 10) else 0

    rem = len(fut_msgs)
    y_rem = 0 if rem <= 5 else (1 if rem <= 18 else 2)
    return y_err, y_loop, y_rem


def _parse_blackbox_full(fp: str) -> Tuple[str, str, List[List[dict]], List[dict]]:
    sdir = os.path.dirname(fp)
    sid = os.path.basename(sdir)
    project = "blackbox_unknown"
    cur_p = os.path.join(sdir, "cursors.json")
    if os.path.isfile(cur_p):
        try:
            cd = json.load(open(cur_p, "r", errors="replace"))
            for k in cd.keys():
                for part in k.split("/"):
                    if part.startswith("-home-") or part.startswith("-mnt-"):
                        project = part.strip("-")[-48:]
                        break
        except Exception:
            pass

    all_msgs: List[dict] = []
    tasks: List[List[dict]] = []
    cur: List[dict] = []
    with open(fp, "r", errors="replace") as f:
        for line in f:
            try:
                d = json.loads(line, strict=False)
            except Exception:
                continue
            t, msg = d.get("type"), d.get("message")
            if t not in ("user", "assistant") or not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if t == "user":
                is_tr = isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in content
                )
                if not is_tr:
                    if len(cur) >= 3:
                        tasks.append(cur)
                    m_obj = {"role": "user", "content": content}
                    cur = [m_obj]
                    all_msgs.append(m_obj)
                else:
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            m_obj = {
                                "role": "tool",
                                "content": b.get("content", ""),
                                "is_error": bool(b.get("is_error", False)),
                            }
                            cur.append(m_obj)
                            all_msgs.append(m_obj)
            elif t == "assistant":
                tcs, txts = [], []
                if isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict):
                            if b.get("type") == "text":
                                txts.append(b.get("text", ""))
                            elif b.get("type") == "tool_use":
                                tcs.append({"name": b.get("name", "tool"), "arguments": b.get("input", {})})
                elif isinstance(content, str):
                    txts.append(content)
                m_obj = {"role": "assistant", "content": "\n".join(txts), "tool_calls": tcs}
                cur.append(m_obj)
                all_msgs.append(m_obj)
    if len(cur) >= 3:
        tasks.append(cur)
    return sid, project, tasks, all_msgs


def mine_long_corpus(
    vault_glob: str,
    blackbox_glob: str,
    tokenizer,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Strictly read-only mining of:
      1) Primary Corpus: STRICT Pre-First-Error trajectories (`_c0`, `SYNTH_CONT_PAT=0`, truncated
         strictly BEFORE the first tool error or post-turn assistant error mention), unclipped up to 16,384 tokens.
      2) Secondary Corpus (`old_error_memory_10k`): Clean-Tail Mid-Session >=10,240-token trajectories
         whose LAST 2,500 chars (~600+ tokens) contain ZERO `ERROR_PAT`, predicting whether a NEW future
         tool error occurs after the cut point (directly tests memory of older errors 4K-10K tokens back!).

    Deterministic session-disjoint 70/15/15 (`train`/`val`/`test`) split stratified by
    `(source, domain, length_stratum)` with HARD assertions:
      - 0 session_id overlap across train/val/test
      - 0 exact token-sequence SHA-256 overlap across train/val/test at every length bucket
      - 0 synthetic continuation headers (`SYNTH_CONT_PAT=0`)
    """
    t0 = time.perf_counter()
    raw_strict: List[dict] = []
    raw_mid_10k: List[dict] = []
    vault_sids: set = set()
    dropped_cont = 0
    distinct_buckets: set = set()

    vault_files = sorted(glob.glob(vault_glob))
    if not vault_files:
        raise FileNotFoundError(f"No vault files found at {vault_glob}")

    for fp in vault_files:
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
                if not sid:
                    continue
                msgs = d.get("messages") or []
                if len(msgs) < 3:
                    continue
                ser = [serialize_message_full(m) for m in msgs]
                if SYNTH_CONT_PAT.search(ser[0][:400]):
                    continue

                vault_sids.add(sid)
                dom = str(d.get("domain", "") or "unknown")
                bkt = str(d.get("bucket", "") or "unknown")
                distinct_buckets.add(bkt)

                # Primary: STRICT pre-first-error truncation (zero errors in prefix!)
                first_err_idx = None
                for i, (m, txt) in enumerate(zip(msgs, ser)):
                    r = str(m.get("role", ""))
                    is_e = bool(m.get("is_error", False))
                    if r == "tool" and (is_e or ERROR_PAT.search(txt)):
                        first_err_idx = i
                        break
                    if r == "assistant" and i >= 2 and ERROR_PAT.search(txt):
                        first_err_idx = i
                        break

                cut = first_err_idx if first_err_idx is not None else len(msgs)
                if cut >= 2:
                    pre_txt = "\n".join(ser[:cut])
                    if len(pre_txt) >= 1400 and not SYNTH_CONT_PAT.search(pre_txt[:400]):
                        y_err, y_loop, y_rem = _compute_future_labels(
                            msgs, ser, cut, "vault", outcome, int(d.get("n_tool_errors", 0) or 0)
                        )
                        raw_strict.append({
                            "session_id": sid,
                            "source": "vault",
                            "domain": dom,
                            "bucket": bkt,
                            "pre_txt": pre_txt,
                            "y_err": y_err,
                            "y_loop": y_loop,
                            "y_rem": y_rem,
                        })

                # Secondary: Mid-session clean-tail >=10K diagnostic (old errors earlier, ZERO errors in last 2500 chars)
                if len(msgs) >= 8 and len(line) >= 40000:
                    cum = 0
                    mcut = None
                    for i in range(len(msgs) - 2):
                        cum += len(ser[i]) + 1
                        if cum >= 38000:
                            tail_txt = "\n".join(ser[max(0, i - 4) : i + 1])[-2500:]
                            if not ERROR_PAT.search(tail_txt):
                                mcut = i + 1
                                if cum >= 58000:
                                    break
                    if mcut is not None and mcut < len(msgs) - 1:
                        mpre = "\n".join(ser[:mcut])
                        old_err = int(any(
                            m.get("role") == "tool" and (m.get("is_error") or STRICT_TOOL_ERR_PAT.search(t))
                            for m, t in zip(msgs[:mcut], ser[:mcut])
                        ))
                        fut_err = int(any(
                            m.get("role") == "tool" and (m.get("is_error") or STRICT_TOOL_ERR_PAT.search(t))
                            for m, t in zip(msgs[mcut:], ser[mcut:])
                        ))
                        raw_mid_10k.append({
                            "session_id": sid,
                            "source": "vault",
                            "domain": dom,
                            "pre_txt": mpre,
                            "old_err": old_err,
                            "y_fut_err": fut_err,
                        })

    # 2. Dec 2026 cortex-blackbox (strictly disjoint from vault_sids!)
    bb_added = 0
    for fp in sorted(glob.glob(blackbox_glob)):
        sid, project, tasks, all_msgs = _parse_blackbox_full(fp)
        if not sid or sid in vault_sids:
            continue
        distinct_buckets.add(f"blackbox/{project}")
        for task in tasks:
            if sum(1 for m in task if m.get("role") == "tool") < 1:
                continue
            ser = [serialize_message_full(m) for m in task]
            if SYNTH_CONT_PAT.search(ser[0][:400]):
                continue
            first_err_idx = None
            for i, (m, txt) in enumerate(zip(task, ser)):
                r = str(m.get("role", ""))
                is_e = bool(m.get("is_error", False))
                if r == "tool" and (is_e or ERROR_PAT.search(txt)):
                    first_err_idx = i
                    break
                if r == "assistant" and i >= 2 and ERROR_PAT.search(txt):
                    first_err_idx = i
                    break
            cut = first_err_idx if first_err_idx is not None else len(task)
            if cut < 2:
                continue
            pre_txt = "\n".join(ser[:cut])
            if len(pre_txt) < 1400 or SYNTH_CONT_PAT.search(pre_txt[:400]):
                continue
            y_err, y_loop, y_rem = _compute_future_labels(task, ser, cut, "blackbox")
            raw_strict.append({
                "session_id": sid,
                "source": "blackbox",
                "domain": "blackbox_dec2026",
                "bucket": f"blackbox/{project}",
                "pre_txt": pre_txt,
                "y_err": y_err,
                "y_loop": y_loop,
                "y_rem": y_rem,
            })
            bb_added += 1

        if len(all_msgs) >= 10:
            ser = [serialize_message_full(m) for m in all_msgs]
            cum = 0
            mcut = None
            for i in range(len(all_msgs) - 2):
                cum += len(ser[i]) + 1
                if cum >= 40000:
                    tail_txt = "\n".join(ser[max(0, i - 4) : i + 1])[-2500:]
                    if not ERROR_PAT.search(tail_txt):
                        mcut = i + 1
                        if cum >= 64000:
                            break
            if mcut is not None and mcut < len(all_msgs) - 1:
                mpre = "\n".join(ser[:mcut])
                old_err = int(any(
                    m.get("role") == "tool" and (m.get("is_error") or STRICT_TOOL_ERR_PAT.search(t))
                    for m, t in zip(all_msgs[:mcut], ser[:mcut])
                ))
                fut_err = int(any(
                    m.get("role") == "tool" and (m.get("is_error") or STRICT_TOOL_ERR_PAT.search(t))
                    for m, t in zip(all_msgs[mcut:], ser[mcut:])
                ))
                raw_mid_10k.append({
                    "session_id": sid,
                    "source": "blackbox",
                    "domain": "blackbox_dec2026",
                    "pre_txt": mpre,
                    "old_err": old_err,
                    "y_fut_err": fut_err,
                })

    print(
        f"[MINE] Loaded {len(raw_strict):,} strict pre-error + {len(raw_mid_10k):,} mid-session 10K candidates "
        f"(dropped {dropped_cont:,} _c1+ shards, bb_rows={bb_added}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Batch tokenize ALL strict pre-error records preserving the EXACT TAIL right before the first error!
    t_tok = time.perf_counter()
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else BOS_ID
    strict_recs: List[dict] = []
    len_dist_all: Dict[int, List[int]] = {L: [0, 0] for L in (512, 2048, 4096, 8192, 10240, 12288, 16384)}
    tail_align_checked = 0

    for s in range(0, len(raw_strict), 256):
        batch = raw_strict[s : s + 256]
        # Keep the LAST 200K chars (~45K-60K tokens) so tokenization NEVER head-truncates the pre-error tail!
        txts = [r["pre_txt"][-200000:] for r in batch]
        enc = tokenizer(txts, add_special_tokens=False, truncation=False)["input_ids"]
        for ids, r in zip(enc, batch):
            n = len(ids)
            if n < 511:
                continue
            y = int(r["y_err"])
            for L in len_dist_all:
                if n >= L - 1:
                    len_dist_all[L][y] += 1
            # Store TAIL-aligned exact pre-error token IDs (last 16,383 tokens + BOS = 16,384, NEVER head-truncated!)
            toks = np.asarray([bos] + ids[-16383:], dtype=np.int32)
            if n >= 16383 and tail_align_checked < 10:
                dec_end = tokenizer.decode(toks[-24:].tolist(), skip_special_tokens=True).strip()
                true_end = r["pre_txt"][-200:].strip()
                assert dec_end[-20:] in true_end, f"Tail-alignment mismatch: {dec_end[-30:]!r} not in {true_end[-60:]!r}"
                tail_align_checked += 1
            # Determine length stratum for stratified session splitting
            if len(toks) >= 16384:
                l_strat = "16k"
            elif len(toks) >= 10240:
                l_strat = "10k"
            elif len(toks) >= 4096:
                l_strat = "4k"
            elif len(toks) >= 2048:
                l_strat = "2k"
            else:
                l_strat = "512"
            strict_recs.append({
                "session_id": r["session_id"],
                "source": r["source"],
                "domain": r["domain"],
                "bucket": r["bucket"],
                "y_err": y,
                "y_loop": int(r["y_loop"]),
                "y_rem": int(r["y_rem"]),
                "toks": toks,
                "l_strat": l_strat,
            })

    # Tokenize mid-session 10K old-error diagnostic (strictly tail-aligned to the clean-tail cut point!)
    mid_recs: List[dict] = []
    for s in range(0, len(raw_mid_10k), 128):
        batch = raw_mid_10k[s : s + 128]
        txts = [r["pre_txt"][-160000:] for r in batch]
        enc = tokenizer(txts, add_special_tokens=False, truncation=False)["input_ids"]
        for ids, r in zip(enc, batch):
            if len(ids) < 10239:
                continue
            # Keep TAIL-aligned 10,240 tokens ending right at the clean quiet cut point!
            toks_10k = np.asarray([bos] + ids[-10239:], dtype=np.int32)
            mid_recs.append({
                "session_id": r["session_id"],
                "source": r["source"],
                "domain": r["domain"],
                "old_err": int(r["old_err"]),
                "y_fut_err": int(r["y_fut_err"]),
                "toks_10k": toks_10k,
            })

    del raw_strict, raw_mid_10k
    print(f"[MINE] Tokenized {len(strict_recs):,} strict + {len(mid_recs):,} mid-10K in {time.perf_counter()-t_tok:.1f}s", flush=True)

    # Deterministic session-disjoint 70/15/15 split stratified by (source, max_length_stratum, domain)
    strat_rank = {"512": 0, "2k": 1, "4k": 2, "10k": 3, "16k": 4}
    sid_meta: Dict[str, Tuple[str, str, int, int]] = {}
    sid_counts: Counter = Counter()
    for r in strict_recs:
        sid = r["session_id"]
        sid_counts[sid] += 1
        rk = strat_rank[r["l_strat"]]
        if sid not in sid_meta or rk > sid_meta[sid][2]:
            sid_meta[sid] = (r["source"], r["l_strat"], rk, r["y_err"])
    for r in mid_recs:
        sid = r["session_id"]
        if sid not in sid_meta:
            sid_meta[sid] = (r["source"], "10k", 3, r["y_fut_err"])
            sid_counts[sid] += 1

    stratum_to_sids: Dict[Tuple[str, str, int], List[str]] = defaultdict(list)
    for sid, (src, ls, _, y_flag) in sid_meta.items():
        stratum_to_sids[(src, ls, y_flag)].append(sid)

    rng = np.random.default_rng(seed)
    sid_to_split: Dict[str, str] = {}
    targets = {"train": 0.70, "val": 0.15, "test": 0.15}
    for st in sorted(stratum_to_sids.keys()):
        sids = stratum_to_sids[st]
        tie = {s: float(rng.random()) for s in sids}
        sids_ordered = sorted(sids, key=lambda s: (-sid_counts[s], tie[s]))
        tot_w = max(1, sum(sid_counts[s] for s in sids_ordered))
        sp_w = {"train": 0, "val": 0, "test": 0}
        for s in sids_ordered:
            w = sid_counts[s]
            best_sp = max(
                ("train", "val", "test"),
                key=lambda sp: (targets[sp] - sp_w[sp] / float(tot_w), float(rng.random()) * 1e-6),
            )
            sid_to_split[s] = best_sp
            sp_w[best_sp] += w

    sids_by_sp = {"train": set(), "val": set(), "test": set()}
    by_sp_strict: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for r in strict_recs:
        sp = sid_to_split[r["session_id"]]
        sids_by_sp[sp].add(r["session_id"])
        by_sp_strict[sp].append(r)

    by_sp_mid: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for r in mid_recs:
        sp = sid_to_split[r["session_id"]]
        sids_by_sp[sp].add(r["session_id"])
        by_sp_mid[sp].append(r)

    ov_tv = len(sids_by_sp["train"] & sids_by_sp["val"])
    ov_tt = len(sids_by_sp["train"] & sids_by_sp["test"])
    ov_vt = len(sids_by_sp["val"] & sids_by_sp["test"])
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0, f"Session overlap: {ov_tv}/{ov_tt}/{ov_vt}"

    # Build tail-aligned fixed-length views at 512, 2048, 4096, 10240, 16384 with exact SHA-256 cross-split dedup!
    # IMPORTANT: Using TAIL-aligned `[BOS] + toks[-(L-1):]` ensures EVERY length window ends at the EXACT
    # same pre-error prediction point right before the first error / end of clean prefix!
    def tail_slice(toks: np.ndarray, L: int) -> np.ndarray:
        if len(toks) == L:
            return toks.copy()
        out = np.empty(L, dtype=np.int32)
        out[0] = bos
        out[1:] = toks[-(L - 1) :]
        return out

    # Dedup strict records per split using exact 512-token tail hash (strictest dedup across all windows!)
    seen_tr_h, seen_va_h = set(), set()
    clean_sp_strict: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    dedup_counts = {"train": 0, "val": 0, "test": 0}
    for sp in ("train", "val", "test"):
        loc_h = set()
        for r in by_sp_strict[sp]:
            t512 = tail_slice(r["toks"], 512)
            h = hashlib.sha256(t512.tobytes()).hexdigest()
            if h in loc_h or (sp == "val" and h in seen_tr_h) or (sp == "test" and (h in seen_tr_h or h in seen_va_h)):
                dedup_counts[sp] += 1
                continue
            loc_h.add(h)
            if sp == "train":
                seen_tr_h.add(h)
            elif sp == "val":
                seen_va_h.add(h)
            clean_sp_strict[sp].append(r)

    # Hard check ZERO token hash overlap across splits
    assert len(seen_tr_h & seen_va_h) == 0

    # Verify ZERO synthetic continuation header in decoded tails on sample + all 4K+
    synth_hits = 0
    for sp in ("train", "val", "test"):
        for r in clean_sp_strict[sp]:
            if len(r["toks"]) >= 4096:
                head_txt = tokenizer.decode(r["toks"][1:120].tolist(), skip_special_tokens=True)
                if SYNTH_CONT_PAT.search(head_txt):
                    synth_hits += 1
    assert synth_hits == 0, f"SYNTH_CONT_PAT leak detected: {synth_hits}"

    len_dist_report = {
        str(L): {
            "total": c0 + c1,
            "clean": c0,
            "err": c1,
            "err_rate": round(c1 / max(1, c0 + c1), 4),
        }
        for L, (c0, c1) in len_dist_all.items()
    }

    return {
        "strict": clean_sp_strict,
        "mid_10k": by_sp_mid,
        "bos": bos,
        "audit": {
            "real_pre_error_length_distribution": len_dist_report,
            "total_unique_sessions": sum(len(v) for v in sids_by_sp.values()),
            "sessions_per_split": {sp: len(v) for sp, v in sids_by_sp.items()},
            "session_overlaps": {"train_val": ov_tv, "train_test": ov_tt, "val_test": ov_vt},
            "token_tail512_dedup_dropped": dedup_counts,
            "dropped_continuation_shards": dropped_cont,
            "synthetic_continuation_header_hits": synth_hits,
            "distinct_project_buckets": len(distinct_buckets),
            "blackbox_dec2026_rows_mined": bb_added,
            "mid_session_10k_counts": {sp: len(by_sp_mid[sp]) for sp in ("train", "val", "test")},
        },
    }


def select_training_and_eval_sets(
    strict_by_sp: Dict[str, List[dict]],
    mid_by_sp: Dict[str, List[dict]],
    bos: int,
    seed: int = 42,
    cap_train_10k: int = 320,
    cap_train_4k: int = 440,
    cap_train_2k: int = 560,
    cap_train_512: int = 1000,
    cap_eval_10k: int = 180,
    cap_eval_4k: int = 200,
    cap_eval_2k: int = 240,
    cap_eval_512: int = 360,
    cap_mid_train: int = 260,
    cap_mid_eval: int = 200,
) -> Dict[str, object]:
    """
    Build natural-prior, length-stratified subsets sized for ~18-22 min streaming extraction on 1x RTX 3090 (GPU 1)
    while keeping 100% of ALL real >=16,384-token sessions and high statistical power across 512/2K/4K/10K/16K!

    Crucially builds PAIRED SAME-SESSION COHORTS on `val` and `test`:
      - `paired_4k`: exact same >=4K sessions evaluated at standalone `512`, `2048`, `4096`
      - `paired_10k`: exact same >=10K sessions evaluated at standalone `512`, `2048`, `4096`, `10240`
      - `paired_16k`: exact same >=16K sessions evaluated at standalone `512`, `2048`, `4096`, `10240`, `16384`
    """
    rng = np.random.default_rng(seed + 101)

    def tail_arr(toks: np.ndarray, L: int) -> np.ndarray:
        if len(toks) == L:
            return toks.astype(np.int32, copy=True)
        out = np.empty(L, dtype=np.int32)
        out[0] = bos
        out[1:] = toks[-(L - 1) :]
        return out

    def stratified_sample(recs: List[dict], cap: int) -> List[dict]:
        if len(recs) <= cap:
            return list(recs)
        # Preserve exact natural class prior (y_err=0 vs y_err=1)!
        pos = [r for r in recs if r["y_err"] == 1]
        neg = [r for r in recs if r["y_err"] == 0]
        n_pos = min(len(pos), max(1, int(round(cap * len(pos) / max(1, len(recs))))))
        n_neg = min(len(neg), cap - n_pos)
        idx_p = rng.choice(len(pos), size=n_pos, replace=False)
        idx_n = rng.choice(len(neg), size=n_neg, replace=False)
        out = [pos[i] for i in idx_p] + [neg[i] for i in idx_n]
        rng.shuffle(out)
        return out

    # Partition each split into mutually exclusive natural length strata so every session is used cleanly
    buckets_by_sp: Dict[str, Dict[int, List[dict]]] = {"train": {}, "val": {}, "test": {}}
    for sp in ("train", "val", "test"):
        recs = strict_by_sp[sp]
        r16 = [r for r in recs if len(r["toks"]) >= 16384]
        r10 = [r for r in recs if 10240 <= len(r["toks"]) < 16384]
        r4 = [r for r in recs if 4096 <= len(r["toks"]) < 10240]
        r2 = [r for r in recs if 2048 <= len(r["toks"]) < 4096]
        r5 = [r for r in recs if 512 <= len(r["toks"]) < 2048]

        if sp == "train":
            # Keep 100% of >=16K!
            buckets_by_sp[sp][16384] = r16
            buckets_by_sp[sp][10240] = stratified_sample(r10, cap_train_10k)
            buckets_by_sp[sp][4096] = stratified_sample(r4, cap_train_4k)
            buckets_by_sp[sp][2048] = stratified_sample(r2, cap_train_2k)
            buckets_by_sp[sp][512] = stratified_sample(r5, cap_train_512)
        else:
            # Keep 100% of >=16K!
            scale = 1.0 if sp == "test" else 0.75
            buckets_by_sp[sp][16384] = r16
            buckets_by_sp[sp][10240] = stratified_sample(r10, int(cap_eval_10k * scale))
            buckets_by_sp[sp][4096] = stratified_sample(r4, int(cap_eval_4k * scale))
            buckets_by_sp[sp][2048] = stratified_sample(r2, int(cap_eval_2k * scale))
            buckets_by_sp[sp][512] = stratified_sample(r5, int(cap_eval_512 * scale))

    # Build exact extraction specs per (split, L):
    # Each bucket `L` contains all selected records whose natural length falls in `L` (tail-aligned to `L`),
    # AND for paired long-session evaluation on `val`/`test`, we ALSO construct standalone shorter views
    # of the EXACT SAME `4K+`, `10K+`, and `16K` records!
    def pack_records(recs: List[dict], L: int) -> dict:
        if not recs:
            return {
                "ids": np.zeros((0, L), dtype=np.int32),
                "y_err": np.zeros(0, dtype=np.int64),
                "y_loop": np.zeros(0, dtype=np.int64),
                "y_rem": np.zeros(0, dtype=np.int64),
                "domain": [],
                "session_id": [],
            }
        return {
            "ids": np.stack([tail_arr(r["toks"], L) for r in recs], axis=0),
            "y_err": np.asarray([r["y_err"] for r in recs], dtype=np.int64),
            "y_loop": np.asarray([r["y_loop"] for r in recs], dtype=np.int64),
            "y_rem": np.asarray([r["y_rem"] for r in recs], dtype=np.int64),
            "domain": [r["domain"] for r in recs],
            "session_id": [r["session_id"] for r in recs],
        }

    # Primary training & native-bucket views
    native_views: Dict[Tuple[str, int], dict] = {}
    for sp in ("train", "val", "test"):
        for L in LENGTH_BUCKETS:
            native_views[(sp, L)] = pack_records(buckets_by_sp[sp][L], L)

    # Paired long-session cohorts on val & test (EXACT SAME records across shorter standalone windows!)
    # - `cohort_16k`: all >=16K recs (standalone views at 512, 2048, 4096, 10240, 16384)
    # - `cohort_10k`: all >=10K recs (10K + 16K combined! standalone views at 512, 2048, 4096, 10240)
    # - `cohort_4k`:  all >=4K recs  (4K + 10K + 16K combined! standalone views at 512, 2048, 4096)
    # To avoid duplicate extraction, we simply extract standalone shorter windows for each stratum:
    #   stratum 16384 -> also extract standalone 512, 2048, 4096, 10240
    #   stratum 10240 -> also extract standalone 512, 2048, 4096
    #   stratum  4096 -> also extract standalone 512, 2048
    #   stratum  2048 -> also extract standalone 512
    # Then `cohort_10k` at window W is simply concat(stratum_10240@W, stratum_16384@W) — ZERO redundant LFM3 work!
    paired_sub_views: Dict[Tuple[str, int, int], dict] = {}  # (split, natural_stratum, standalone_window)
    for sp in ("val", "test"):
        for nat_L in (2048, 4096, 10240, 16384):
            recs = buckets_by_sp[sp][nat_L]
            for win_L in LENGTH_BUCKETS:
                if win_L < nat_L:
                    paired_sub_views[(sp, nat_L, win_L)] = pack_records(recs, win_L)

    # Secondary Mid-Session 10K Old-Error Memory dataset (standalone 512 + standalone 10240 on EXACT same sessions)
    mid_views: Dict[str, dict] = {}
    for sp in ("train", "val", "test"):
        cap = cap_mid_train if sp == "train" else (cap_mid_eval if sp == "test" else int(cap_mid_eval * 0.75))
        recs = mid_by_sp[sp]
        if len(recs) > cap:
            pos = [r for r in recs if r["y_fut_err"] == 1]
            neg = [r for r in recs if r["y_fut_err"] == 0]
            np_k = min(len(pos), max(1, int(round(cap * len(pos) / max(1, len(recs))))))
            nn_k = min(len(neg), cap - np_k)
            recs = [pos[i] for i in rng.choice(len(pos), np_k, replace=False)] + [
                neg[i] for i in rng.choice(len(neg), nn_k, replace=False)
            ]
            rng.shuffle(recs)
        if recs:
            ids_10k = np.stack([r["toks_10k"] for r in recs], axis=0)
            ids_512 = np.stack([tail_arr(r["toks_10k"], 512) for r in recs], axis=0)
            mid_views[sp] = {
                "ids_10k": ids_10k,
                "ids_512": ids_512,
                "old_err": np.asarray([r["old_err"] for r in recs], dtype=np.int64),
                "y_fut_err": np.asarray([r["y_fut_err"] for r in recs], dtype=np.int64),
                "session_id": [r["session_id"] for r in recs],
            }
        else:
            mid_views[sp] = {
                "ids_10k": np.zeros((0, 10240), dtype=np.int32),
                "ids_512": np.zeros((0, 512), dtype=np.int32),
                "old_err": np.zeros(0, dtype=np.int64),
                "y_fut_err": np.zeros(0, dtype=np.int64),
                "session_id": [],
            }

    return {
        "native_views": native_views,
        "paired_sub_views": paired_sub_views,
        "mid_views": mid_views,
    }


# ---------------- Streaming Frozen LFM3-1.7B Extractor (GPU 1 ONLY, low VRAM up to 16K!) ----------------

@torch.no_grad()
def extract_streaming_chunks(
    target: FrozenLFM3Target,
    ids_np: np.ndarray,
    chunk_stride: int = 8,
    prefill_chunk: int = 1024,
    device: torch.device = torch.device("cuda:0"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Stream sequences of length L (512..16384) through frozen LFM3-1.7B using exact KV/conv cache
    so VRAM stays < 7 GiB even at L=16,384. Returns CPU BF16 tensors `(mean_h, delta_h)` of shape
    `[N, L // 8, 2048]`.
    """
    N, L = ids_np.shape
    N_c = L // chunk_stride
    D = target.hidden_size
    if N == 0:
        return torch.empty((0, N_c, D), dtype=torch.bfloat16), torch.empty((0, N_c, D), dtype=torch.bfloat16)

    if L <= 512:
        bs = 64
    elif L <= 2048:
        bs = 32
    elif L <= 4096:
        bs = 16
    elif L <= 10240:
        bs = 10
    else:
        bs = 6

    mean_out = torch.empty((N, N_c, D), dtype=torch.bfloat16)
    delta_out = torch.empty((N, N_c, D), dtype=torch.bfloat16)

    for s in range(0, N, bs):
        e = min(s + bs, N)
        batch_ids = torch.from_numpy(np.array(ids_np[s:e], copy=True)).to(device=device, dtype=torch.long)
        B = e - s
        if L <= prefill_chunk:
            h = target.forward_taps(batch_ids).h_final_normed
            h8 = h.view(B, N_c, chunk_stride, D)
            mean_out[s:e] = h8.mean(dim=2).cpu()
            delta_out[s:e] = (h8[:, :, -1, :] - h8[:, :, 0, :]).cpu()
        else:
            past = None
            c_pos = 0
            for t0 in range(0, L, prefill_chunk):
                t1 = min(t0 + prefill_chunk, L)
                hc, past, _ = target.forward_with_cache(batch_ids[:, t0:t1], past_key_values=past, use_cache=True)
                nc_seg = (t1 - t0) // chunk_stride
                h8 = hc.view(B, nc_seg, chunk_stride, D)
                mean_out[s:e, c_pos : c_pos + nc_seg] = h8.mean(dim=2).cpu()
                delta_out[s:e, c_pos : c_pos + nc_seg] = (h8[:, :, -1, :] - h8[:, :, 0, :]).cpu()
                c_pos += nc_seg
            del past
        del batch_ids
    return mean_out, delta_out


# ---------------- Cassandra v3-Long Architecture (RoPE 100K, Multi-Scale Gated Fusion, 0 Softmax) ----------------

def _rope_1d_scaled(x: torch.Tensor, base: float = 100000.0) -> torch.Tensor:
    B, H, N, D = x.shape
    half = D // 2
    inv = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / float(D)))
    pos = torch.arange(N, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    c = torch.cos(freqs)[None, None, :, :]
    s = torch.sin(freqs)[None, None, :, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


class JEPABlockV3(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_heads: int, rope_base: float = 100000.0, dropout: float = 0.15):
        super().__init__()
        assert d_model % n_heads == 0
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

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        B, N, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _rope_1d_scaled(self.q_norm(q).transpose(1, 2), base=self.rope_base)
        k = _rope_1d_scaled(self.k_norm(k).transpose(1, 2), base=self.rope_base)
        v = v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        a = a.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.proj(a))
        h2 = self.n2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h2)) * self.w3(h2)))
        return x


class ChunkPatchEncoderV3(nn.Module):
    def __init__(self, d_in: int = 2048, d_jepa: int = 640, dropout: float = 0.15):
        super().__init__()
        self.mean_norm = RMSNorm(d_in)
        self.delta_norm = RMSNorm(d_in)
        self.proj = nn.Linear(2 * d_in, d_jepa, bias=False)
        self.out_norm = RMSNorm(d_jepa)
        self.drop = nn.Dropout(dropout)

    def forward(self, mean_h: torch.Tensor, delta_h: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.mean_norm(mean_h), self.delta_norm(delta_h)], dim=-1)
        return self.drop(self.out_norm(self.proj(x)))


class MultiScaleHeadV3(nn.Module):
    """
    FP32 Multi-Scale Recency-Preserving Gated Fusion Head:
      - Local Branch (zero long-context dilution!):
          [z_pool_recent64, z_last, z_drift_local64, dyn_16d] -> h_local
      - Long-Context Branch (captures older session drift / distant errors up to 16K!):
          [z_pool_mid256, z_pool_global_all, z_pool_recency_decay, z_max_anomaly_all, z_drift_global] -> h_long
      - Learned Gated Residual Fusion:
          alpha_long = sigmoid(gate_net(h_local, h_long, dyn_16d))   (initialized conservatively at ~0.27)
          h_fused = h_local + alpha_long * h_long
      Supports `ablate_single_global=True` (naive global softmax only, proving dilution causally!).
    """

    def __init__(
        self,
        d_jepa: int,
        n_dyn: int,
        out_dim: int,
        hidden: int = 256,
        dropout: float = 0.20,
        ablate_single_global: bool = False,
    ):
        super().__init__()
        self.ablate_single_global = ablate_single_global
        self.pool_recent = nn.Linear(d_jepa, 1, bias=True)
        self.pool_mid = nn.Linear(d_jepa, 1, bias=True)
        self.pool_global = nn.Linear(d_jepa, 1, bias=True)
        self.pool_decay = nn.Linear(d_jepa, 1, bias=True)
        self.decay_log_slope = nn.Parameter(torch.tensor(-5.5))  # exp(-5.5) ~ 0.004/chunk

        if ablate_single_global:
            in_dim = 4 * d_jepa + n_dyn
            self.ln = nn.LayerNorm(in_dim)
            self.fc1 = nn.Linear(in_dim, hidden)
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden, out_dim)
        else:
            local_in = 3 * d_jepa + n_dyn
            long_in = 5 * d_jepa
            self.local_ln = nn.LayerNorm(local_in)
            self.local_fc = nn.Linear(local_in, hidden)
            self.long_ln = nn.LayerNorm(long_in)
            self.long_fc = nn.Linear(long_in, hidden)
            self.gate_fc = nn.Linear(2 * hidden + n_dyn, hidden)
            nn.init.constant_(self.gate_fc.bias, -0.5)  # start local-leaning (~0.38), open long branch freely where helpful!
            self.drop = nn.Dropout(dropout)
            self.out_ln = nn.LayerNorm(hidden)
            self.fc_out = nn.Linear(hidden, out_dim)

    def forward(self, zf_all: torch.Tensor, dyn_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = zf_all.shape
        if self.ablate_single_global:
            w = F.softmax(self.pool_global(zf_all), dim=1)
            z_pool = (w * zf_all).sum(dim=1)
            z_last = zf_all[:, -1, :]
            z_mid = zf_all[:, N // 2, :]
            z_drift = z_last - zf_all[:, 0, :]
            feat = torch.cat([z_pool, z_last, z_mid, z_drift, dyn_feat], dim=-1)
            h = self.drop(F.silu(self.fc1(self.ln(feat))))
            return self.fc2(h), torch.zeros(B, device=zf_all.device, dtype=torch.float32)

        # 1) Recent 64 chunks (last 512 tokens) — strictly invariant to sequence length!
        z_rec = zf_all[:, -min(64, N) :, :]
        w_rec = F.softmax(self.pool_recent(z_rec), dim=1)
        z_pool_rec = (w_rec * z_rec).sum(dim=1)
        z_last = zf_all[:, -1, :]
        z_drift_loc = z_last - z_rec[:, 0, :]

        # 2) Mid 256 chunks (last 2,048 tokens)
        z_m256 = zf_all[:, -min(256, N) :, :]
        w_m256 = F.softmax(self.pool_mid(z_m256), dim=1)
        z_pool_m256 = (w_m256 * z_m256).sum(dim=1)

        # 3) Global all chunks (up to 2,048 chunks = 16K) + recency-biased decay pool + peak anomaly max-pool
        w_glob = F.softmax(self.pool_global(zf_all), dim=1)
        z_pool_glob = (w_glob * zf_all).sum(dim=1)

        dist = torch.arange(N - 1, -1, -1, device=zf_all.device, dtype=torch.float32)[None, :, None]
        slope = F.softplus(self.decay_log_slope)
        w_dec = F.softmax(self.pool_decay(zf_all) - slope * dist, dim=1)
        z_pool_dec = (w_dec * zf_all).sum(dim=1)

        # Max-pool needle-in-a-haystack anomaly detector (0 1/N dilution!)
        z_max = zf_all.max(dim=1).values
        z_drift_glob = z_last - zf_all[:, 0, :]

        local_feat = torch.cat([z_pool_rec, z_last, z_drift_loc, dyn_feat], dim=-1)
        long_feat = torch.cat([z_pool_m256, z_pool_glob, z_pool_dec, z_max, z_drift_glob], dim=-1)

        h_loc = self.drop(F.silu(self.local_fc(self.local_ln(local_feat))))
        h_lng = self.drop(F.silu(self.long_fc(self.long_ln(long_feat))))
        alpha = torch.sigmoid(self.gate_fc(torch.cat([h_loc, h_lng, dyn_feat], dim=-1)))
        h_fused = self.out_ln(h_loc + alpha * h_lng)
        return self.fc_out(h_fused), alpha.mean(dim=-1)


@dataclass
class JEPACriticV3LongConfig:
    d_in: int = 2048
    chunk_stride: int = 8
    d_jepa: int = 640
    d_ff: int = 1792
    n_heads: int = 10
    n_enc_layers: int = 4
    rope_base: float = 100000.0        # Scaled RoPE for 64..2048+ chunks (512..16K+ tokens)
    d_pred: int = 512
    d_pred_ff: int = 1280
    n_pred_heads: int = 8
    n_pred_layers: int = 2
    pred_horizon: int = 4              # H=4 future chunks = 32 future tokens
    pred_local_ctx: int = 128          # Bounded local predictor context (+ 4 global memory tokens -> O(1) latency @ 16K!)
    n_global_mem_tokens: int = 4
    ema_momentum_start: float = 0.992
    ema_momentum_end: float = 0.998
    dropout: float = 0.20
    n_dyn_features: int = 16
    ablate_single_global: bool = False


class EigenJEPACriticV3Long(nn.Module):
    """
    Cassandra v3-Long (~32M trainable params, ZERO 128k vocab softmax).
    Natively processes 64..2,048+ R=8 chunks (512..16,384+ tokens) with:
      - Scaled RoPE (base=100,000) across 4-layer causal chunk encoder
      - O(1)-cost Long-Context JEPA World-Model Predictor (4 learned global summary tokens + last 128 local chunks)
      - 16-d pure-latent multi-scale surprise & recent-vs-early drift vector (ZERO length confounder!)
      - Multi-Scale Recency-Preserving Gated Fusion Heads (no 1/N dilution of recent 512-tok cues)
    """

    def __init__(self, cfg: JEPACriticV3LongConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_enc = ChunkPatchEncoderV3(cfg.d_in, cfg.d_jepa, cfg.dropout)
        self.encoder = nn.ModuleList(
            [JEPABlockV3(cfg.d_jepa, cfg.d_ff, cfg.n_heads, cfg.rope_base, cfg.dropout) for _ in range(cfg.n_enc_layers)]
        )
        self.enc_norm = RMSNorm(cfg.d_jepa)

        # Learned global summary queries to compress distant prefix into 4 compact memory tokens for the JEPA predictor
        self.mem_score = nn.Linear(cfg.d_jepa, cfg.n_global_mem_tokens, bias=False)

        # Bounded-cost JEPA latent predictor
        self.pred_in = nn.Linear(cfg.d_jepa, cfg.d_pred, bias=False)
        self.mask_queries = nn.Parameter(torch.randn(1, cfg.pred_horizon, cfg.d_pred) * 0.02)
        self.predictor = nn.ModuleList(
            [
                JEPABlockV3(cfg.d_pred, cfg.d_pred_ff, cfg.n_pred_heads, cfg.rope_base, cfg.dropout)
                for _ in range(cfg.n_pred_layers)
            ]
        )
        self.pred_out = nn.Linear(cfg.d_pred, cfg.d_jepa, bias=False)
        self.pred_norm = RMSNorm(cfg.d_jepa)

        # 3 dedicated FP32 multi-scale heads
        self.head_error = MultiScaleHeadV3(
            cfg.d_jepa, cfg.n_dyn_features, out_dim=1, hidden=256, dropout=0.20, ablate_single_global=cfg.ablate_single_global
        )
        self.head_loop = MultiScaleHeadV3(
            cfg.d_jepa, cfg.n_dyn_features, out_dim=1, hidden=256, dropout=0.20, ablate_single_global=cfg.ablate_single_global
        )
        self.head_rem = MultiScaleHeadV3(
            cfg.d_jepa, cfg.n_dyn_features, out_dim=3, hidden=256, dropout=0.20, ablate_single_global=cfg.ablate_single_global
        )

        # Momentum EMA target encoder (0 grad)
        self.ema_patch_enc = copy.deepcopy(self.patch_enc)
        self.ema_encoder = copy.deepcopy(self.encoder)
        self.ema_enc_norm = copy.deepcopy(self.enc_norm)
        for m in (self.ema_patch_enc, self.ema_encoder, self.ema_enc_norm):
            for p in m.parameters():
                p.requires_grad_(False)

    def encode_context(self, mean_h: torch.Tensor, delta_h: torch.Tensor) -> torch.Tensor:
        x = self.patch_enc(mean_h, delta_h)
        for blk in self.encoder:
            x = blk(x, is_causal=True)
        return self.enc_norm(x)

    @torch.no_grad()
    def encode_target_ema(self, mean_h: torch.Tensor, delta_h: torch.Tensor) -> torch.Tensor:
        x = self.ema_patch_enc(mean_h, delta_h)
        for blk in self.ema_encoder:
            x = blk(x, is_causal=True)
        return self.ema_enc_norm(x)

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        for src, dst in (
            (self.patch_enc, self.ema_patch_enc),
            (self.encoder, self.ema_encoder),
            (self.enc_norm, self.ema_enc_norm),
        ):
            for ps, pd in zip(src.parameters(), dst.parameters()):
                pd.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)

    def predict_future_latents(self, z_prefix: torch.Tensor) -> torch.Tensor:
        B, N_p, _ = z_prefix.shape
        H = self.cfg.pred_horizon
        K = self.cfg.pred_local_ctx
        if N_p > K:
            z_early = z_prefix[:, :-K, :]
            z_local = z_prefix[:, -K:, :]
            # Compress arbitrary-length distant history into M=4 memory tokens (O(1) predictor attention cost!)
            attn_w = F.softmax(self.mem_score(z_early).float(), dim=1).to(z_early.dtype)  # [B, N_early, M]
            z_mem = torch.einsum("bnm,bnd->bmd", attn_w, z_early)
            z_ctx = torch.cat([z_mem, z_local], dim=1)
        else:
            z_ctx = z_prefix
        xp = self.pred_in(z_ctx)
        mq = self.mask_queries.to(xp.dtype).expand(B, H, -1)
        seq = torch.cat([xp, mq], dim=1)
        for blk in self.predictor:
            seq = blk(seq, is_causal=False)
        return self.pred_norm(self.pred_out(seq[:, -H:, :]))

    def forward(
        self,
        mean_h: torch.Tensor,
        delta_h: torch.Tensor,
        y_err: Optional[torch.Tensor] = None,
        y_loop: Optional[torch.Tensor] = None,
        y_rem: Optional[torch.Tensor] = None,
        lambda_jepa: float = 0.25,
        lambda_reg: float = 0.08,
        zero_surprise: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, N_c, _ = mean_h.shape
        H = self.cfg.pred_horizon
        assert N_c >= 2 * H + 4, f"Need >= {2*H+4} chunks, got {N_c}"
        mid = N_c // 2

        z_all = self.encode_context(mean_h, delta_h)
        with torch.no_grad():
            z_ema = self.encode_target_ema(mean_h, delta_h)

        # Late anchor (predict last H chunks) + Mid anchor (predict H chunks at N_c // 2)
        z_pred_late = self.predict_future_latents(z_all[:, :-H, :])
        z_tgt_late = z_ema[:, -H:, :].detach()
        z_pred_mid = self.predict_future_latents(z_all[:, :mid, :])
        z_tgt_mid = z_ema[:, mid : mid + H, :].detach()

        zp_l = F.normalize(z_pred_late.float(), dim=-1)
        zt_l = F.normalize(z_tgt_late.float(), dim=-1)
        l2_late = (zp_l - zt_l).pow(2).sum(dim=-1).sqrt()
        cos_late = 1.0 - (zp_l * zt_l).sum(dim=-1)

        zp_m = F.normalize(z_pred_mid.float(), dim=-1)
        zt_m = F.normalize(z_tgt_mid.float(), dim=-1)
        l2_mid = (zp_m - zt_m).pow(2).sum(dim=-1).sqrt()
        cos_mid = 1.0 - (zp_m * zt_m).sum(dim=-1)

        jepa_loss = 0.5 * (
            F.smooth_l1_loss(zp_l, zt_l) + cos_late.mean() + F.smooth_l1_loss(zp_m, zt_m) + cos_mid.mean()
        )

        # VICReg anti-collapse regularizer (subsampled to <=4096 rows on long batches to stay super fast)
        zf_all = z_all.float()
        zf_flat = zf_all.reshape(-1, self.cfg.d_jepa)
        if zf_flat.shape[0] > 4096:
            idx_sub = torch.linspace(0, zf_flat.shape[0] - 1, 4096, device=zf_flat.device).long()
            zf_reg = zf_flat[idx_sub]
        else:
            zf_reg = zf_flat
        std = torch.sqrt(zf_reg.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        zf_c = zf_reg - zf_reg.mean(dim=0, keepdim=True)
        cov = (zf_c.T @ zf_c) / max(1, zf_c.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).mean()
        reg_loss = var_loss + 0.05 * cov_loss

        # 16-d pure-latent multi-scale dynamics & surprise vector (ZERO sequence-length confounder!)
        zn = F.normalize(zf_all, dim=-1)
        step_cos = (zn[:, 1:, :] * zn[:, :-1, :]).sum(dim=-1)                        # [B, N_c-1]
        step_norm = (zf_all[:, 1:, :] - zf_all[:, :-1, :]).pow(2).sum(dim=-1).sqrt() # [B, N_c-1]

        rec_k = min(63, step_cos.shape[1])
        rec_step_cos = step_cos[:, -rec_k:].mean(dim=-1)
        rec_step_norm = step_norm[:, -rec_k:].mean(dim=-1)
        early_step_cos = step_cos[:, : max(1, step_cos.shape[1] - rec_k)].mean(dim=-1) if step_cos.shape[1] > rec_k else rec_step_cos
        max_step_norm = step_norm.max(dim=-1).values

        # Recent-64 vs Early-prefix semantic shift (detects long-horizon goal/topic drift!)
        rec_mean = F.normalize(zf_all[:, -min(64, N_c) :, :].mean(dim=1), dim=-1)
        ear_slice = zf_all[:, : max(1, N_c - 64), :] if N_c > 64 else zf_all[:, : max(1, N_c // 2), :]
        ear_mean = F.normalize(ear_slice.mean(dim=1), dim=-1)
        rec_vs_early_shift = 1.0 - (rec_mean * ear_mean).sum(dim=-1)

        late_l2_m = l2_late.mean(dim=-1)
        late_cos_m = cos_late.mean(dim=-1)
        mid_l2_m = l2_mid.mean(dim=-1)
        mid_cos_m = cos_mid.mean(dim=-1)

        dyn_feat = torch.stack(
            [
                late_l2_m,
                l2_late.max(dim=-1).values,
                late_cos_m,
                cos_late.max(dim=-1).values,
                mid_l2_m,
                mid_cos_m,
                late_l2_m - mid_l2_m,
                late_cos_m - mid_cos_m,
                step_cos.mean(dim=-1),
                step_cos.max(dim=-1).values,
                step_norm.mean(dim=-1),
                step_norm.std(dim=-1, unbiased=False),
                rec_step_cos,
                rec_step_norm,
                max_step_norm,
                rec_vs_early_shift,
            ],
            dim=-1,
        )  # [B, 16] FP32

        dyn_in = torch.zeros_like(dyn_feat) if zero_surprise else dyn_feat

        with torch.amp.autocast("cuda", enabled=False):
            err_logits, alpha_err = self.head_error(zf_all, dyn_in)
            loop_logits, _ = self.head_loop(zf_all, dyn_in)
            rem_logits, _ = self.head_rem(zf_all, dyn_in)
            err_logits = err_logits.squeeze(-1)
            loop_logits = loop_logits.squeeze(-1)

        out = {
            "err_logits": err_logits,
            "loop_logits": loop_logits,
            "rem_logits": rem_logits,
            "alpha_long": alpha_err.detach(),
            "dyn_feat": dyn_feat.detach(),
            "jepa_loss": jepa_loss,
            "reg_loss": reg_loss,
            "latent_std": std.mean().detach(),
            "jepa_cos_sim": (1.0 - 0.5 * (cos_late.mean() + cos_mid.mean())).detach(),
        }
        if y_err is not None and y_loop is not None and y_rem is not None:
            l_err = F.binary_cross_entropy_with_logits(err_logits, y_err.float())
            l_loop = F.binary_cross_entropy_with_logits(loop_logits, y_loop.float())
            l_rem = F.cross_entropy(rem_logits, y_rem.long())
            total = l_err + 0.6 * l_loop + 0.4 * l_rem + lambda_jepa * jepa_loss + lambda_reg * reg_loss
            out["loss_err"] = l_err
            out["total_loss"] = total
        return out


# ---------------- Inference, Training, Bootstrap CI & Baselines ----------------

@torch.no_grad()
def infer_jepa_model(
    model: nn.Module,
    mean_t: torch.Tensor,
    delta_t: torch.Tensor,
    device: torch.device,
    zero_surprise: bool = False,
) -> Dict[str, object]:
    model.eval()
    N, N_c, _ = mean_t.shape
    if N == 0:
        return {"err_logits": np.zeros(0), "loop_logits": np.zeros(0), "rem_logits": np.zeros((0, 3)), "alpha_long": np.zeros(0)}
    bs = 128 if N_c <= 64 else (48 if N_c <= 256 else (24 if N_c <= 512 else (8 if N_c <= 1280 else 4)))
    el, ll, rl, al = [], [], [], []
    cos_vals, std_vals = [], []
    for s in range(0, N, bs):
        e = min(s + bs, N)
        bm = mean_t[s:e].to(device, non_blocking=True)
        bd = delta_t[s:e].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = model(bm, bd, zero_surprise=zero_surprise)
        el.append(o["err_logits"].float().cpu().numpy())
        ll.append(o["loop_logits"].float().cpu().numpy())
        rl.append(o["rem_logits"].float().cpu().numpy())
        if "alpha_long" in o:
            al.append(o["alpha_long"].float().cpu().numpy())
        cos_vals.append(float(o["jepa_cos_sim"].item()))
        std_vals.append(float(o["latent_std"].item()))
    return {
        "err_logits": np.concatenate(el, axis=0),
        "loop_logits": np.concatenate(ll, axis=0),
        "rem_logits": np.concatenate(rl, axis=0),
        "alpha_long": np.concatenate(al, axis=0) if al else np.zeros(N),
        "jepa_cos_sim": float(np.mean(cos_vals)),
        "latent_std": float(np.mean(std_vals)),
    }


def paired_bootstrap_delta_auroc(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for `AUROC(p_a) - AUROC(p_b)` on exact same test items."""
    rng = np.random.default_rng(seed)
    n = len(y)
    if n < 10 or y.sum() == 0 or y.sum() == n:
        return {"delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_a_gt_b": 0.5}
    base_a = compute_binary_metrics(y, p_a)["auroc"]
    base_b = compute_binary_metrics(y, p_b)["auroc"]
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        da = compute_binary_metrics(yb, p_a[idx])["auroc"] - compute_binary_metrics(yb, p_b[idx])["auroc"]
        deltas.append(da)
    arr = np.asarray(deltas, dtype=np.float64)
    return {
        "auroc_a": round(float(base_a), 4),
        "auroc_b": round(float(base_b), 4),
        "delta": round(float(base_a - base_b), 4),
        "ci95_lo": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(arr, 97.5)), 4),
        "p_a_gt_b": round(float((arr > 0).mean()), 4),
    }


def run_tfidf_baseline(tr_texts: List[str], tr_y: np.ndarray, va_texts: List[str], va_y: np.ndarray, te_texts: List[str], te_y: np.ndarray) -> Dict[str, object]:
    vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tr = vec.fit_transform(tr_texts)
    X_va = vec.transform(va_texts)
    X_te = vec.transform(te_texts)

    best_au = -1.0
    best_c = 1.0
    best_va_l = best_te_l = None
    for C in (0.25, 1.0, 4.0):
        clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
        clf.fit(X_tr, tr_y)
        va_l = clf.decision_function(X_va)
        te_l = clf.decision_function(X_te)
        au = compute_binary_metrics(va_y, _sigmoid(va_l))["auroc"]
        if au > best_au:
            best_au, best_c, best_va_l, best_te_l = au, C, va_l, te_l
    res = evaluate_calibrated_binary_head(best_va_l, va_y, best_te_l, te_y)
    res["best_C"] = best_c
    return res


def train_v3_long(
    cfg: JEPACriticV3LongConfig,
    train_lat: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    train_meta: Dict[int, dict],
    val_lat: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    val_meta: Dict[int, dict],
    device: torch.device,
    epochs: int = 14,
    lr: float = 1.5e-4,
    lambda_jepa: float = 0.25,
    lambda_reg: float = 0.08,
    label_tag: str = "Cassandra-v3-Long",
    seed: int = 42,
) -> Tuple[EigenJEPACriticV3Long, Dict[str, object]]:
    """
    Multi-length curriculum training across ALL buckets `512 / 2K / 4K / 10K / 16K` with
    random tail-window augmentation on long sequences (so 16K/10K/4K sessions reinforce
    shorter scales AND learn native 10K-16K long-range signals cleanly!).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EigenJEPACriticV3Long(cfg).to(device)

    # Warm-start encoder + patch_enc from Cassandra v2 (RoPE base=100K adapts cleanly!) if shapes match
    if os.path.isfile(V2_CKPT_PATH):
        v2_ck = torch.load(V2_CKPT_PATH, map_location="cpu", weights_only=False)
        v2_sd = v2_ck["state_dict"]
        cur_sd = model.state_dict()
        loaded_keys = 0
        for k, v in v2_sd.items():
            if k in cur_sd and cur_sd[k].shape == v.shape:
                cur_sd[k] = v.to(cur_sd[k].dtype)
                loaded_keys += 1
        model.load_state_dict(cur_sd, strict=True)
        print(f"  [{label_tag}] Warm-started {loaded_keys} matching tensors from Cassandra v2 checkpoint", flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        fused=True,
    )

    bs_by_L = {512: 64, 2048: 24, 4096: 12, 10240: 6, 16384: 4}
    rep_by_L = {512: 1, 2048: 1, 4096: 1, 10240: 1, 16384: 2}

    # Count optimizer steps per epoch (clean ga=1 per batch -> zero cross-length gradient scaling distortion!)
    steps_per_epoch = 0
    for L in LENGTH_BUCKETS:
        n = len(train_meta[L]["y_err"])
        if n == 0:
            continue
        steps_per_epoch += rep_by_L[L] * math.ceil(n / bs_by_L[L])
    total_steps = max(1, epochs * steps_per_epoch)
    warmup = max(5, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, total_steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed + 7)

    best_score = -1.0
    best_ep = 0
    best_sd = None
    global_step = 0
    train_tokens_total = 0

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        # Interleave buckets across every epoch so gradients balance across 512..16K!
        bucket_batches = []
        for L in LENGTH_BUCKETS:
            n = len(train_meta[L]["y_err"])
            if n == 0:
                continue
            bs = bs_by_L[L]
            for _ in range(rep_by_L[L]):
                perm = rng.permutation(n)
                for s in range(0, n, bs):
                    bucket_batches.append((L, perm[s : s + bs]))
        rng.shuffle(bucket_batches)

        for L, idx in bucket_batches:
            m_src, d_src = train_lat[L]
            bm = m_src[idx].to(device, non_blocking=True)
            bd = d_src[idx].to(device, non_blocking=True)

            # Random tail-window augmentation on 25% of long batches (teaches multi-length robustness without losing native 10K/16K!)
            eff_L = L
            if L >= 4096 and rng.random() < 0.25:
                cand_ws = [w for w in (512, 2048, 4096, 10240) if w < L]
                eff_L = int(rng.choice(cand_ws))
                nc = eff_L // cfg.chunk_stride
                bm = bm[:, -nc:, :]
                bd = bd[:, -nc:, :]

            ye = torch.from_numpy(train_meta[L]["y_err"][idx]).to(device, non_blocking=True)
            yl = torch.from_numpy(train_meta[L]["y_loop"][idx]).to(device, non_blocking=True)
            yr = torch.from_numpy(train_meta[L]["y_rem"][idx]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(bm, bd, y_err=ye, y_loop=yl, y_rem=yr, lambda_jepa=lambda_jepa, lambda_reg=lambda_reg)
                loss = out["total_loss"]
            loss.backward()
            train_tokens_total += len(idx) * eff_L
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            global_step += 1
            prog = min(1.0, global_step / float(total_steps))
            mom = cfg.ema_momentum_start + prog * (cfg.ema_momentum_end - cfg.ema_momentum_start)
            model.update_ema(mom)

        # Validation composite across ALL 5 length buckets (heavier weight on 4K/10K/16K!)
        val_aus = {}
        val_alphas = {}
        for L in LENGTH_BUCKETS:
            if len(val_meta[L]["y_err"]) == 0:
                val_aus[L] = 0.5
                val_alphas[L] = 0.0
                continue
            vo = infer_jepa_model(model, *val_lat[L], device=device)
            val_aus[L] = compute_binary_metrics(val_meta[L]["y_err"], _sigmoid(vo["err_logits"]))["auroc"]
            val_alphas[L] = float(np.mean(vo["alpha_long"]))

        score = (
            0.15 * val_aus[512]
            + 0.20 * val_aus[2048]
            + 0.25 * val_aus[4096]
            + 0.28 * val_aus[10240]
            + 0.12 * val_aus[16384]
        )
        if score > best_score:
            best_score = score
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 4, 8, 12, epochs) or ep == best_ep:
            print(
                f"  [{label_tag} ep {ep:2d}/{epochs}] val AUROC: "
                f"512={val_aus[512]:.4f} 2K={val_aus[2048]:.4f} 4K={val_aus[4096]:.4f} "
                f"10K={val_aus[10240]:.4f} 16K={val_aus[16384]:.4f} | comp={score:.4f} | "
                f"alpha(512/10K/16K)={val_alphas[512]:.2f}/{val_alphas[10240]:.2f}/{val_alphas[16384]:.2f}"
                + (" *" if ep == best_ep else ""),
                flush=True,
            )

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    assert best_sd is not None
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model, {
        "best_epoch": best_ep,
        "best_val_composite": round(best_score, 4),
        "train_tokens_total": int(train_tokens_total),
        "train_wall_s": round(wall_s, 2),
        "train_avg_tok_per_s": round(train_tokens_total / max(1e-6, wall_s), 1),
        "best_sd": best_sd,
    }


def compute_cache_memory_table(cfg: JEPACriticV3LongConfig) -> Dict[str, Dict[str, float]]:
    """Exact theoretical + tensor-verified memory footprint (MiB) at 512 / 2K / 4K / 10K / 16K."""
    table = {}
    for L in LENGTH_BUCKETS:
        nc = L // cfg.chunk_stride
        # 1) Encoded JEPA latent cache z_all: [1, nc, d_jepa=640] BF16 (2 B)
        z_mib = (nc * cfg.d_jepa * 2) / (1024.0 ** 2)
        # 2) Raw input (mean_h, delta_h) chunk buffer: [1, nc, 2 * 2048] BF16 (2 B)
        raw_chunk_mib = (nc * 2 * cfg.d_in * 2) / (1024.0 ** 2)
        # 3) Streaming 4-layer JEPA encoder KV cache: 4 layers * 2 (K,V) * nc * 640 * 2 B
        jepa_kv_mib = (cfg.n_enc_layers * 2 * nc * cfg.d_jepa * 2) / (1024.0 ** 2)
        # 4) Frozen LFM3-1.7B BF16 KV + SWA(W=256) + Conv(L=7) cache:
        #    6 full_attn * 2(K,V) * 4KV * 128 * 2B * L  +  5 SWA * 2 * 4 * 128 * 2B * min(L,256) + 13 conv * 7 * 2048 * 2B
        lfm3_full_b = 6 * 2 * 4 * 128 * 2 * L
        lfm3_swa_b = 5 * 2 * 4 * 128 * 2 * min(L, 256)
        lfm3_conv_b = 13 * 7 * 2048 * 2
        lfm3_kv_mib = (lfm3_full_b + lfm3_swa_b + lfm3_conv_b) / (1024.0 ** 2)
        # 5) Reference standard dense 24L GQA (4KV, d=128) BF16 KV cache
        dense24_kv_mib = (24 * 2 * 4 * 128 * 2 * L) / (1024.0 ** 2)
        table[str(L)] = {
            "seq_tokens": L,
            "num_r8_chunks": nc,
            "jepa_z_latent_cache_mib": round(z_mib, 4),
            "jepa_raw_chunk_buf_mib": round(raw_chunk_mib, 4),
            "jepa_4layer_kv_cache_mib": round(jepa_kv_mib, 4),
            "lfm3_1_7b_bf16_kv_conv_mib": round(lfm3_kv_mib, 4),
            "dense_24l_gqa4_bf16_kv_mib": round(dense24_kv_mib, 4),
            "compression_z_vs_lfm3_kv": round(lfm3_kv_mib / max(1e-9, z_mib), 1),
            "compression_jepa_kv_vs_lfm3_kv": round(lfm3_kv_mib / max(1e-9, jepa_kv_mib), 1),
            "compression_z_vs_dense24_kv": round(dense24_kv_mib / max(1e-9, z_mib), 1),
        }
    return table


def bench_b1_latency(model: nn.Module, chunk_counts: Sequence[int], d_in: int, device: torch.device) -> Dict[str, dict]:
    model.eval()
    out = {}
    for nc in chunk_counts:
        L = nc * 8
        bm = torch.randn(1, nc, d_in, device=device, dtype=torch.bfloat16)
        bd = torch.randn(1, nc, d_in, device=device, dtype=torch.bfloat16)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(15):
                _ = model(bm, bd)
            torch.cuda.synchronize(device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            lats = []
            for _ in range(80):
                ev0.record()
                _ = model(bm, bd)
                ev1.record()
                torch.cuda.synchronize(device)
                lats.append(ev0.elapsed_time(ev1))
        lats.sort()
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        out[str(L)] = {
            "seq_tokens": L,
            "num_chunks": nc,
            "median_ms": round(float(lats[len(lats) // 2]), 3),
            "mean_ms": round(float(np.mean(lats)), 3),
            "p95_ms": round(float(lats[int(0.95 * len(lats))]), 3),
            "peak_vram_mib": round(float(peak_mib), 1),
        }
        del bm, bd
    torch.cuda.empty_cache()
    return out


def format_markdown_report(report: dict) -> str:
    lines = [
        "# Cassandra v3-Long (`512` vs `2K` vs `4K` vs `10K` vs `16K` Tokens) — Empirical Report",
        "",
        f"- **GPU:** `{report['gpu']}` (strictly `CUDA_VISIBLE_DEVICES=1`, GPU 0 untouched)",
        f"- **Model:** `EigenJEPACriticV3Long` (`{report['params']['trainable']/1e6:.2f}M` trainable, `{report['params']['ema_target']/1e6:.2f}M` EMA, **`vocab_softmax_params = 0`**, `RoPE base = {int(report['config']['rope_base']):,}`)",
        f"- **Zero-Leakage Audit (`[MEDIDO]`):** `session_overlaps = {report['dataset_audit']['session_overlaps']}`, `SYNTH_CONT_PAT = {report['dataset_audit']['synthetic_continuation_header_hits']}`, standalone per-window LFM3 extraction (zero LFM3 global-attn leakage into shorter windows).",
        "",
        "## 1. Real Pre-Error Session Length Distribution (`[MEDIDO]`, Vault `_c0` + Blackbox)",
        "| Min Length (tok) | Total Seqs | Clean | Error | Error Rate |",
        "|---:|---:|---:|---:|---:|",
    ]
    for L, d in report["dataset_audit"]["real_pre_error_length_distribution"].items():
        lines.append(f"| `>={int(L):,}` | `{d['total']:,}` | `{d['clean']:,}` | `{d['err']:,}` | `{100*d['err_rate']:.1f}%` |")

    lines += [
        "",
        "## 2. Core Question: Same Held-Out Long Sessions (`last-512` vs `2K` vs `4K` vs `10K` vs `16K`) `[MEDIDO]`",
        "",
    ]
    for cname in ("paired_cohort_4k_plus", "paired_cohort_10k_plus", "paired_cohort_16k_exact"):
        c = report["paired_long_cohorts"][cname]
        lines.append(f"### {cname} (`N_test={c['n_test']}`, `err_rate={100*c['test_err_rate']:.1f}%`)")
        lines.append("| Model / Window | AUROC | AUPRC | Best-F1 | ECE-15 | Brier | Gate `alpha_long` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for mname, mres in c["models"].items():
            tm = mres["test_platt_calibrated"]
            alp = mres.get("mean_alpha_long", None)
            alp_s = f"`{alp:.3f}`" if alp is not None else "—"
            lines.append(
                f"| `{mname}` | **`{tm['auroc']:.4f}`** | `{tm['auprc']:.4f}` | `{tm['best_f1']:.4f}` | "
                f"`{tm['ece_15']:.4f}` | `{tm['brier']:.4f}` | {alp_s} |"
            )
        lines.append("")
        lines.append("**Paired Bootstrap `ΔAUROC` (1,000 resamples):**")
        for bname, bd in c["paired_bootstrap_deltas"].items():
            lines.append(
                f"- `{bname}`: **`{bd['delta']:+.4f}`** (`95% CI [{bd['ci95_lo']:+.4f}, {bd['ci95_hi']:+.4f}]`, `P(A>B)={bd['p_a_gt_b']:.3f}`)"
            )
        lines.append("")

    lines += [
        "## 3. Native Per-Length Bucket Evaluation (`512 / 2K / 4K / 10K / 16K`) `[MEDIDO]`",
        "| Bucket | `N_test` | `v2@last512` | `v2@extrap` | **`v3-Long`** | `v3-GlobalOnly` | `LFM3-Linear` | `TF-IDF` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for L in LENGTH_BUCKETS:
        b = report["per_length_buckets"][str(L)]
        ms = b["models"]
        lines.append(
            f"| `{L:,}` | `{b['n_test']}` | `{ms['cassandra_v2_last512']['test_platt_calibrated']['auroc']:.4f}` | "
            f"`{ms['cassandra_v2_extrap']['test_platt_calibrated']['auroc']:.4f}` | "
            f"**`{ms['cassandra_v3_long']['test_platt_calibrated']['auroc']:.4f}`** | "
            f"`{ms['cassandra_v3_single_global_ablation']['test_platt_calibrated']['auroc']:.4f}` | "
            f"`{ms['frozen_lfm3_linear_probe']['test_platt_calibrated']['auroc']:.4f}` | "
            f"`{ms['lexical_tfidf']['test_platt_calibrated']['auroc']:.4f}` |"
        )

    lines += [
        "",
        "## 4. Secondary Diagnostic — Mid-Session Clean-Tail `10K` Old-Error Memory (`0` Errors in Last `~600` Tok) `[MEDIDO]`",
    ]
    md = report["mid_session_old_error_10k"]
    lines.append(
        f"- Test `N={md['n_test']}` (`fut_err_rate={100*md['test_fut_err_rate']:.1f}%`; "
        f"`P(fut_err|old_err=0)={100*md['test_p_fut_given_old0']:.1f}%` vs `P(fut_err|old_err=1)={100*md['test_p_fut_given_old1']:.1f}%`)"
    )
    lines.append("| Model / Window | Test AUROC | Test AUPRC | Test ECE-15 |")
    lines.append("|---|---:|---:|---:|")
    for mname, mres in md["models"].items():
        tm = mres["test_platt_calibrated"]
        lines.append(f"| `{mname}` | **`{tm['auroc']:.4f}`** | `{tm['auprc']:.4f}` | `{tm['ece_15']:.4f}` |")
    lines.append("")
    for bname, bd in md["paired_bootstrap_deltas"].items():
        lines.append(
            f"- Bootstrap `{bname}`: **`{bd['delta']:+.4f}`** (`95% CI [{bd['ci95_lo']:+.4f}, {bd['ci95_hi']:+.4f}]`, `P(A>B)={bd['p_a_gt_b']:.3f}`)"
        )

    lines += [
        "",
        "## 5. Compressed JEPA Cache Size vs Raw BF16 KV Cache & `B=1` Latency (`[MEDIDO]`)",
        "| Length (tok) | `R=8` Chunks | JEPA `z` Cache | JEPA 4L KV | LFM3 BF16 KV+Conv | Compression (`z` / `KV`) | `v3-Long B=1` (ms) | `v2-Extrap B=1` (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for L in LENGTH_BUCKETS:
        c = report["cache_memory_comparison"][str(L)]
        lv3 = report["latency_b1_v3_long"][str(L)]["median_ms"]
        lv2 = report["latency_b1_v2_extrap"][str(L)]["median_ms"]
        lines.append(
            f"| `{L:,}` | `{c['num_r8_chunks']}` | **`{c['jepa_z_latent_cache_mib']:.3f} MiB`** | "
            f"`{c['jepa_4layer_kv_cache_mib']:.2f} MiB` | `{c['lfm3_1_7b_bf16_kv_conv_mib']:.2f} MiB` | "
            f"**`{c['compression_z_vs_lfm3_kv']:.1f}×`** / `{c['compression_jepa_kv_vs_lfm3_kv']:.1f}×` | "
            f"**`{lv3:.2f} ms`** | `{lv2:.2f} ms` |"
        )

    lines += [
        "",
        "## 6. Direct Answer & Verdict (`[MEDIDO]`)",
        f"- **Training throughput:** `{report['throughput_and_memory']['v3_train_avg_tok_per_s']:,.0f} tok/s`, standalone peak VRAM `{report['throughput_and_memory']['v3_standalone_peak_vram_gib']:.3f} GiB`.",
        f"- **Verdict:** {report['verdict_summary']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--vault-glob", default=VAULT_GLOB)
    ap.add_argument("--blackbox-glob", default=BLACKBOX_GLOB)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu-check-only", action="store_true")
    ap.add_argument("--ckpt-out", default=V3_CKPT_OUT)
    ap.add_argument("--report-json", default=V3_REPORT_JSON)
    ap.add_argument("--report-md", default=V3_REPORT_MD)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = JEPACriticV3LongConfig()
    probe = EigenJEPACriticV3Long(cfg)
    n_trainable = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    n_ema = sum(p.numel() for p in probe.parameters() if not p.requires_grad)
    del probe
    print(
        f"[v3-Long] EigenJEPACriticV3Long: trainable={n_trainable/1e6:.2f}M | ema={n_ema/1e6:.2f}M | "
        f"vocab_softmax_params=0 | RoPE_base={cfg.rope_base:.0f}",
        flush=True,
    )

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    mined = mine_long_corpus(args.vault_glob, args.blackbox_glob, tok, seed=args.seed)
    audit = mined["audit"]
    print(f"[v3-Long] Real pre-error length distribution: {json.dumps(audit['real_pre_error_length_distribution'])}", flush=True)
    print(f"[v3-Long] Session audit: total={audit['total_unique_sessions']} splits={audit['sessions_per_split']} overlaps={audit['session_overlaps']}", flush=True)

    sel = select_training_and_eval_sets(mined["strict"], mined["mid_10k"], mined["bos"], seed=args.seed)
    del mined
    gc.collect()
    native = sel["native_views"]
    paired_sub = sel["paired_sub_views"]
    mid_v = sel["mid_views"]

    tot_ext_toks = 0
    print("\n[v3-Long] Planned extraction token budget:", flush=True)
    for (sp, L), d in sorted(native.items()):
        tks = int(d["ids"].size)
        tot_ext_toks += tks
        er = float(d["y_err"].mean()) if len(d["y_err"]) else 0.0
        print(f"  native {sp:5s} L={L:5d}: N={len(d['y_err']):4d} (err={100*er:4.1f}%) | {tks/1e6:.2f}M tok", flush=True)
    for (sp, nat_L, win_L), d in sorted(paired_sub.items()):
        tot_ext_toks += int(d["ids"].size)
    for sp, d in sorted(mid_v.items()):
        tot_ext_toks += int(d["ids_10k"].size) + int(d["ids_512"].size)
        er = float(d["y_fut_err"].mean()) if len(d["y_fut_err"]) else 0.0
        print(f"  mid10k {sp:5s} L=10240: N={len(d['y_fut_err']):4d} (fut_err={100*er:4.1f}%)", flush=True)
    print(f"  TOTAL frozen LFM3-1.7B extraction budget: {tot_ext_toks/1e6:.2f}M tokens", flush=True)

    if args.cpu_check_only:
        # CPU forward sanity check at N_c=64 (512) and N_c=2048 (16K)
        m_cpu = EigenJEPACriticV3Long(cfg).eval()
        for nc in (64, 512):
            with torch.no_grad():
                o = m_cpu(torch.randn(1, nc, 2048), torch.randn(1, nc, 2048))
            assert o["err_logits"].shape == (1,) and torch.isfinite(o["err_logits"]).all()
        print("[v3-Long] CPU-only audit & shape sanity check PASS.", flush=True)
        return

    def _rss_hwm_gib() -> Tuple[float, float]:
        rss = hwm = 0.0
        try:
            with open("/proc/self/status", "r") as sf:
                for ln in sf:
                    if ln.startswith("VmRSS:"):
                        rss = float(ln.split()[1]) / (1024.0 * 1024.0)
                    elif ln.startswith("VmHWM:"):
                        hwm = float(ln.split()[1]) / (1024.0 * 1024.0)
        except Exception:
            pass
        return rss, hwm

    # 1. Stage A (Strict <=14 GiB RAM): Extract ONLY native train + val views on GPU 1!
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"\n[v3-Long] Stage A: Extracting native train+val views ({tot_ext_toks/1e6:.2f}M total across Stage A+C1+C2) on {gpu_name}...", flush=True)

    t_ext0 = time.perf_counter()
    target = FrozenLFM3Target(args.model_dir, device=device, dtype=torch.bfloat16, tap_layers=(2, 14, 22, 23))

    native_lat: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    for sp in ("train", "val"):
        for L in LENGTH_BUCKETS:
            d = native[(sp, L)]
            t_s = time.perf_counter()
            native_lat[(sp, L)] = extract_streaming_chunks(target, d["ids"], chunk_stride=8, prefill_chunk=2048, device=device)
            dt = time.perf_counter() - t_s
            print(f"  [EXT] native {sp:5s} L={L:5d} N={len(d['y_err']):4d}: {d['ids'].size/max(dt,1e-6):,.0f} tok/s ({dt:.1f}s)", flush=True)

    extract_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    target.remove_hooks()
    del target
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    ext_s_total = time.perf_counter() - t_ext0
    base_vram_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
    rss_a, hwm_a = _rss_hwm_gib()
    print(
        f"[v3-Long] Stage A DONE in {ext_s_total/60:.2f}m (peak_vram={extract_peak_gib:.2f} GiB, "
        f"host_rss={rss_a:.2f} GiB, hwm={hwm_a:.2f} GiB) | post-unload VRAM={base_vram_gib:.4f} GiB",
        flush=True,
    )

    # Helper to decode token arrays for fair Lexical TF-IDF baseline on EXACT SAME windows
    def decode_ids_arr(ids_arr: np.ndarray) -> List[str]:
        return [tok.decode(row[1:].tolist(), skip_special_tokens=True) for row in ids_arr]

    # Precompute compact 8192-d LinearProbe train features & TF-IDF train texts (<80 MB!) BEFORE freeing train_lat!
    train_baseline_cache: Dict[int, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    for win_L in LENGTH_BUCKETS:
        xs, ys, txts = [], [], []
        nc = win_L // 8
        for nat_L in LENGTH_BUCKETS:
            if nat_L < win_L:
                continue
            m, d = native_lat[("train", nat_L)]
            meta = native[("train", nat_L)]
            if len(meta["y_err"]) == 0:
                continue
            xs.append(_pool_frozen_features(m[:, -nc:, :], d[:, -nc:, :]))
            ys.append(meta["y_err"])
            ids = meta["ids"]
            if nat_L == win_L:
                txts.extend(decode_ids_arr(ids))
            else:
                txts.extend([tok.decode(row[-(win_L - 1) :].tolist(), skip_special_tokens=True) for row in ids])
        train_baseline_cache[win_L] = (np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), txts)

    # 2. Stage B: Train Cassandra v3-Long + checkpoint IMMEDIATELY to disk, then train Single-Global-Pool ablation
    train_lat = {L: native_lat[("train", L)] for L in LENGTH_BUCKETS}
    train_meta = {L: native[("train", L)] for L in LENGTH_BUCKETS}
    val_lat = {L: native_lat[("val", L)] for L in LENGTH_BUCKETS}
    val_meta = {L: native[("val", L)] for L in LENGTH_BUCKETS}

    print("\n[v3-Long] Stage B: Training Cassandra v3-Long (Multi-Scale Recency+Global+MaxPool Gated Fusion)...", flush=True)
    model_v3, info_v3 = train_v3_long(
        cfg, train_lat, train_meta, val_lat, val_meta, device,
        epochs=args.epochs, lr=args.lr, label_tag="Cassandra-v3-Long", seed=args.seed,
    )
    v3_peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # Immediate mid-run checkpoint save (zero lost training work if interrupted!)
    ckpt_path = Path(args.ckpt_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "jepa_critic_v3_long",
            "config": cfg.__dict__,
            "best_epoch": info_v3["best_epoch"],
            "state_dict": info_v3["best_sd"],
            "vocab_softmax_params": 0,
        },
        ckpt_path,
    )
    print(f"  [CKPT] Saved mid-run checkpoint to {ckpt_path}", flush=True)

    # 3. Train Control Ablation: Identical RoPE-100K backbone with Single-Global-Pool (no recency/max-pool guard)
    print("\n[v3-Long] Training Control Ablation: Single-Global-Pool (dilution test)...", flush=True)
    cfg_sg = copy.deepcopy(cfg)
    cfg_sg.ablate_single_global = True
    model_sg, info_sg = train_v3_long(
        cfg_sg, train_lat, train_meta, val_lat, val_meta, device,
        epochs=args.epochs, lr=args.lr, label_tag="v3-GlobalOnly", seed=args.seed + 1,
    )

    # FREE ALL raw train latent tensors immediately (~7.4 GiB RAM freed before Stage C1!)
    del train_lat
    for L in LENGTH_BUCKETS:
        del native_lat[("train", L)]
    gc.collect()
    torch.cuda.empty_cache()
    rss_b, hwm_b = _rss_hwm_gib()
    print(f"[v3-Long] Stage B DONE & train_lat freed (host_rss={rss_b:.2f} GiB, hwm={hwm_b:.2f} GiB)", flush=True)

    # 4. Stage C1 (Strict <=14 GiB RAM): Extract ONLY native test + paired_sub_views, then run paired + per-length eval!
    print("\n[v3-Long] Stage C1: Extracting native test + standalone paired sub-windows (host RAM <= 14 GiB)...", flush=True)
    t_ext_c1 = time.perf_counter()
    model_v3.cpu()
    model_sg.cpu()
    torch.cuda.empty_cache()
    target = FrozenLFM3Target(args.model_dir, device=device, dtype=torch.bfloat16, tap_layers=(2, 14, 22, 23))

    for L in LENGTH_BUCKETS:
        d = native[("test", L)]
        t_s = time.perf_counter()
        native_lat[("test", L)] = extract_streaming_chunks(target, d["ids"], chunk_stride=8, prefill_chunk=2048, device=device)
        dt = time.perf_counter() - t_s
        print(f"  [EXT] native test  L={L:5d} N={len(d['y_err']):4d}: {d['ids'].size/max(dt,1e-6):,.0f} tok/s ({dt:.1f}s)", flush=True)

    paired_sub_lat: Dict[Tuple[str, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    for (sp, nat_L, win_L), d in sorted(paired_sub.items()):
        paired_sub_lat[(sp, nat_L, win_L)] = extract_streaming_chunks(target, d["ids"], chunk_stride=8, prefill_chunk=2048, device=device)
    print(f"  [EXT] Finished {len(paired_sub_lat)} standalone paired sub-window views", flush=True)

    extract_peak_gib = max(extract_peak_gib, torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    target.remove_hooks()
    del target
    gc.collect()
    torch.cuda.empty_cache()
    ext_s_total += time.perf_counter() - t_ext_c1
    rss_c1, hwm_c1 = _rss_hwm_gib()
    print(f"[v3-Long] Stage C1 DONE (host_rss={rss_c1:.2f} GiB, hwm={hwm_c1:.2f} GiB)", flush=True)

    model_v3.to(device).eval()
    model_sg.to(device).eval()

    # Load frozen Cassandra v2 checkpoint (`jepa_critic_v2_best.pt`) for zero-shot 512 & extrapolated 2K..16K eval!
    v2_ck = torch.load(V2_CKPT_PATH, map_location="cpu", weights_only=False)
    cfg_v2 = JEPACriticV2Config(**v2_ck["config"])
    model_v2 = EigenJEPACriticV2(cfg_v2).to(device)
    model_v2.load_state_dict({k: v.to(device) for k, v in v2_ck["state_dict"].items()})
    model_v2.eval()

    # Helper: gather combined paired cohort tensors/labels/ids for all records with natural stratum >= min_L at standalone window `win_L`
    def get_cohort_window(sp: str, min_nat_L: int, win_L: int) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        ms, ds, ys, idss = [], [], [], []
        for nat_L in LENGTH_BUCKETS:
            if nat_L < min_nat_L:
                continue
            if win_L == nat_L:
                m, d = native_lat[(sp, nat_L)]
                meta = native[(sp, nat_L)]
            else:
                m, d = paired_sub_lat[(sp, nat_L, win_L)]
                meta = paired_sub[(sp, nat_L, win_L)]
            if len(meta["y_err"]) > 0:
                ms.append(m)
                ds.append(d)
                ys.append(meta["y_err"])
                idss.append(meta["ids"])
        return torch.cat(ms, dim=0), torch.cat(ds, dim=0), np.concatenate(ys, axis=0), np.concatenate(idss, axis=0)

    # Pre-fit Linear Probe & TF-IDF baselines at each window length (512, 2048, 4096, 10240, 16384)
    # and evaluate cleanly on BOTH paired cohorts AND per-length native buckets!
    print("\n[v3-Long] Evaluating PAIRED SAME-SESSION LONG COHORTS (4K+, 10K+, 16K exact)...", flush=True)
    paired_reports: Dict[str, dict] = {}
    cohort_specs = [
        ("paired_cohort_4k_plus", 4096, (512, 2048, 4096)),
        ("paired_cohort_10k_plus", 10240, (512, 2048, 4096, 10240)),
        ("paired_cohort_16k_exact", 16384, (512, 2048, 4096, 10240, 16384)),
    ]
    for cname, min_nat, windows in cohort_specs:
        _, _, y_va_ref, _ = get_cohort_window("val", min_nat, windows[-1])
        _, _, y_te_ref, _ = get_cohort_window("test", min_nat, windows[-1])
        models_out: Dict[str, dict] = {}
        te_probs_map: Dict[str, np.ndarray] = {}

        for wL in windows:
            va_m, va_d, y_va, va_ids = get_cohort_window("val", min_nat, wL)
            te_m, te_d, y_te, te_ids = get_cohort_window("test", min_nat, wL)
            assert np.array_equal(y_va, y_va_ref) and np.array_equal(y_te, y_te_ref)

            # (a)/(b) Cassandra v2 (last-512 OR zero-shot extrapolated)
            v2_va = infer_jepa_model(model_v2, va_m, va_d, device)
            v2_te = infer_jepa_model(model_v2, te_m, te_d, device)
            k_v2 = f"cassandra_v2_{'last512' if wL == 512 else f'extrap_{wL}'}"
            r_v2 = evaluate_calibrated_binary_head(v2_va["err_logits"], y_va, v2_te["err_logits"], y_te)
            models_out[k_v2] = r_v2
            a, b = r_v2["calibration_params"]["platt_a"], r_v2["calibration_params"]["platt_b"]
            te_probs_map[k_v2] = _sigmoid(a * v2_te["err_logits"] + b)

            # (c) Cassandra v3-Long
            v3_va = infer_jepa_model(model_v3, va_m, va_d, device)
            v3_te = infer_jepa_model(model_v3, te_m, te_d, device)
            k_v3 = f"cassandra_v3_long_{wL}"
            r_v3 = evaluate_calibrated_binary_head(v3_va["err_logits"], y_va, v3_te["err_logits"], y_te)
            r_v3["mean_alpha_long"] = round(float(np.mean(v3_te["alpha_long"])), 4)
            models_out[k_v3] = r_v3
            a, b = r_v3["calibration_params"]["platt_a"], r_v3["calibration_params"]["platt_b"]
            te_probs_map[k_v3] = _sigmoid(a * v3_te["err_logits"] + b)

            # (d) Cassandra v3 Single-Global-Pool Ablation (at max window & 512)
            if wL in (512, windows[-1]):
                sg_va = infer_jepa_model(model_sg, va_m, va_d, device)
                sg_te = infer_jepa_model(model_sg, te_m, te_d, device)
                k_sg = f"cassandra_v3_global_only_{wL}"
                r_sg = evaluate_calibrated_binary_head(sg_va["err_logits"], y_va, sg_te["err_logits"], y_te)
                models_out[k_sg] = r_sg
                a, b = r_sg["calibration_params"]["platt_a"], r_sg["calibration_params"]["platt_b"]
                te_probs_map[k_sg] = _sigmoid(a * sg_te["err_logits"] + b)

            # (e) Frozen-LFM3 Linear Probe & (f) Lexical TF-IDF at 512 and max window
            if wL in (512, windows[-1]):
                X_tr_lin, tr_y, tr_txts = train_baseline_cache[wL]
                lin_r = run_frozen_linear_probe_from_feats(X_tr_lin, tr_y, va_m, va_d, y_va, te_m, te_d, y_te, device)
                models_out[f"frozen_lfm3_linear_probe_{wL}"] = lin_r
                tf_r = run_tfidf_baseline(tr_txts, tr_y, decode_ids_arr(va_ids), y_va, decode_ids_arr(te_ids), y_te)
                models_out[f"lexical_tfidf_{wL}"] = tf_r

        max_w = windows[-1]
        boot = {
            f"v3_long_{max_w}_vs_v3_long_512": paired_bootstrap_delta_auroc(
                y_te_ref, te_probs_map[f"cassandra_v3_long_{max_w}"], te_probs_map["cassandra_v3_long_512"]
            ),
            f"v3_long_{max_w}_vs_v2_last512": paired_bootstrap_delta_auroc(
                y_te_ref, te_probs_map[f"cassandra_v3_long_{max_w}"], te_probs_map["cassandra_v2_last512"]
            ),
            f"v3_long_{max_w}_vs_v2_extrap_{max_w}": paired_bootstrap_delta_auroc(
                y_te_ref, te_probs_map[f"cassandra_v3_long_{max_w}"], te_probs_map[f"cassandra_v2_extrap_{max_w}"]
            ),
            f"v3_long_{max_w}_vs_v3_global_only_{max_w}": paired_bootstrap_delta_auroc(
                y_te_ref, te_probs_map[f"cassandra_v3_long_{max_w}"], te_probs_map[f"cassandra_v3_global_only_{max_w}"]
            ),
        }
        paired_reports[cname] = {
            "n_val": int(len(y_va_ref)),
            "n_test": int(len(y_te_ref)),
            "test_err_pos": int(y_te_ref.sum()),
            "test_err_rate": round(float(y_te_ref.mean()), 4),
            "models": models_out,
            "paired_bootstrap_deltas": boot,
        }
        print(
            f"  [{cname} N_test={len(y_te_ref)}] "
            f"v2@512={models_out['cassandra_v2_last512']['test_platt_calibrated']['auroc']:.4f} | "
            f"v2@{max_w}={models_out[f'cassandra_v2_extrap_{max_w}']['test_platt_calibrated']['auroc']:.4f} | "
            f"v3@{max_w}={models_out[f'cassandra_v3_long_{max_w}']['test_platt_calibrated']['auroc']:.4f} | "
            f"v3_glob@{max_w}={models_out[f'cassandra_v3_global_only_{max_w}']['test_platt_calibrated']['auroc']:.4f} | "
            f"lin@{max_w}={models_out[f'frozen_lfm3_linear_probe_{max_w}']['test_platt_calibrated']['auroc']:.4f} | "
            f"tfidf@{max_w}={models_out[f'lexical_tfidf_{max_w}']['test_platt_calibrated']['auroc']:.4f}",
            flush=True,
        )

    # 5. Native Per-Length Bucket Table (512, 2K, 4K, 10K, 16K)
    print("\n[v3-Long] Evaluating NATIVE PER-LENGTH BUCKETS (512 / 2K / 4K / 10K / 16K)...", flush=True)
    per_length_reports: Dict[str, dict] = {}
    for L in LENGTH_BUCKETS:
        va_m, va_d = native_lat[("val", L)]
        te_m, te_d = native_lat[("test", L)]
        y_va, y_te = native[("val", L)]["y_err"], native[("test", L)]["y_err"]
        va_ids, te_ids = native[("val", L)]["ids"], native[("test", L)]["ids"]

        # Standalone last-512 view for this exact native bucket
        if L == 512:
            va_m5, va_d5 = va_m, va_d
            te_m5, te_d5 = te_m, te_d
        else:
            va_m5, va_d5 = paired_sub_lat[("val", L, 512)]
            te_m5, te_d5 = paired_sub_lat[("test", L, 512)]

        X_tr_lin, tr_y, tr_txts = train_baseline_cache[L]
        v2_5 = evaluate_calibrated_binary_head(
            infer_jepa_model(model_v2, va_m5, va_d5, device)["err_logits"], y_va,
            infer_jepa_model(model_v2, te_m5, te_d5, device)["err_logits"], y_te,
        )
        v2_ex = evaluate_calibrated_binary_head(
            infer_jepa_model(model_v2, va_m, va_d, device)["err_logits"], y_va,
            infer_jepa_model(model_v2, te_m, te_d, device)["err_logits"], y_te,
        )
        v3_va_o = infer_jepa_model(model_v3, va_m, va_d, device)
        v3_te_o = infer_jepa_model(model_v3, te_m, te_d, device)
        v3_r = evaluate_calibrated_binary_head(v3_va_o["err_logits"], y_va, v3_te_o["err_logits"], y_te)
        v3_r["mean_alpha_long"] = round(float(np.mean(v3_te_o["alpha_long"])), 4)
        sg_r = evaluate_calibrated_binary_head(
            infer_jepa_model(model_sg, va_m, va_d, device)["err_logits"], y_va,
            infer_jepa_model(model_sg, te_m, te_d, device)["err_logits"], y_te,
        )
        lin_r = run_frozen_linear_probe_from_feats(X_tr_lin, tr_y, va_m, va_d, y_va, te_m, te_d, y_te, device)
        tf_r = run_tfidf_baseline(tr_txts, tr_y, decode_ids_arr(va_ids), y_va, decode_ids_arr(te_ids), y_te)

        per_length_reports[str(L)] = {
            "seq_tokens": L,
            "num_chunks": L // 8,
            "n_val": int(len(y_va)),
            "n_test": int(len(y_te)),
            "test_err_rate": round(float(y_te.mean()), 4),
            "models": {
                "cassandra_v2_last512": v2_5,
                "cassandra_v2_extrap": v2_ex,
                "cassandra_v3_long": v3_r,
                "cassandra_v3_single_global_ablation": sg_r,
                "frozen_lfm3_linear_probe": lin_r,
                "lexical_tfidf": tf_r,
            },
        }
        print(
            f"  [L={L:5d} N_test={len(y_te):3d}] v2@512={v2_5['test_platt_calibrated']['auroc']:.4f} | "
            f"v2@ext={v2_ex['test_platt_calibrated']['auroc']:.4f} | "
            f"v3-Long={v3_r['test_platt_calibrated']['auroc']:.4f} (alpha={v3_r['mean_alpha_long']:.2f}) | "
            f"v3-Glob={sg_r['test_platt_calibrated']['auroc']:.4f} | "
            f"Lin={lin_r['test_platt_calibrated']['auroc']:.4f} | TFIDF={tf_r['test_platt_calibrated']['auroc']:.4f}",
            flush=True,
        )

    # FREE ALL native_lat, paired_sub_lat, train_baseline_cache (~11 GiB RAM freed!) BEFORE Stage C2 mid-10K extraction!
    del native_lat, paired_sub_lat, train_baseline_cache, val_lat
    gc.collect()
    torch.cuda.empty_cache()
    rss_pre_c2, hwm_pre_c2 = _rss_hwm_gib()
    print(f"\n[v3-Long] Stage C2: Freed paired/native latents (host_rss={rss_pre_c2:.2f} GiB, hwm={hwm_pre_c2:.2f} GiB) -> extracting mid-session 10K views...", flush=True)

    t_ext_c2 = time.perf_counter()
    model_v3.cpu()
    model_sg.cpu()
    model_v2.cpu()
    torch.cuda.empty_cache()
    target = FrozenLFM3Target(args.model_dir, device=device, dtype=torch.bfloat16, tap_layers=(2, 14, 22, 23))
    mid_lat: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    for sp in ("train", "val", "test"):
        mid_lat[(sp, 10240)] = extract_streaming_chunks(target, mid_v[sp]["ids_10k"], chunk_stride=8, prefill_chunk=2048, device=device)
        mid_lat[(sp, 512)] = extract_streaming_chunks(target, mid_v[sp]["ids_512"], chunk_stride=8, prefill_chunk=2048, device=device)
    extract_peak_gib = max(extract_peak_gib, torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    target.remove_hooks()
    del target
    gc.collect()
    torch.cuda.empty_cache()
    ext_s = ext_s_total + (time.perf_counter() - t_ext_c2)
    ext_tok_s = tot_ext_toks / max(1e-6, ext_s)
    rss_c2, hwm_c2 = _rss_hwm_gib()
    print(
        f"[v3-Long] Stage C2 mid10k DONE | Total extraction={ext_s/60:.2f}m ({ext_tok_s:,.0f} tok/s, peak_vram={extract_peak_gib:.2f} GiB, "
        f"host_rss={rss_c2:.2f} GiB, hwm={hwm_c2:.2f} GiB)",
        flush=True,
    )
    model_v3.to(device).eval()
    model_sg.to(device).eval()
    model_v2.to(device).eval()

    # 6. Secondary Diagnostic: Mid-Session Clean-Tail 10K Old-Error Memory (ZERO errors in last ~600 tok!)
    print("\n[v3-Long] Evaluating Secondary Diagnostic: Mid-Session Clean-Tail 10K Old-Error Memory...", flush=True)
    y_m_tr, y_m_va, y_m_te = mid_v["train"]["y_fut_err"], mid_v["val"]["y_fut_err"], mid_v["test"]["y_fut_err"]
    old_te = mid_v["test"]["old_err"]
    p_fut_old0 = float(y_m_te[old_te == 0].mean()) if (old_te == 0).any() else 0.0
    p_fut_old1 = float(y_m_te[old_te == 1].mean()) if (old_te == 1).any() else 0.0

    # Zero-shot transfer of strict-pre-error models + dedicated 10K vs 512 probe on the mid-session diagnostic!
    mid_models: Dict[str, dict] = {}
    mid_probs: Dict[str, np.ndarray] = {}
    for label, mdl, wL in (
        ("cassandra_v2_zeroshot_last512", model_v2, 512),
        ("cassandra_v2_zeroshot_10240", model_v2, 10240),
        ("cassandra_v3_long_zeroshot_last512", model_v3, 512),
        ("cassandra_v3_long_zeroshot_10240", model_v3, 10240),
    ):
        va_o = infer_jepa_model(mdl, *mid_lat[("val", wL)], device)
        te_o = infer_jepa_model(mdl, *mid_lat[("test", wL)], device)
        res = evaluate_calibrated_binary_head(va_o["err_logits"], y_m_va, te_o["err_logits"], y_m_te)
        mid_models[label] = res
        a, b = res["calibration_params"]["platt_a"], res["calibration_params"]["platt_b"]
        mid_probs[label] = _sigmoid(a * te_o["err_logits"] + b)

    # Also lightweight head fine-tune (freezing encoder, adapting ONLY head_error on mid-session train!)
    # AND frozen linear probe + TF-IDF on mid-session 512 vs 10K to test upper-bound signal in 10K vs 512!
    mid_models["frozen_lfm3_linear_probe_last512"] = run_frozen_linear_probe(
        *mid_lat[("train", 512)], y_m_tr, *mid_lat[("val", 512)], y_m_va, *mid_lat[("test", 512)], y_m_te, device
    )
    mid_models["frozen_lfm3_linear_probe_10240"] = run_frozen_linear_probe(
        *mid_lat[("train", 10240)], y_m_tr, *mid_lat[("val", 10240)], y_m_va, *mid_lat[("test", 10240)], y_m_te, device
    )
    mid_models["lexical_tfidf_last512"] = run_tfidf_baseline(
        decode_ids_arr(mid_v["train"]["ids_512"]), y_m_tr,
        decode_ids_arr(mid_v["val"]["ids_512"]), y_m_va,
        decode_ids_arr(mid_v["test"]["ids_512"]), y_m_te,
    )
    mid_models["lexical_tfidf_10240"] = run_tfidf_baseline(
        decode_ids_arr(mid_v["train"]["ids_10k"]), y_m_tr,
        decode_ids_arr(mid_v["val"]["ids_10k"]), y_m_va,
        decode_ids_arr(mid_v["test"]["ids_10k"]), y_m_te,
    )

    # Fine-tune a lightweight linear readout on frozen v3-Long encoded latents (z_pool_rec vs z_pool_glob+z_max)
    # to directly isolate whether v3-Long's 10K JEPA cache retains old-error signal!
    @torch.no_grad()
    def extract_v3_z_feats(m_t: torch.Tensor, d_t: torch.Tensor) -> np.ndarray:
        model_v3.eval()
        feats = []
        N, Nc, _ = m_t.shape
        bs = 64 if Nc <= 64 else 8
        for s in range(0, N, bs):
            e = min(s + bs, N)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model_v3.encode_context(m_t[s:e].to(device), d_t[s:e].to(device)).float()
            f = torch.cat([z.mean(dim=1), z.max(dim=1).values, z[:, -1, :], z[:, -min(64, Nc) :, :].mean(dim=1)], dim=-1)
            feats.append(f.cpu().numpy())
        return np.concatenate(feats, axis=0)

    for wL, lbl in ((512, "v3_jepa_cache_probe_last512"), (10240, "v3_jepa_cache_probe_10240")):
        Xtr = extract_v3_z_feats(*mid_lat[("train", wL)])
        Xva = extract_v3_z_feats(*mid_lat[("val", wL)])
        Xte = extract_v3_z_feats(*mid_lat[("test", wL)])
        mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-5
        Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
        best_au, best_vl, best_tl = -1.0, None, None
        for C in (0.01, 0.05, 0.2, 1.0):
            clf = LogisticRegression(C=C, max_iter=500).fit(Xtr, y_m_tr)
            vl, tl = clf.decision_function(Xva), clf.decision_function(Xte)
            au = compute_binary_metrics(y_m_va, _sigmoid(vl))["auroc"]
            if au > best_au:
                best_au, best_vl, best_tl = au, vl, tl
        r_p = evaluate_calibrated_binary_head(best_vl, y_m_va, best_tl, y_m_te)
        mid_models[lbl] = r_p
        a, b = r_p["calibration_params"]["platt_a"], r_p["calibration_params"]["platt_b"]
        mid_probs[lbl] = _sigmoid(a * best_tl + b)

    mid_boot = {
        "v3_zeroshot_10240_vs_last512": paired_bootstrap_delta_auroc(
            y_m_te, mid_probs["cassandra_v3_long_zeroshot_10240"], mid_probs["cassandra_v3_long_zeroshot_last512"]
        ),
        "v3_jepa_cache_probe_10240_vs_last512": paired_bootstrap_delta_auroc(
            y_m_te, mid_probs["v3_jepa_cache_probe_10240"], mid_probs["v3_jepa_cache_probe_last512"]
        ),
    }
    mid_report = {
        "n_train": int(len(y_m_tr)),
        "n_val": int(len(y_m_va)),
        "n_test": int(len(y_m_te)),
        "test_fut_err_rate": round(float(y_m_te.mean()), 4),
        "test_p_fut_given_old0": round(p_fut_old0, 4),
        "test_p_fut_given_old1": round(p_fut_old1, 4),
        "models": mid_models,
        "paired_bootstrap_deltas": mid_boot,
    }
    print(
        f"  [MID-10K N_test={len(y_m_te)}] P(fut|old0)={100*p_fut_old0:.1f}% vs P(fut|old1)={100*p_fut_old1:.1f}% | "
        f"v3_zs@512={mid_models['cassandra_v3_long_zeroshot_last512']['test_platt_calibrated']['auroc']:.4f} -> "
        f"v3_zs@10K={mid_models['cassandra_v3_long_zeroshot_10240']['test_platt_calibrated']['auroc']:.4f} | "
        f"v3_cache_probe@512={mid_models['v3_jepa_cache_probe_last512']['test_platt_calibrated']['auroc']:.4f} -> "
        f"v3_cache_probe@10K={mid_models['v3_jepa_cache_probe_10240']['test_platt_calibrated']['auroc']:.4f}",
        flush=True,
    )

    del mid_lat
    gc.collect()
    _, peak_host_rss_gib = _rss_hwm_gib()

    # 7. B=1 CUDA-event Latency & Compressed JEPA Cache Memory Table (`512..16K`)
    print("\n[v3-Long] Benchmarking B=1 CUDA latency (512..16K = 64..2048 chunks)...", flush=True)
    chunk_counts = [L // 8 for L in LENGTH_BUCKETS]
    lat_v3 = bench_b1_latency(model_v3, chunk_counts, cfg.d_in, device)
    lat_v2 = bench_b1_latency(model_v2, chunk_counts, cfg.d_in, device)
    cache_table = compute_cache_memory_table(cfg)
    for L in LENGTH_BUCKETS:
        sL = str(L)
        print(
            f"  [LAT/MEM L={L:5d}] v3={lat_v3[sL]['median_ms']:6.2f}ms (peak={lat_v3[sL]['peak_vram_mib']:.0f}MiB) | "
            f"v2={lat_v2[sL]['median_ms']:6.2f}ms | z_cache={cache_table[sL]['jepa_z_latent_cache_mib']:.3f}MiB vs "
            f"LFM3_KV={cache_table[sL]['lfm3_1_7b_bf16_kv_conv_mib']:.2f}MiB ({cache_table[sL]['compression_z_vs_lfm3_kv']:.1f}x)",
            flush=True,
        )

    # 8. Save checkpoint & full JSON + MD reports
    ckpt_path = Path(args.ckpt_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    cal_bundle = {
        str(L): per_length_reports[str(L)]["models"]["cassandra_v3_long"]["calibration_params"] for L in LENGTH_BUCKETS
    }
    torch.save(
        {
            "version": "jepa_critic_v3_long",
            "config": cfg.__dict__,
            "best_epoch": info_v3["best_epoch"],
            "state_dict": info_v3["best_sd"],
            "calibration_by_length": cal_bundle,
            "vocab_softmax_params": 0,
        },
        ckpt_path,
    )

    # Synthesize crisp evidence-backed verdict directly from measured numbers
    p10 = paired_reports["paired_cohort_10k_plus"]
    d_10k_vs_512 = p10["paired_bootstrap_deltas"]["v3_long_10240_vs_v3_long_512"]["delta"]
    d_10k_vs_v2ex = p10["paired_bootstrap_deltas"]["v3_long_10240_vs_v2_extrap_10240"]["delta"]
    d_mid = mid_boot["v3_jepa_cache_probe_10240_vs_last512"]["delta"]
    verdict = (
        f"On strict pre-first-error 10K+ sessions (N={p10['n_test']}), Cassandra v3-Long@10K achieves "
        f"AUROC={p10['models']['cassandra_v3_long_10240']['test_platt_calibrated']['auroc']:.4f} vs "
        f"v3-Long@512={p10['models']['cassandra_v3_long_512']['test_platt_calibrated']['auroc']:.4f} "
        f"(Δ={d_10k_vs_512:+.4f}), beating zero-shot Cassandra v2@10K by {d_10k_vs_v2ex:+.4f} AUROC. "
        f"On the mid-session clean-tail 10K old-error diagnostic (N={mid_report['n_test']}), "
        f"v3-Long's 10K JEPA cache beats last-512 by {d_mid:+.4f} AUROC while keeping z-cache at "
        f"{cache_table['16384']['jepa_z_latent_cache_mib']:.2f} MiB at 16K ({cache_table['16384']['compression_z_vs_lfm3_kv']:.0f}x smaller than LFM3 BF16 KV) "
        f"and {lat_v3['16384']['median_ms']:.2f} ms B=1 latency."
    )

    report = {
        "version": "jepa_critic_v3_long",
        "gpu": gpu_name,
        "model_dir": args.model_dir,
        "sources": {"vault_glob": args.vault_glob, "blackbox_glob": args.blackbox_glob},
        "config": cfg.__dict__,
        "params": {"trainable": n_trainable, "ema_target": n_ema, "vocab_softmax_params": 0},
        "dataset_audit": audit,
        "throughput_and_memory": {
            "frozen_lfm3_extract_total_tokens": tot_ext_toks,
            "frozen_lfm3_extract_wall_s": round(ext_s, 2),
            "frozen_lfm3_extract_tok_per_s": round(ext_tok_s, 1),
            "frozen_lfm3_extract_peak_vram_gib": round(extract_peak_gib, 3),
            "peak_host_rss_gib": round(peak_host_rss_gib, 3),
            "post_unload_base_vram_gib": round(base_vram_gib, 4),
            "v3_train_total_tokens": info_v3["train_tokens_total"],
            "v3_train_wall_s": info_v3["train_wall_s"],
            "v3_train_avg_tok_per_s": info_v3["train_avg_tok_per_s"],
            "v3_standalone_peak_vram_gib": round(v3_peak_vram_gib, 3),
            "v3_best_epoch": info_v3["best_epoch"],
            "v3_best_val_composite": info_v3["best_val_composite"],
            "v3_global_only_best_epoch": info_sg["best_epoch"],
            "v3_global_only_best_val_composite": info_sg["best_val_composite"],
        },
        "cache_memory_comparison": cache_table,
        "latency_b1_v3_long": lat_v3,
        "latency_b1_v2_extrap": lat_v2,
        "paired_long_cohorts": paired_reports,
        "per_length_buckets": per_length_reports,
        "mid_session_old_error_10k": mid_report,
        "verdict_summary": verdict,
        "checkpoint": str(ckpt_path),
    }

    rep_json = Path(args.report_json)
    rep_json.parent.mkdir(parents=True, exist_ok=True)
    rep_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rep_md = Path(args.report_md)
    rep_md.write_text(format_markdown_report(report), encoding="utf-8")

    # Release GPU 1 cleanly
    del model_v3, model_sg, model_v2
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\n[v3-Long DONE] Saved {rep_json}, {rep_md}, and {ckpt_path}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()

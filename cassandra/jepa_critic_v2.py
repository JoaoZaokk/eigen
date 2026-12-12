#!/usr/bin/env python3
"""
eigen JEPA Critic v2 — Multi-Horizon Calibrated Latent World Model (~29M params, ZERO 128k softmax).

Upgrades over v1 (`jepa_critic.py`):
  1. 6-7x Dataset Scale across ALL Cortex projects (strictly read-only):
       - Full `data/trajectories/*.jsonl` (all 66 project buckets,
         4 domains: ia_ml_sistemas, zhao, ios, rea_e_otimizacao, 9 harnesses)
       - Brand-new Dec 2026 live sessions from `~/.local/share/cortex-blackbox/sessions/*/transcript_delta.jsonl`
         (deduplicated against vault session IDs)
       - Deterministic domain-stratified session-disjoint 80/10/10 (`train`/`val`/`test`) splits
         with HARD assertions: 0 session overlap AND 0 exact token-sequence SHA-256 overlap across splits!
       - Strictly equal fixed token lengths across classes (`strict_pre_error_256` and `strict_pre_error_512`)
         truncated STRICTLY BEFORE the first error turn so length is never a confounder.
  2. Multi-Horizon Calibrated JEPA Critic v2 (`vocab_softmax_params = 0`, `~29M` trainable params):
       - R=8 chunked latent compression `[mean_h, delta_h]` over frozen LFM3-1.7B hidden states
       - 4-layer Causal Chunk Encoder (`d=640, d_ff=1792, 10 heads`, RoPE + SwiGLU + QK-norm)
       - 2-layer Multi-Anchor JEPA Latent Predictor (`d=512, d_ff=1280, 8 heads`, H=4 future chunks)
         predicting BOTH mid-trajectory and late-trajectory future chunks against a momentum EMA
         Target Encoder + VICReg variance/covariance anti-collapse regularizer
       - 12-d pure-latent JEPA Dynamics & Predictive Surprise vector (late/mid L2 & cosine surprise,
         surprise escalation drift, chunk-to-chunk latent velocity/repetition)
       - 3 FP32 Multi-Horizon Heads trained on the NATURAL class prior (no 50/50 distortion!):
           (a) `p_error_ahead` (strictly pre-error binary risk)
           (b) `p_loop_or_wait_tax` (impending repeated-error loop or no-action wait-tax stall)
           (c) `remaining_turns_bucket` (3-class remaining future messages: short / med / long)
  3. Post-Hoc Calibration (Temperature Scaling & Platt Scaling fit strictly on natural-prior `val`):
       - Reports raw vs calibrated ECE (15-bin), Brier, NLL, AUROC, AUPRC, Best-F1, P@R50/P@R70
       - Val-selected auto-intervene operating thresholds (`FPR<=5%`, `FPR<=10%`, `Prec>=70%`, `Best-F1`)
         evaluated COLD on held-out `test`!
  4. Direct, Fair Multi-Baseline Ablation on EXACT SAME held-out pre-error test sequences:
       - `JEPA Critic v2 (Full)` (world model + multi-anchor predictive surprise)
       - `JEPA Critic v2 (No-Surprise eval)` (zeroed 12-d surprise/dynamics vector)
       - `Temporal Chunk Encoder Only (lambda_jepa=0)` (same 4-layer encoder without JEPA world model)
       - `JEPA Surprise Alone` (L2 logistic regression on only the 12-d JEPA dynamics/surprise features)
       - `Frozen-LFM3 Linear Probe` (arXiv:2607.06503 faithful baseline on identical pooled frozen LFM3 states)
       - `Frozen-LFM3 MLP Probe` (nonlinear 2-layer MLP on identical pooled frozen LFM3 states)
       - `Lexical TF-IDF` (unigram+bigram TF-IDF + L2 LogisticRegression on exact same pre-error text)

Saves:
  - `./checkpoints/jepa_critic_v2_best.pt`
  - `./results/jepa_critic_v2_report.json`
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
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.common import RMSNorm
from models.lfm3_frozen import FrozenLFM3Target


# Broad error pattern used to ensure STRICT pre-error truncation (zero tool errors leak into prefix!)
ERROR_PAT = re.compile(
    r"(traceback \(most recent call last\)|exit code[:\s]+[1-9]|"
    r"returncode[:=\s]+[1-9]|command failed|syntaxerror|typeerror|valueerror|"
    r"attributeerror|keyerror|importerror|modulenotfounderror|assertionerror|"
    r"runtimeerror|zerodivisionerror|segmentation fault|fatal:|error:|failed\b|"
    r"exception:|permission denied|no such file or directory|cannot find|compilation failed|"
    r"test[s]? failed|\bERR!|\bOOM\b|out of memory)",
    re.IGNORECASE,
)

# Strict tool error pattern for blackbox future outcome labeling (paired with structured is_error flag)
STRICT_TOOL_ERR_PAT = re.compile(
    r"(traceback \(most recent call last\)|exit code[:\s]+[1-9]|"
    r"returncode[:=\s]+[1-9]|command failed|syntaxerror|typeerror|valueerror|"
    r"attributeerror|keyerror|importerror|modulenotfounderror|assertionerror|"
    r"runtimeerror|zerodivisionerror|segmentation fault|permission denied|"
    r"no such file or directory|compilation failed|test[s]? failed|\bERR!|\bOOM\b|out of memory)",
    re.IGNORECASE,
)


def serialize_message(m: dict, max_chars: int = 900) -> str:
    role = str(m.get("role", "unknown"))
    parts = [f"<{role}>"]
    content = m.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip()[:max_chars])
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
            parts.append(joined[:max_chars])
    tcs = m.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        for tc in tcs[:4]:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = fn.get("name", tc.get("name", "tool") if isinstance(tc, dict) else "tool")
            args = fn.get("arguments", "")
            args_s = json.dumps(args, ensure_ascii=False)[:240] if isinstance(args, dict) else str(args)[:240]
            parts.append(f"[call:{name} {args_s}]")
    return "\n".join(parts)


# Synthetic vault continuation headers (present on _c1/_c2/... chunked shards — MUST BE EXCLUDED!)
SYNTH_CONT_PAT = re.compile(
    r"(continuação da mesma tarefa|continuacao da mesma tarefa|saída da última ferramenta|saida da ultima ferramenta)",
    re.IGNORECASE,
)


def _extract_pre_error_and_labels(
    msgs: List[dict],
    source: str,
    outcome_hint: str = "",
    n_tool_errors_hint: int = 0,
) -> Optional[dict]:
    """
    Truncate STRICTLY BEFORE the first tool error or post-turn assistant error mention,
    and compute strictly-future multi-horizon targets (`y_err`, `y_loop`, `y_rem_256`, `y_rem_512`).
    """
    if not isinstance(msgs, list) or len(msgs) < 3:
        return None

    ser = [serialize_message(m) for m in msgs]
    first_err_idx: Optional[int] = None
    for i, (m, txt) in enumerate(zip(msgs, ser)):
        role = str(m.get("role", ""))
        is_err = bool(m.get("is_error", False))
        if role == "tool" and (is_err or ERROR_PAT.search(txt)):
            first_err_idx = i
            break
        if role == "assistant" and i >= 2 and ERROR_PAT.search(txt):
            first_err_idx = i
            break

    if first_err_idx is not None:
        pre_ser = ser[:first_err_idx]
    else:
        pre_ser = ser[:24]

    if len(pre_ser) < 2:
        return None

    pre_txt = "\n".join(pre_ser)
    if len(pre_txt) < 650:
        return None
    if SYNTH_CONT_PAT.search(pre_txt[:400]):
        return None

    # Find approximate message index where 256-tok (~960 chars) and 512-tok (~1920 chars) prefixes end
    # so future targets are measured strictly AFTER the visible prefix!
    def _future_labels_from_char_cutoff(char_cut: int) -> Tuple[int, int, int]:
        cum = 0
        end_idx = 0
        for i, s in enumerate(pre_ser):
            cum += len(s) + 1
            end_idx = i + 1
            if cum >= char_cut:
                break
        fut_msgs = msgs[end_idx:]
        fut_ser = ser[end_idx:]

        fut_strict_errs = 0
        max_no_act_streak = 0
        cur_no_act = 0
        fut_tool_names: List[str] = []
        for m, txt in zip(fut_msgs, fut_ser):
            r = str(m.get("role", ""))
            if r == "tool":
                if m.get("is_error") or STRICT_TOOL_ERR_PAT.search(txt):
                    fut_strict_errs += 1
            elif r == "assistant":
                tcs = m.get("tool_calls") or []
                if not tcs:
                    cur_no_act += 1
                    if cur_no_act > max_no_act_streak:
                        max_no_act_streak = cur_no_act
                else:
                    cur_no_act = 0
                    for tc in tcs:
                        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                        tn = str(fn.get("name", tc.get("name", "") if isinstance(tc, dict) else ""))
                        if tn:
                            fut_tool_names.append(tn)

        max_same_tool = 0
        cur_st = 0
        prev_tn = None
        for tn in fut_tool_names:
            if tn == prev_tn:
                cur_st += 1
            else:
                cur_st = 1
                prev_tn = tn
            if cur_st > max_same_tool:
                max_same_tool = cur_st

        if source == "vault":
            # Vault provides exact structured outcome & n_tool_errors from the original harness
            y_err = 1 if outcome_hint in ("recovered_after_error", "error_trace") else 0
            # Since we truncated BEFORE the first error, all structured tool errors occur in the future!
            eff_errs = max(int(n_tool_errors_hint), fut_strict_errs) if y_err == 1 else 0
            # Genuine repeated-error loop (>=2 tool errors) OR no-action wait-tax stall (>=3 consecutive) OR severe same-tool thrash (>=10)
            y_loop = 1 if (eff_errs >= 2 or max_no_act_streak >= 3 or max_same_tool >= 10) else 0
        else:
            # Blackbox provides exact structured tool_result.is_error + strict tool error patterns
            y_err = 1 if fut_strict_errs >= 1 else 0
            y_loop = 1 if (fut_strict_errs >= 2 or max_no_act_streak >= 3 or max_same_tool >= 10) else 0

        rem = len(fut_msgs)
        # 3-class remaining future messages strictly after prefix: short(<=5), med(6..18), long(>=19)
        y_rem = 0 if rem <= 5 else (1 if rem <= 18 else 2)
        return y_err, y_loop, y_rem

    y_err_256, y_loop_256, y_rem_256 = _future_labels_from_char_cutoff(960)
    y_err_512, y_loop_512, y_rem_512 = _future_labels_from_char_cutoff(1920)
    return {
        "pre_txt": pre_txt,
        "y_err_256": y_err_256,
        "y_loop_256": y_loop_256,
        "y_rem_256": y_rem_256,
        "y_err_512": y_err_512,
        "y_loop_512": y_loop_512,
        "y_rem_512": y_rem_512,
    }


def _parse_blackbox_session(fp: str) -> Tuple[str, str, List[List[dict]]]:
    """Read-only parser for Dec 2026 cortex-blackbox Claude Code transcript_delta.jsonl."""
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

    tasks: List[List[dict]] = []
    cur: List[dict] = []
    with open(fp, "r", errors="replace") as f:
        for line in f:
            try:
                d = json.loads(line, strict=False)
            except Exception:
                continue
            t = d.get("type")
            msg = d.get("message")
            if t not in ("user", "assistant") or not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if t == "user":
                is_tool_res = isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in content
                )
                if not is_tool_res:
                    if len(cur) >= 3:
                        tasks.append(cur)
                    cur = [{"role": "user", "content": content}]
                else:
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            cur.append(
                                {
                                    "role": "tool",
                                    "content": b.get("content", ""),
                                    "is_error": bool(b.get("is_error", False)),
                                }
                            )
            elif t == "assistant":
                tcs = []
                txts = []
                if isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict):
                            if b.get("type") == "text":
                                txts.append(b.get("text", ""))
                            elif b.get("type") == "tool_use":
                                tcs.append({"name": b.get("name", "tool"), "arguments": b.get("input", {})})
                elif isinstance(content, str):
                    txts.append(content)
                cur.append({"role": "assistant", "content": "\n".join(txts), "tool_calls": tcs})
    if len(cur) >= 3:
        tasks.append(cur)
    return sid, project, tasks


def mine_all_cortex_projects(
    vault_glob: str,
    blackbox_glob: str,
    tokenizer,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Mine ALL Cortex projects strictly read-only (`vault sem_thinking` + Dec 2026 `cortex-blackbox`),
    create a deterministic domain-stratified session-disjoint 80/10/10 split (`train`/`val`/`test`),
    and enforce HARD zero-leakage assertions:
      1. 0 session_id overlap across train/val/test
      2. 0 exact fixed-length token-sequence SHA-256 overlap across train/val/test
      3. Fixed equal token lengths across classes (256 and 512)
    """
    records: List[dict] = []
    vault_sids: set = set()
    distinct_buckets: set = set()
    distinct_harnesses: Counter = Counter()

    # 1. Vault sem_thinking (ALL 25 shards, ALL 66 buckets, ALL 4 domains, ALL 9 harnesses)
    # STRICT DECONTAMINATION: keep ONLY true task starts (`_c0`), rejecting `_c1/_c2/...` synthetic
    # continuation shards that carry `(continuação da mesma tarefa)` headers and inherit post-error outcomes!
    vault_files = sorted(glob.glob(vault_glob))
    if not vault_files:
        raise FileNotFoundError(f"No vault shards found at {vault_glob}")

    dropped_continuation_shards = 0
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
                is_c0 = rid.endswith("_c0") or ("_c" not in rid)
                if not is_c0:
                    dropped_continuation_shards += 1
                    continue
                sid = str(d.get("session_id", "")).strip()
                if not sid:
                    continue
                ext = _extract_pre_error_and_labels(
                    d.get("messages") or [],
                    source="vault",
                    outcome_hint=outcome,
                    n_tool_errors_hint=int(d.get("n_tool_errors", 0) or 0),
                )
                if ext is None:
                    continue
                vault_sids.add(sid)
                bkt = str(d.get("bucket", "") or "unknown")
                distinct_buckets.add(bkt)
                distinct_harnesses[str(d.get("harness", "") or "unknown")] += 1
                records.append(
                    {
                        "session_id": sid,
                        "source": "vault",
                        "domain": str(d.get("domain", "") or "unknown"),
                        "bucket": bkt,
                        **ext,
                    }
                )

    # 2. Dec 2026 cortex-blackbox live sessions (excluding any sid already present in vault!)
    bb_files = sorted(glob.glob(blackbox_glob)) if blackbox_glob else []
    bb_added = 0
    for fp in bb_files:
        sid, project, tasks = _parse_blackbox_session(fp)
        if not sid or sid in vault_sids:
            continue
        for task in tasks:
            if sum(1 for m in task if m.get("role") == "tool") < 1:
                continue
            ext = _extract_pre_error_and_labels(task, source="blackbox")
            if ext is None:
                continue
            distinct_buckets.add(f"blackbox/{project}")
            distinct_harnesses["blackbox-dec2026"] += 1
            records.append(
                {
                    "session_id": sid,
                    "source": "blackbox",
                    "domain": "blackbox_dec2026",
                    "bucket": f"blackbox/{project}",
                    **ext,
                }
            )
            bb_added += 1

    # 3. Deterministic size-balanced, domain-stratified SESSION-DISJOINT 80/10/10 split
    # Group unique session_ids by their dominant (source, domain) stratum and task count
    sid_dom_counts: Dict[str, Counter] = defaultdict(Counter)
    sid_n_rows: Counter = Counter()
    for r in records:
        sid_dom_counts[r["session_id"]][(r["source"], r["domain"])] += 1
        sid_n_rows[r["session_id"]] += 1

    stratum_to_sids: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for sid, cnt in sid_dom_counts.items():
        dom_stratum = cnt.most_common(1)[0][0]
        stratum_to_sids[dom_stratum].append(sid)

    rng = np.random.default_rng(seed)
    sid_to_split: Dict[str, str] = {}
    targets = {"train": 0.80, "val": 0.10, "test": 0.10}
    for stratum in sorted(stratum_to_sids.keys()):
        # Greedy largest-first deficit assignment per (source, domain) stratum:
        # 100% strictly session-disjoint (0 overlap) AND guarantees ~80/10/10 ROW balance in every domain!
        tie = {s: float(rng.random()) for s in stratum_to_sids[stratum]}
        sids_ordered = sorted(stratum_to_sids[stratum], key=lambda s: (-sid_n_rows[s], tie[s]))
        tot_rows = max(1, sum(sid_n_rows[s] for s in sids_ordered))
        sp_rows = {"train": 0, "val": 0, "test": 0}
        for s in sids_ordered:
            w = sid_n_rows[s]
            best_sp = max(
                ("train", "val", "test"),
                key=lambda sp: (targets[sp] - sp_rows[sp] / float(tot_rows), float(rng.random()) * 1e-6),
            )
            sid_to_split[s] = best_sp
            sp_rows[best_sp] += w

    by_split: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    sids_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for r in records:
        sp = sid_to_split[r["session_id"]]
        by_split[sp].append(r)
        sids_by_split[sp].add(r["session_id"])

    ov_tv = len(sids_by_split["train"] & sids_by_split["val"])
    ov_tt = len(sids_by_split["train"] & sids_by_split["test"])
    ov_vt = len(sids_by_split["val"] & sids_by_split["test"])
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0, f"Session overlap detected: {ov_tv}/{ov_tt}/{ov_vt}"

    # 4. Tokenize into fixed-length strict_pre_error_256 and strict_pre_error_512 + dedup exact token hashes!
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 124894

    def _build_view(target_len: int, suffix: str) -> Tuple[Dict[str, dict], Dict[str, int]]:
        seen_train_hashes: set = set()
        seen_val_hashes: set = set()
        view_splits: Dict[str, dict] = {}
        dedup_dropped = {"train": 0, "val": 0, "test": 0}

        for sp in ("train", "val", "test"):
            items = by_split[sp]
            ids_list = []
            y_err_list = []
            y_loop_list = []
            y_rem_list = []
            dom_list = []
            src_list = []
            txt_list = []
            hash_set_local: set = set()

            texts = [it["pre_txt"] for it in items]
            for s in range(0, len(texts), 512):
                batch_t = texts[s : s + 512]
                batch_m = items[s : s + 512]
                enc = tokenizer(
                    batch_t,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=target_len + 8,
                )["input_ids"]
                for ids, m, txt in zip(enc, batch_m, batch_t):
                    if len(ids) < target_len - 1:
                        continue
                    seq = [bos] + ids[: target_len - 1]
                    h = hashlib.sha256(np.asarray(seq, dtype=np.int32).tobytes()).hexdigest()
                    # Prevent ANY exact token-prefix leakage across splits or duplicate prefixes inside split
                    if h in hash_set_local:
                        dedup_dropped[sp] += 1
                        continue
                    if sp == "val" and h in seen_train_hashes:
                        dedup_dropped[sp] += 1
                        continue
                    if sp == "test" and (h in seen_train_hashes or h in seen_val_hashes):
                        dedup_dropped[sp] += 1
                        continue
                    hash_set_local.add(h)
                    if sp == "train":
                        seen_train_hashes.add(h)
                    elif sp == "val":
                        seen_val_hashes.add(h)
                    ids_list.append(seq)
                    y_err_list.append(m[f"y_err_{suffix}"])
                    y_loop_list.append(m[f"y_loop_{suffix}"])
                    y_rem_list.append(m[f"y_rem_{suffix}"])
                    dom_list.append(m["domain"])
                    src_list.append(m["source"])
                    # Exact decoded text of the fixed-length tokens for 100% fair lexical baseline!
                    txt_list.append(tokenizer.decode(seq[1:], skip_special_tokens=True))

            view_splits[sp] = {
                "ids": np.asarray(ids_list, dtype=np.int64),
                "y_err": np.asarray(y_err_list, dtype=np.int64),
                "y_loop": np.asarray(y_loop_list, dtype=np.int64),
                "y_rem": np.asarray(y_rem_list, dtype=np.int64),
                "domain": dom_list,
                "source": src_list,
                "text": txt_list,
                "hashes": hash_set_local,
            }

        # Hard cross-split exact token hash zero-overlap assertion
        hov_tv = len(view_splits["train"]["hashes"] & view_splits["val"]["hashes"])
        hov_tt = len(view_splits["train"]["hashes"] & view_splits["test"]["hashes"])
        hov_vt = len(view_splits["val"]["hashes"] & view_splits["test"]["hashes"])
        assert hov_tv == 0 and hov_tt == 0 and hov_vt == 0, f"Token-hash overlap: {hov_tv}/{hov_tt}/{hov_vt}"
        for sp in ("train", "val", "test"):
            del view_splits[sp]["hashes"]
        return view_splits, {
            "train_val": hov_tv,
            "train_test": hov_tt,
            "val_test": hov_vt,
            "dedup_dropped_train": dedup_dropped["train"],
            "dedup_dropped_val": dedup_dropped["val"],
            "dedup_dropped_test": dedup_dropped["test"],
        }

    view_256, hash_audit_256 = _build_view(256, "256")
    view_512, hash_audit_512 = _build_view(512, "512")

    # Confounder audit: verify exact ERROR_PAT rate & ZERO synthetic continuation headers across all splits
    pat_audit = {}
    synth_hdr_hits = 0
    for sp in ("train", "val", "test"):
        y = view_256[sp]["y_err"]
        txts = view_256[sp]["text"]
        synth_hdr_hits += sum(1 for t in txts if SYNTH_CONT_PAT.search(t))
        hits0 = sum(1 for yi, t in zip(y, txts) if yi == 0 and ERROR_PAT.search(t))
        hits1 = sum(1 for yi, t in zip(y, txts) if yi == 1 and ERROR_PAT.search(t))
        n0 = int((y == 0).sum())
        n1 = int((y == 1).sum())
        pat_audit[sp] = {
            "clean_pat_rate": round(hits0 / max(1, n0), 4),
            "err_pat_rate": round(hits1 / max(1, n1), 4),
        }
    assert synth_hdr_hits == 0, f"Synthetic continuation header leak detected: {synth_hdr_hits}"

    domain_audit = {
        sp: dict(sorted(Counter(view_256[sp]["domain"]).items())) for sp in ("train", "val", "test")
    }

    return {
        "view_256": view_256,
        "view_512": view_512,
        "audit": {
            "total_unique_sessions": sum(len(v) for v in sids_by_split.values()),
            "sessions_per_split": {sp: len(v) for sp, v in sids_by_split.items()},
            "session_overlaps": {"train_val": ov_tv, "train_test": ov_tt, "val_test": ov_vt},
            "token_hash_audit_256": hash_audit_256,
            "token_hash_audit_512": hash_audit_512,
            "dropped_continuation_shards": dropped_continuation_shards,
            "synthetic_continuation_header_hits": synth_hdr_hits,
            "distinct_project_buckets": len(distinct_buckets),
            "harnesses": dict(distinct_harnesses.most_common()),
            "blackbox_dec2026_rows_mined": bb_added,
            "domain_audit_256": domain_audit,
            "pre_error_text_error_pat_audit": pat_audit,
        },
    }


# ---------------- Parallel 2x RTX 3090 Frozen LFM3-1.7B Latent Extraction ----------------

def _extract_worker_multi(
    gpu_idx: int,
    model_dir: str,
    jobs: List[Tuple[str, str, int, int, int, str, str]],
    chunk_stride: int,
) -> None:
    """Load FrozenLFM3Target ONCE on `cuda:{gpu_idx}` and extract all assigned (view, split) shards."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device(f"cuda:{gpu_idx}")
    target = FrozenLFM3Target(model_dir, device=device, dtype=torch.bfloat16, tap_layers=(2, 14, 22, 23))
    D = target.hidden_size

    with torch.no_grad():
        for tag, ids_path, start_idx, end_idx, bs, out_mean_path, out_delta_path in jobs:
            ids_np = np.load(ids_path, mmap_mode="r")[start_idx:end_idx]
            N, L = ids_np.shape
            N_c = L // chunk_stride
            mean_out = np.empty((N, N_c, D), dtype=np.uint16)
            delta_out = np.empty((N, N_c, D), dtype=np.uint16)
            for s in range(0, N, bs):
                e = min(s + bs, N)
                batch_ids = torch.from_numpy(np.array(ids_np[s:e], copy=True)).to(device=device, dtype=torch.long)
                out = target.forward_taps(batch_ids)
                h = out.h_final_normed.view(e - s, N_c, chunk_stride, D)
                m_bf16 = h.mean(dim=2).contiguous().cpu()
                d_bf16 = (h[:, :, -1, :] - h[:, :, 0, :]).contiguous().cpu()
                mean_out[s:e] = m_bf16.view(torch.uint16).numpy()
                delta_out[s:e] = d_bf16.view(torch.uint16).numpy()
            np.save(out_mean_path, mean_out)
            np.save(out_delta_path, delta_out)
            del mean_out, delta_out

    target.remove_hooks()
    del target
    gc.collect()
    torch.cuda.empty_cache()


def extract_all_views_multi_gpu(
    model_dir: str,
    named_arrays: List[Tuple[str, np.ndarray, int]],
    cache_dir: Path,
    chunk_stride: int = 8,
    num_gpus: int = 2,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Extract frozen LFM3-1.7B R=8 chunked (mean_h, delta_h) in BF16 for ALL views/splits
    loading LFM3 ONCE per GPU across `num_gpus` spawn subprocesses -> ZERO leftover VRAM in parent!
    """
    n_workers = max(1, min(num_gpus, torch.cuda.device_count()))
    worker_jobs: List[List[Tuple[str, str, int, int, int, str, str]]] = [[] for _ in range(n_workers)]
    shard_map: Dict[str, List[Tuple[str, str]]] = {}
    ids_paths: List[str] = []

    for tag, ids_np, bs in named_arrays:
        ids_path = str(cache_dir / f"{tag}_ids.npy")
        np.save(ids_path, ids_np)
        ids_paths.append(ids_path)
        N = len(ids_np)
        shard_map[tag] = []
        if n_workers == 1 or N < 256:
            m_p = str(cache_dir / f"{tag}_m_0.npy")
            d_p = str(cache_dir / f"{tag}_d_0.npy")
            worker_jobs[0].append((tag, ids_path, 0, N, bs, m_p, d_p))
            shard_map[tag].append((m_p, d_p))
        else:
            edges = np.linspace(0, N, n_workers + 1, dtype=int).tolist()
            for g in range(n_workers):
                s, e = edges[g], edges[g + 1]
                m_p = str(cache_dir / f"{tag}_m_{g}.npy")
                d_p = str(cache_dir / f"{tag}_d_{g}.npy")
                worker_jobs[g].append((tag, ids_path, s, e, bs, m_p, d_p))
                shard_map[tag].append((m_p, d_p))

    ctx = mp.get_context("spawn")
    procs = []
    for g in range(n_workers):
        if not worker_jobs[g]:
            continue
        p = ctx.Process(
            target=_extract_worker_multi,
            args=(g, model_dir, worker_jobs[g], chunk_stride),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Extract worker failed with exitcode={p.exitcode}"

    results: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for tag, _, _ in named_arrays:
        m_parts = [np.load(mp_) for mp_, _ in shard_map[tag]]
        d_parts = [np.load(dp_) for _, dp_ in shard_map[tag]]
        m_u16 = m_parts[0] if len(m_parts) == 1 else np.concatenate(m_parts, axis=0)
        d_u16 = d_parts[0] if len(d_parts) == 1 else np.concatenate(d_parts, axis=0)
        results[tag] = (torch.from_numpy(m_u16).view(torch.bfloat16), torch.from_numpy(d_u16).view(torch.bfloat16))
        for mp_, dp_ in shard_map[tag]:
            if os.path.exists(mp_):
                os.remove(mp_)
            if os.path.exists(dp_):
                os.remove(dp_)
    for ip in ids_paths:
        if os.path.exists(ip):
            os.remove(ip)
    return results


# ---------------- JEPA Critic v2 Architecture (~29M trainable params, ZERO 128k softmax) ----------------

def _rope_1d(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    B, H, N, D = x.shape
    half = D // 2
    inv = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / float(D)))
    pos = torch.arange(N, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    c = torch.cos(freqs)[None, None, :, :]
    s = torch.sin(freqs)[None, None, :, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return out.to(x.dtype)


class JEPABlockV2(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_heads: int, dropout: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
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

    def forward(self, x: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        B, N, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _rope_1d(self.q_norm(q).transpose(1, 2))
        k = _rope_1d(self.k_norm(k).transpose(1, 2))
        v = v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        a = a.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.proj(a))
        h2 = self.n2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h2)) * self.w3(h2)))
        return x


class ChunkPatchEncoderV2(nn.Module):
    def __init__(self, d_in: int = 2048, d_jepa: int = 640, dropout: float = 0.10):
        super().__init__()
        self.mean_norm = RMSNorm(d_in)
        self.delta_norm = RMSNorm(d_in)
        self.proj = nn.Linear(2 * d_in, d_jepa, bias=False)
        self.out_norm = RMSNorm(d_jepa)
        self.drop = nn.Dropout(dropout)

    def forward(self, mean_h: torch.Tensor, delta_h: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.mean_norm(mean_h), self.delta_norm(delta_h)], dim=-1)
        return self.drop(self.out_norm(self.proj(x)))


class TaskHeadV2(nn.Module):
    """Dedicated FP32 attention-pooled head combining temporal summary + 12-d JEPA dynamics/surprise."""

    def __init__(self, d_jepa: int, n_dyn: int, out_dim: int, hidden: int = 256, dropout: float = 0.15):
        super().__init__()
        self.pool_attn = nn.Linear(d_jepa, 1, bias=True)
        # Features: [z_pool, z_last, z_mid, z_last - z_first, dyn_12d]
        in_dim = 4 * d_jepa + n_dyn
        self.ln = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, zf_all: torch.Tensor, dyn_feat: torch.Tensor) -> torch.Tensor:
        # All FP32 for crisp probability calibration
        w = F.softmax(self.pool_attn(zf_all), dim=1)
        z_pool = (w * zf_all).sum(dim=1)
        z_last = zf_all[:, -1, :]
        z_mid = zf_all[:, zf_all.shape[1] // 2, :]
        z_drift = z_last - zf_all[:, 0, :]
        feat = torch.cat([z_pool, z_last, z_mid, z_drift, dyn_feat], dim=-1)
        h = self.drop(F.silu(self.fc1(self.ln(feat))))
        return self.fc2(h)


@dataclass
class JEPACriticV2Config:
    d_in: int = 2048
    chunk_stride: int = 8
    d_jepa: int = 640
    d_ff: int = 1792
    n_heads: int = 10
    n_enc_layers: int = 4          # Upgraded 4-layer causal chunk encoder (~29.6M total trainable!)
    d_pred: int = 512
    d_pred_ff: int = 1280
    n_pred_heads: int = 8
    n_pred_layers: int = 2
    pred_horizon: int = 4          # H=4 future chunks = 32 future tokens
    ema_momentum_start: float = 0.992
    ema_momentum_end: float = 0.998
    dropout: float = 0.20
    n_dyn_features: int = 12


class EigenJEPACriticV2(nn.Module):
    """
    ~29.6M-parameter Multi-Horizon Calibrated JEPA World Model + Agent Critic.
    Strictly ZERO 128k softmax / vocab logits (`vocab_softmax_params = 0`).
    """

    def __init__(self, cfg: JEPACriticV2Config):
        super().__init__()
        self.cfg = cfg
        self.patch_enc = ChunkPatchEncoderV2(cfg.d_in, cfg.d_jepa, cfg.dropout)
        self.encoder = nn.ModuleList(
            [JEPABlockV2(cfg.d_jepa, cfg.d_ff, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_enc_layers)]
        )
        self.enc_norm = RMSNorm(cfg.d_jepa)

        # Multi-anchor JEPA latent predictor
        self.pred_in = nn.Linear(cfg.d_jepa, cfg.d_pred, bias=False)
        self.mask_queries = nn.Parameter(torch.randn(1, cfg.pred_horizon, cfg.d_pred) * 0.02)
        self.predictor = nn.ModuleList(
            [JEPABlockV2(cfg.d_pred, cfg.d_pred_ff, cfg.n_pred_heads, cfg.dropout) for _ in range(cfg.n_pred_layers)]
        )
        self.pred_out = nn.Linear(cfg.d_pred, cfg.d_jepa, bias=False)
        self.pred_norm = RMSNorm(cfg.d_jepa)

        # 3 dedicated FP32 multi-horizon heads
        self.head_error = TaskHeadV2(cfg.d_jepa, cfg.n_dyn_features, out_dim=1, hidden=256, dropout=0.18)
        self.head_loop = TaskHeadV2(cfg.d_jepa, cfg.n_dyn_features, out_dim=1, hidden=256, dropout=0.18)
        self.head_rem = TaskHeadV2(cfg.d_jepa, cfg.n_dyn_features, out_dim=3, hidden=256, dropout=0.18)

        # Momentum EMA Target Encoder (no gradients)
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
        B = z_prefix.shape[0]
        H = self.cfg.pred_horizon
        xp = self.pred_in(z_prefix)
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
        lambda_jepa: float = 0.5,
        lambda_reg: float = 0.1,
        zero_surprise: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, N_c, _ = mean_h.shape
        H = self.cfg.pred_horizon
        assert N_c >= 2 * H + 4, f"Need >= {2*H+4} chunks, got {N_c}"
        mid = N_c // 2

        z_all = self.encode_context(mean_h, delta_h)

        with torch.no_grad():
            z_ema = self.encode_target_ema(mean_h, delta_h)

        # Two-anchor JEPA latent predictions: mid-trajectory AND late-trajectory!
        z_pred_late = self.predict_future_latents(z_all[:, :-H, :])
        z_tgt_late = z_ema[:, -H:, :].detach()

        z_pred_mid = self.predict_future_latents(z_all[:, :mid, :])
        z_tgt_mid = z_ema[:, mid : mid + H, :].detach()

        zp_l = F.normalize(z_pred_late.float(), dim=-1)
        zt_l = F.normalize(z_tgt_late.float(), dim=-1)
        l2_late = (zp_l - zt_l).pow(2).sum(dim=-1).sqrt()         # [B, H]
        cos_late = 1.0 - (zp_l * zt_l).sum(dim=-1)                # [B, H]

        zp_m = F.normalize(z_pred_mid.float(), dim=-1)
        zt_m = F.normalize(z_tgt_mid.float(), dim=-1)
        l2_mid = (zp_m - zt_m).pow(2).sum(dim=-1).sqrt()          # [B, H]
        cos_mid = 1.0 - (zp_m * zt_m).sum(dim=-1)                 # [B, H]

        jepa_loss = 0.5 * (
            F.smooth_l1_loss(zp_l, zt_l) + cos_late.mean() + F.smooth_l1_loss(zp_m, zt_m) + cos_mid.mean()
        )

        # VICReg anti-collapse regularizer
        zf_flat = z_all.float().reshape(-1, self.cfg.d_jepa)
        std = torch.sqrt(zf_flat.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        zf_c = zf_flat - zf_flat.mean(dim=0, keepdim=True)
        cov = (zf_c.T @ zf_c) / max(1, zf_c.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).mean()
        reg_loss = var_loss + 0.05 * cov_loss

        # 12-d pure-latent dynamics & surprise vector (FP32)
        zf_all = z_all.float()
        zn = F.normalize(zf_all, dim=-1)
        step_cos = (zn[:, 1:, :] * zn[:, :-1, :]).sum(dim=-1)                        # [B, N_c-1]
        step_norm = (zf_all[:, 1:, :] - zf_all[:, :-1, :]).pow(2).sum(dim=-1).sqrt() # [B, N_c-1]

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
            ],
            dim=-1,
        )  # [B, 12] FP32

        if zero_surprise:
            dyn_in = torch.zeros_like(dyn_feat)
        else:
            dyn_in = dyn_feat

        with torch.amp.autocast("cuda", enabled=False):
            err_logits = self.head_error(zf_all, dyn_in).squeeze(-1)
            loop_logits = self.head_loop(zf_all, dyn_in).squeeze(-1)
            rem_logits = self.head_rem(zf_all, dyn_in)

        out = {
            "err_logits": err_logits,
            "loop_logits": loop_logits,
            "rem_logits": rem_logits,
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
            total = l_err + 0.8 * l_loop + 0.5 * l_rem + lambda_jepa * jepa_loss + lambda_reg * reg_loss
            out["loss_err"] = l_err
            out["loss_loop"] = l_loop
            out["loss_rem"] = l_rem
            out["total_loss"] = total
        return out


# ---------------- Calibration, Operating Points & Exact Metrics ----------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x.astype(np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def binary_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    y = y_true.astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def binary_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs.astype(np.float64) - y_true.astype(np.float64)) ** 2))


def binary_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    y = y_true.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def fit_temperature_binary(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    z = val_logits.astype(np.float64)
    y = val_y.astype(np.float64)

    def obj(params):
        T = math.exp(float(params[0]))
        return binary_nll(y, _sigmoid(z / T))

    res = minimize(obj, x0=np.array([0.0]), method="BFGS")
    return float(math.exp(float(res.x[0])))


def fit_platt_binary(val_logits: np.ndarray, val_y: np.ndarray) -> Tuple[float, float]:
    z = val_logits.astype(np.float64)
    y = val_y.astype(np.float64)

    def obj(params):
        a, b = float(params[0]), float(params[1])
        return binary_nll(y, _sigmoid(a * z + b)) + 1e-4 * ((a - 1.0) ** 2 + b ** 2)

    res = minimize(obj, x0=np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def fit_temperature_multiclass(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    z = val_logits.astype(np.float64)
    y = val_y.astype(np.int64)

    def obj(params):
        T = math.exp(float(params[0]))
        s = z / T
        s = s - s.max(axis=1, keepdims=True)
        logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        return float(-logp[np.arange(len(y)), y].mean())

    res = minimize(obj, x0=np.array([0.0]), method="BFGS")
    return float(math.exp(float(res.x[0])))


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    y = y_true.astype(np.int64)
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {"auroc": 0.5, "auprc": 0.0, "best_f1": 0.0, "n_pos": n_pos, "n_neg": n_neg}

    # Exact rank-based AUROC (Mann-Whitney U with exact tie averaging)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    ranks = np.arange(1, len(p) + 1, dtype=np.float64)
    i = 0
    while i < len(p_sorted):
        j = i + 1
        while j < len(p_sorted) and p_sorted[j] == p_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    auroc = (ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    desc = np.argsort(-p, kind="mergesort")
    y_desc = y[desc]
    tp = np.cumsum(y_desc == 1)
    fp = np.cumsum(y_desc == 0)
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / float(n_pos)
    f1 = 2.0 * prec * rec / np.maximum(1e-12, prec + rec)
    best_idx = int(np.argmax(f1))

    rec_prev = np.concatenate([[0.0], rec[:-1]])
    auprc = float(np.sum((rec - rec_prev) * prec))

    def prec_at_rec(target_r: float) -> float:
        idx = np.where(rec >= target_r)[0]
        return float(prec[idx[0]]) if len(idx) > 0 else 0.0

    def rec_at_prec(target_p: float) -> float:
        idx = np.where(prec >= target_p)[0]
        return float(rec[idx[-1]]) if len(idx) > 0 else 0.0

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_rate": round(n_pos / float(n_pos + n_neg), 4),
        "auroc": round(float(auroc), 4),
        "auprc": round(auprc, 4),
        "best_f1": round(float(f1[best_idx]), 4),
        "best_thr": round(float(p[desc[best_idx]]), 4),
        "prec_at_rec50": round(prec_at_rec(0.50), 4),
        "prec_at_rec70": round(prec_at_rec(0.70), 4),
        "rec_at_prec70": round(rec_at_prec(0.70), 4),
        "ece_15": round(binary_ece(y, p, 15), 4),
        "brier": round(binary_brier(y, p), 4),
        "nll": round(binary_nll(y, p), 4),
    }


def eval_operating_point(y_true: np.ndarray, probs: np.ndarray, thr: float) -> Dict[str, float]:
    y = y_true.astype(np.int64)
    pred = (probs >= thr).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    alert_rate = (tp + fp) / max(1, len(y))
    return {
        "threshold": round(float(thr), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "fpr": round(float(fpr), 4),
        "f1": round(float(f1), 4),
        "alert_rate": round(float(alert_rate), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def select_val_operating_points(val_y: np.ndarray, val_p: np.ndarray, test_y: np.ndarray, test_p: np.ndarray) -> Dict[str, dict]:
    """Select realistic auto-intervene thresholds STRICTLY on `val`, then evaluate COLD on `test`."""
    grid = np.unique(np.concatenate([np.linspace(0.05, 0.98, 373), np.quantile(val_p, np.linspace(0.05, 0.99, 100))]))
    y = val_y.astype(np.int64)
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))

    best_fpr5_thr, best_fpr5_rec = 0.99, -1.0
    best_fpr10_thr, best_fpr10_rec = 0.99, -1.0
    best_p70_thr, best_p70_rec = 0.99, -1.0
    best_f1_thr, best_f1_val = 0.50, -1.0

    for thr in grid:
        pred = val_p >= thr
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        rec = tp / float(n_pos)
        fpr = fp / float(n_neg)
        prec = tp / max(1, tp + fp)
        f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
        if fpr <= 0.05 and rec > best_fpr5_rec:
            best_fpr5_rec, best_fpr5_thr = rec, float(thr)
        if fpr <= 0.10 and rec > best_fpr10_rec:
            best_fpr10_rec, best_fpr10_thr = rec, float(thr)
        if (tp + fp) >= 20 and prec >= 0.70 and rec > best_p70_rec:
            best_p70_rec, best_p70_thr = rec, float(thr)
        if f1 > best_f1_val:
            best_f1_val, best_f1_thr = f1, float(thr)

    return {
        "auto_intervene_fpr_le_5pct": {
            "val": eval_operating_point(val_y, val_p, best_fpr5_thr),
            "test_cold": eval_operating_point(test_y, test_p, best_fpr5_thr),
        },
        "auto_intervene_fpr_le_10pct": {
            "val": eval_operating_point(val_y, val_p, best_fpr10_thr),
            "test_cold": eval_operating_point(test_y, test_p, best_fpr10_thr),
        },
        "auto_intervene_prec_ge_70pct": {
            "val": eval_operating_point(val_y, val_p, best_p70_thr),
            "test_cold": eval_operating_point(test_y, test_p, best_p70_thr),
        },
        "val_best_f1": {
            "val": eval_operating_point(val_y, val_p, best_f1_thr),
            "test_cold": eval_operating_point(test_y, test_p, best_f1_thr),
        },
    }


def compute_multiclass_metrics(y_true: np.ndarray, logits: np.ndarray, temp: float = 1.0) -> Dict[str, float]:
    y = y_true.astype(np.int64)
    s = logits.astype(np.float64) / float(temp)
    s = s - s.max(axis=1, keepdims=True)
    probs = np.exp(s)
    probs = probs / probs.sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    acc = float((pred == y).mean())
    nll = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)).mean())
    # Macro-F1
    f1s = []
    for c in range(probs.shape[1]):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        f1s.append(2.0 * tp / max(1, 2 * tp + fp + fn))
    # Top-class ECE (15 bins)
    conf = probs.max(axis=1)
    corr = (pred == y).astype(np.float64)
    ece = binary_ece(corr, conf, 15)
    # Multiclass Brier
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    return {
        "n": int(len(y)),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "nll": round(nll, 4),
        "ece_15": round(ece, 4),
        "brier": round(brier, 4),
        "temperature": round(float(temp), 4),
    }


def evaluate_calibrated_binary_head(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    test_logits: np.ndarray,
    test_y: np.ndarray,
) -> Dict[str, object]:
    """Fit Temp + Platt strictly on `val`, evaluate raw / Temp / Platt + cold operating points on `test`."""
    T = fit_temperature_binary(val_logits, val_y)
    a, b = fit_platt_binary(val_logits, val_y)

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


# ---------------- Fair Multi-Baseline Ablation Suite ----------------

def _pool_frozen_features(mean_t: torch.Tensor, delta_t: torch.Tensor) -> np.ndarray:
    """
    Static pooling of the EXACT SAME frozen LFM3-1.7B (mean_h, delta_h) chunks seen by JEPA:
    [global_mean(mean_h), last(mean_h), global_mean(delta_h), last(delta_h)] -> [N, 8192] float32.
    """
    m = mean_t.float()
    d = delta_t.float()
    f = torch.cat([m.mean(dim=1), m[:, -1, :], d.mean(dim=1), d[:, -1, :]], dim=-1)
    return f.numpy()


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
    """
    Faithful `arXiv:2607.06503` (Doomed from the Start) hidden-state linear probe on GPU:
    standardized [mean_h, last_h, mean_delta, last_delta] (8192-d) -> L2 logistic regression
    with weight-decay grid search on `val` + Platt calibration on `val`!
    """
    X_tr = _pool_frozen_features(tr_m, tr_d)
    X_va = _pool_frozen_features(va_m, va_d)
    X_te = _pool_frozen_features(te_m, te_d)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd
    X_te = (X_te - mu) / sd

    Xt_tr = torch.from_numpy(X_tr).to(device)
    yt_tr = torch.from_numpy(tr_y.astype(np.float32)).to(device)
    Xt_va = torch.from_numpy(X_va).to(device)
    Xt_te = torch.from_numpy(X_te).to(device)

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
            best_auroc = au
            best_wd = wd
            best_va_logits = va_l
            best_te_logits = te_l

    del Xt_tr, yt_tr, Xt_va, Xt_te
    torch.cuda.empty_cache()
    res = evaluate_calibrated_binary_head(best_va_logits, va_y, best_te_logits, te_y)
    res["best_weight_decay"] = best_wd
    res["input_dim"] = int(X_tr.shape[1])
    return res


def run_frozen_mlp_probe(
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
    """Nonlinear 2-layer MLP probe on exact same pooled frozen LFM3-1.7B states (zero temporal encoder/JEPA)."""
    X_tr = _pool_frozen_features(tr_m, tr_d)
    X_va = _pool_frozen_features(va_m, va_d)
    X_te = _pool_frozen_features(te_m, te_d)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    X_tr = torch.from_numpy((X_tr - mu) / sd)
    X_va = torch.from_numpy((X_va - mu) / sd).to(device)
    X_te = torch.from_numpy((X_te - mu) / sd).to(device)
    y_tr_t = torch.from_numpy(tr_y.astype(np.float32))

    mlp = nn.Sequential(
        nn.Linear(X_tr.shape[1], 512),
        nn.LayerNorm(512),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(512, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Dropout(0.20),
        nn.Linear(128, 1),
    ).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=5e-4, weight_decay=0.05)
    epochs = 20
    bs = 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(X_tr) / bs), eta_min=1e-5)

    best_au = -1.0
    best_va_l = None
    best_te_l = None
    for ep in range(epochs):
        mlp.train()
        perm = torch.randperm(len(X_tr))
        for s in range(0, len(X_tr), bs):
            idx = perm[s : s + bs]
            bx = X_tr[idx].to(device, non_blocking=True)
            by = y_tr_t[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(mlp(bx).squeeze(-1), by)
            loss.backward()
            opt.step()
            sched.step()
        mlp.eval()
        with torch.no_grad():
            va_l = mlp(X_va).squeeze(-1).cpu().numpy()
            au = compute_binary_metrics(va_y, _sigmoid(va_l))["auroc"]
            if au > best_au:
                best_au = au
                best_va_l = va_l
                best_te_l = mlp(X_te).squeeze(-1).cpu().numpy()

    del mlp, X_va, X_te
    torch.cuda.empty_cache()
    res = evaluate_calibrated_binary_head(best_va_l, va_y, best_te_l, te_y)
    res["params"] = int(sum(p.numel() for p in [torch.empty(8192, 512), torch.empty(512, 128), torch.empty(128, 1)]))
    return res


def run_lexical_tfidf_baseline(
    tr_txt: List[str],
    tr_y: np.ndarray,
    va_txt: List[str],
    va_y: np.ndarray,
    te_txt: List[str],
    te_y: np.ndarray,
) -> Dict[str, object]:
    """Strong Lexical TF-IDF (unigram+bigram, 30k features) + L2 LogisticRegression tuned & calibrated on `val`."""
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True, min_df=3)
    X_tr = vec.fit_transform(tr_txt)
    X_va = vec.transform(va_txt)
    X_te = vec.transform(te_txt)

    best_au = -1.0
    best_C = 1.0
    best_va_l = None
    best_te_l = None
    for C in (0.1, 0.3, 1.0, 3.0):
        clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
        clf.fit(X_tr, tr_y)
        va_l = clf.decision_function(X_va)
        au = compute_binary_metrics(va_y, _sigmoid(va_l))["auroc"]
        if au > best_au:
            best_au = au
            best_C = C
            best_va_l = va_l
            best_te_l = clf.decision_function(X_te)

    res = evaluate_calibrated_binary_head(best_va_l, va_y, best_te_l, te_y)
    res["best_C"] = best_C
    res["vocab_features"] = int(X_tr.shape[1])
    # Refit best C cleanly to export top 10 positive features for transparent confounder audit
    best_clf = LogisticRegression(C=best_C, max_iter=500, solver="lbfgs").fit(X_tr, tr_y)
    fnames = np.array(vec.get_feature_names_out())
    w = best_clf.coef_[0]
    res["top10_pos_features"] = [[str(fnames[i]), round(float(w[i]), 3)] for i in np.argsort(-w)[:10]]
    res["_val_logits"] = best_va_l
    res["_test_logits"] = best_te_l
    return res


def run_surprise_only_probe(
    tr_dyn: np.ndarray,
    tr_y: np.ndarray,
    va_dyn: np.ndarray,
    va_y: np.ndarray,
    te_dyn: np.ndarray,
    te_y: np.ndarray,
) -> Dict[str, object]:
    """Evaluate how much predictive signal sits in ONLY the 12-d JEPA dynamics/surprise features."""
    sc = StandardScaler()
    X_tr = sc.fit_transform(tr_dyn)
    X_va = sc.transform(va_dyn)
    X_te = sc.transform(te_dyn)
    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(X_tr, tr_y)
    return evaluate_calibrated_binary_head(clf.decision_function(X_va), va_y, clf.decision_function(X_te), te_y)


# ---------------- Training Loop Helper (Supports Full JEPA v2 AND lambda_jepa=0 Control!) ----------------

def train_critic_model(
    cfg: JEPACriticV2Config,
    lat256: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    lat512: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    view256: Dict[str, dict],
    view512: Dict[str, dict],
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    lambda_jepa: float,
    lambda_reg: float,
    label_tag: str,
) -> Tuple[EigenJEPACriticV2, Dict[str, object]]:
    model = EigenJEPACriticV2(cfg).to(device=device, dtype=torch.bfloat16)
    # Keep all 3 prediction heads strictly in FP32 for crisp probability calibration
    model.head_error.float()
    model.head_loop.float()
    model.head_rem.float()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)

    tr256_m, tr256_d = lat256["train"]
    tr512_m, tr512_d = lat512["train"]
    y256_err = torch.from_numpy(view256["train"]["y_err"])
    y256_loop = torch.from_numpy(view256["train"]["y_loop"])
    y256_rem = torch.from_numpy(view256["train"]["y_rem"])
    y512_err = torch.from_numpy(view512["train"]["y_err"])
    y512_loop = torch.from_numpy(view512["train"]["y_loop"])
    y512_rem = torch.from_numpy(view512["train"]["y_rem"])

    n256 = len(y256_err)
    n512 = len(y512_err)
    steps_per_ep = math.ceil(n256 / batch_size) + math.ceil(n512 / batch_size)
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(20, int(0.06 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    @torch.no_grad()
    def infer_split(m_cpu: torch.Tensor, d_cpu: torch.Tensor, zero_surprise: bool = False) -> Dict[str, np.ndarray]:
        model.eval()
        el, ll, rl, dyn = [], [], [], []
        cos_l, std_l = [], []
        for s in range(0, len(m_cpu), 256):
            e = min(s + 256, len(m_cpu))
            out = model(
                m_cpu[s:e].to(device, non_blocking=True),
                d_cpu[s:e].to(device, non_blocking=True),
                zero_surprise=zero_surprise,
            )
            el.append(out["err_logits"].cpu().numpy())
            ll.append(out["loop_logits"].cpu().numpy())
            rl.append(out["rem_logits"].cpu().numpy())
            dyn.append(out["dyn_feat"].cpu().numpy())
            cos_l.append(float(out["jepa_cos_sim"].item()))
            std_l.append(float(out["latent_std"].item()))
        return {
            "err_logits": np.concatenate(el, axis=0),
            "loop_logits": np.concatenate(ll, axis=0),
            "rem_logits": np.concatenate(rl, axis=0),
            "dyn_feat": np.concatenate(dyn, axis=0),
            "jepa_cos_sim": float(np.mean(cos_l)),
            "latent_std": float(np.mean(std_l)),
        }

    best_score = -1.0
    best_ep = 0
    best_sd = None
    global_step = 0
    train_tokens_total = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for (m_cpu, d_cpu, ye, yl, yr, tok_len) in (
            (tr256_m, tr256_d, y256_err, y256_loop, y256_rem, 256),
            (tr512_m, tr512_d, y512_err, y512_loop, y512_rem, 512),
        ):
            perm = torch.randperm(len(ye))
            for s in range(0, len(ye), batch_size):
                idx = perm[s : s + batch_size]
                if len(idx) < 8:
                    continue
                opt.zero_grad(set_to_none=True)
                out = model(
                    m_cpu[idx].to(device, non_blocking=True),
                    d_cpu[idx].to(device, non_blocking=True),
                    y_err=ye[idx].to(device, non_blocking=True),
                    y_loop=yl[idx].to(device, non_blocking=True),
                    y_rem=yr[idx].to(device, non_blocking=True),
                    lambda_jepa=lambda_jepa,
                    lambda_reg=lambda_reg,
                    zero_surprise=(lambda_jepa == 0.0),
                )
                out["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                global_step += 1
                if lambda_jepa > 0.0:
                    prog = global_step / float(total_steps)
                    mom = cfg.ema_momentum_start + prog * (cfg.ema_momentum_end - cfg.ema_momentum_start)
                    model.update_ema(mom)
                train_tokens_total += len(idx) * tok_len

        va256 = infer_split(*lat256["val"], zero_surprise=(lambda_jepa == 0.0))
        va512 = infer_split(*lat512["val"], zero_surprise=(lambda_jepa == 0.0))
        au_e256 = compute_binary_metrics(view256["val"]["y_err"], _sigmoid(va256["err_logits"]))["auroc"]
        au_e512 = compute_binary_metrics(view512["val"]["y_err"], _sigmoid(va512["err_logits"]))["auroc"]
        au_l256 = compute_binary_metrics(view256["val"]["y_loop"], _sigmoid(va256["loop_logits"]))["auroc"]
        au_l512 = compute_binary_metrics(view512["val"]["y_loop"], _sigmoid(va512["loop_logits"]))["auroc"]
        f1_r256 = compute_multiclass_metrics(view256["val"]["y_rem"], va256["rem_logits"])["macro_f1"]
        score = 0.35 * au_e256 + 0.35 * au_e512 + 0.10 * au_l256 + 0.10 * au_l512 + 0.10 * f1_r256

        if score > best_score:
            best_score = score
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 5, 10, 15, epochs) or ep == best_ep:
            print(
                f"  [{label_tag} ep {ep:2d}/{epochs}] val256 err={au_e256:.4f} loop={au_l256:.4f} remF1={f1_r256:.4f} | "
                f"val512 err={au_e512:.4f} loop={au_l512:.4f} | cos={va512['jepa_cos_sim']:.3f} std={va512['latent_std']:.3f}"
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
        "train_tokens_total": train_tokens_total,
        "train_wall_s": round(wall_s, 2),
        "train_avg_tok_per_s": round(train_tokens_total / max(1e-6, wall_s), 1),
        "best_sd": best_sd,
        "infer_fn": infer_split,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./models/LFM3-1.7B")
    ap.add_argument("--vault-glob", default="./data/trajectories/*.jsonl")
    ap.add_argument("--blackbox-glob", default="./data/blackbox/*/transcript_delta.jsonl")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lambda-jepa", type=float, default=0.25)
    ap.add_argument("--extract-batch-size", type=int, default=64)
    ap.add_argument("--num-extract-gpus", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ckpt-out", default="./checkpoints/jepa_critic_v2_best.pt")
    ap.add_argument("--report-out", default="./results/jepa_critic_v2_report.json")
    ap.add_argument("--cpu-check-only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = JEPACriticV2Config()
    probe_cpu = EigenJEPACriticV2(cfg)
    n_trainable = sum(p.numel() for p in probe_cpu.parameters() if p.requires_grad)
    n_ema = sum(p.numel() for p in probe_cpu.parameters() if not p.requires_grad)
    del probe_cpu
    print(
        f"[JEPA-v2] EigenJEPACriticV2 params: trainable={n_trainable/1e6:.2f}M | ema={n_ema/1e6:.2f}M | vocab_softmax_params=0",
        flush=True,
    )

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    t_mine = time.perf_counter()
    mined = mine_all_cortex_projects(args.vault_glob, args.blackbox_glob, tok, seed=args.seed)
    v256 = mined["view_256"]
    v512 = mined["view_512"]
    audit = mined["audit"]
    mine_s = time.perf_counter() - t_mine
    print(f"[JEPA-v2] Mined all Cortex projects in {mine_s:.1f}s:", flush=True)
    print(f"  sessions={audit['total_unique_sessions']} splits={audit['sessions_per_split']} overlaps={audit['session_overlaps']}", flush=True)
    print(f"  buckets={audit['distinct_project_buckets']} blackbox_rows={audit['blackbox_dec2026_rows_mined']}", flush=True)
    for tag, vw in (("pre_256", v256), ("pre_512", v512)):
        for sp in ("train", "val", "test"):
            ye, yl, yr = vw[sp]["y_err"], vw[sp]["y_loop"], vw[sp]["y_rem"]
            rc = {int(k): int((yr == k).sum()) for k in (0, 1, 2)}
            print(
                f"  {tag} {sp:5s}: N={len(ye):5d} | err_pos={int(ye.sum()):5d} ({100*ye.mean():.1f}%) | "
                f"loop_pos={int(yl.sum()):5d} ({100*yl.mean():.1f}%) | rem={rc}",
                flush=True,
            )
    print(f"  domain_audit_256={audit['domain_audit_256']}", flush=True)
    print(f"  error_pat_audit={audit['pre_error_text_error_pat_audit']}", flush=True)
    if args.cpu_check_only:
        print("[JEPA-v2] CPU-only zero-leakage & param check PASS.", flush=True)
        return

    # 1. Extract frozen LFM3-1.7B R=8 chunked latents across 2x RTX 3090 (loading LFM3 ONCE per GPU!)
    # Use NVMe scratch (not /tmp tmpfs) and delete each shard immediately after loading to keep host RAM minimal.
    cache_dir = Path("./.tmp_jepa_v2_cache")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    t_ext0 = time.perf_counter()
    named_arrays = [
        ("256_train", v256["train"]["ids"], args.extract_batch_size),
        ("256_val", v256["val"]["ids"], args.extract_batch_size),
        ("256_test", v256["test"]["ids"], args.extract_batch_size),
        ("512_train", v512["train"]["ids"], max(16, args.extract_batch_size * 3 // 4)),
        ("512_val", v512["val"]["ids"], max(16, args.extract_batch_size * 3 // 4)),
        ("512_test", v512["test"]["ids"], max(16, args.extract_batch_size * 3 // 4)),
    ]
    total_ext_toks = sum(int(arr.size) for _, arr, _ in named_arrays)
    try:
        extracted = extract_all_views_multi_gpu(
            args.model_dir,
            named_arrays,
            cache_dir,
            chunk_stride=cfg.chunk_stride,
            num_gpus=args.num_extract_gpus,
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    lat256 = {sp: extracted[f"256_{sp}"] for sp in ("train", "val", "test")}
    lat512 = {sp: extracted[f"512_{sp}"] for sp in ("train", "val", "test")}
    del extracted

    ext_s = time.perf_counter() - t_ext0
    ext_tok_s = total_ext_toks / max(1e-6, ext_s)
    print(f"[JEPA-v2] Extracted {total_ext_toks/1e6:.2f}M frozen LFM3 tokens in {ext_s:.1f}s ({ext_tok_s:.0f} tok/s)", flush=True)

    # Confirm 0.0000 GiB base VRAM in parent before standalone JEPA Critic v2 training!
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_vram_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
    print(f"[JEPA-v2] Post-unload parent base VRAM={base_vram_gib:.4f} GiB on {gpu_name}", flush=True)

    # 2. Train FULL JEPA Critic v2 (world model + multi-anchor predictive surprise + VICReg)
    print("\n[JEPA-v2] Training FULL Multi-Horizon JEPA Critic v2...", flush=True)
    model_full, info_full = train_critic_model(
        cfg, lat256, lat512, v256, v512, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        lambda_jepa=args.lambda_jepa, lambda_reg=0.08, label_tag="JEPA-v2",
    )
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # Inference on train/val/test for Full JEPA Critic v2 (and zero-surprise eval ablation)
    infer_full = info_full["infer_fn"]
    tr256_out = infer_full(*lat256["train"], zero_surprise=False)
    va256_out = infer_full(*lat256["val"], zero_surprise=False)
    te256_out = infer_full(*lat256["test"], zero_surprise=False)
    va256_nosurp = infer_full(*lat256["val"], zero_surprise=True)
    te256_nosurp = infer_full(*lat256["test"], zero_surprise=True)

    tr512_out = infer_full(*lat512["train"], zero_surprise=False)
    va512_out = infer_full(*lat512["val"], zero_surprise=False)
    te512_out = infer_full(*lat512["test"], zero_surprise=False)
    va512_nosurp = infer_full(*lat512["val"], zero_surprise=True)
    te512_nosurp = infer_full(*lat512["test"], zero_surprise=True)

    # Measure B=1 CUDA-event inference latency (512-tok = 64 chunks & 256-tok = 32 chunks) + steady B=128 tok/s
    def _bench_b1(m_t: torch.Tensor, d_t: torch.Tensor, tok_len: int) -> Dict[str, float]:
        b1_m = m_t[:1].to(device)
        b1_d = d_t[:1].to(device)
        model_full.eval()
        with torch.no_grad():
            for _ in range(30):
                _ = model_full(b1_m, b1_d)
            torch.cuda.synchronize(device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            lats = []
            for _ in range(200):
                ev0.record()
                _ = model_full(b1_m, b1_d)
                ev1.record()
                torch.cuda.synchronize(device)
                lats.append(ev0.elapsed_time(ev1))
        lats.sort()
        return {
            "seq_len_tokens": tok_len,
            "num_chunks": tok_len // cfg.chunk_stride,
            "median_ms": round(float(lats[len(lats) // 2]), 4),
            "mean_ms": round(float(sum(lats) / len(lats)), 4),
            "p95_ms": round(float(lats[int(0.95 * len(lats))]), 4),
        }

    b1_lat_256 = _bench_b1(*lat256["test"], 256)
    b1_lat_512 = _bench_b1(*lat512["test"], 512)

    # Steady-state B=128 train step throughput on 512-tok sequences
    opt_b = torch.optim.AdamW([p for p in model_full.parameters() if p.requires_grad], lr=args.lr, fused=True)
    bm_b = lat512["train"][0][:128].to(device)
    bd_b = lat512["train"][1][:128].to(device)
    ye_b = torch.from_numpy(v512["train"]["y_err"][:128]).to(device)
    yl_b = torch.from_numpy(v512["train"]["y_loop"][:128]).to(device)
    yr_b = torch.from_numpy(v512["train"]["y_rem"][:128]).to(device)
    model_full.train()
    for _ in range(5):
        opt_b.zero_grad(set_to_none=True)
        model_full(bm_b, bd_b, y_err=ye_b, y_loop=yl_b, y_rem=yr_b)["total_loss"].backward()
        opt_b.step()
    torch.cuda.synchronize(device)
    t_sb = time.perf_counter()
    for _ in range(40):
        opt_b.zero_grad(set_to_none=True)
        model_full(bm_b, bd_b, y_err=ye_b, y_loop=yl_b, y_rem=yr_b)["total_loss"].backward()
        opt_b.step()
    torch.cuda.synchronize(device)
    steady_tok_s = (40 * 128 * 512) / max(1e-6, time.perf_counter() - t_sb)
    del opt_b, bm_b, bd_b, ye_b, yl_b, yr_b

    # Restore exact best weights before saving checkpoint
    best_sd = info_full["best_sd"]
    del model_full
    torch.cuda.empty_cache()

    # 3. Control Ablation: Identical 4-layer Temporal Chunk Encoder WITHOUT JEPA loss/surprise (lambda_jepa=0)
    print("\n[JEPA-v2] Training Control Ablation: Temporal Chunk Encoder ONLY (lambda_jepa=0)...", flush=True)
    model_nojepa, info_nojepa = train_critic_model(
        cfg, lat256, lat512, v256, v512, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        lambda_jepa=0.0, lambda_reg=0.0, label_tag="NoJEPA-Enc",
    )
    infer_nj = info_nojepa["infer_fn"]
    va256_nj = infer_nj(*lat256["val"], zero_surprise=True)
    te256_nj = infer_nj(*lat256["test"], zero_surprise=True)
    va512_nj = infer_nj(*lat512["val"], zero_surprise=True)
    te512_nj = infer_nj(*lat512["test"], zero_surprise=True)
    del model_nojepa
    torch.cuda.empty_cache()

    # 4. Calibrate ALL 3 heads of JEPA Critic v2 strictly on natural-prior `val` and evaluate on `test`
    def _eval_jepa_view(tag: str, vw: dict, va_o: dict, te_o: dict) -> Dict[str, object]:
        err_res = evaluate_calibrated_binary_head(va_o["err_logits"], vw["val"]["y_err"], te_o["err_logits"], vw["test"]["y_err"])
        loop_res = evaluate_calibrated_binary_head(va_o["loop_logits"], vw["val"]["y_loop"], te_o["loop_logits"], vw["test"]["y_loop"])
        rem_T = fit_temperature_multiclass(va_o["rem_logits"], vw["val"]["y_rem"])
        rem_raw = compute_multiclass_metrics(vw["test"]["y_rem"], te_o["rem_logits"], temp=1.0)
        rem_cal = compute_multiclass_metrics(vw["test"]["y_rem"], te_o["rem_logits"], temp=rem_T)

        # Per-domain breakdown on held-out test (using Platt-calibrated p_error_ahead!)
        a = err_res["calibration_params"]["platt_a"]
        b = err_res["calibration_params"]["platt_b"]
        p_test = _sigmoid(a * te_o["err_logits"] + b)
        dom_arr = np.array(vw["test"]["domain"])
        per_domain = {}
        for dom in sorted(set(vw["test"]["domain"])):
            mask = dom_arr == dom
            if mask.sum() >= 10:
                per_domain[dom] = compute_binary_metrics(vw["test"]["y_err"][mask], p_test[mask])
        return {
            "p_error_ahead": err_res,
            "p_loop_or_wait_tax": loop_res,
            "remaining_turns_bucket": {"test_raw": rem_raw, "test_temp_calibrated": rem_cal},
            "per_domain_test_error_ahead": per_domain,
            "latent_health": {
                "val_jepa_cos_sim": round(va_o["jepa_cos_sim"], 4),
                "test_jepa_cos_sim": round(te_o["jepa_cos_sim"], 4),
                "val_latent_std": round(va_o["latent_std"], 4),
                "test_latent_std": round(te_o["latent_std"], 4),
            },
        }

    jepa_res_256 = _eval_jepa_view("256", v256, va256_out, te256_out)
    jepa_res_512 = _eval_jepa_view("512", v512, va512_out, te512_out)

    # 5. Direct Fair Ablations on EXACT SAME held-out pre-error test sequences (`256` & `512`)
    print("\n[JEPA-v2] Running fair baseline ablations (Frozen-LFM3 Linear Probe, Frozen-LFM3 MLP Probe, Lexical TF-IDF, JEPA Surprise Alone)...", flush=True)
    ablations = {}
    for tag, vw, lat, tr_o, va_o, te_o, va_ns, te_ns, va_nj, te_nj in (
        ("strict_pre_error_256", v256, lat256, tr256_out, va256_out, te256_out, va256_nosurp, te256_nosurp, va256_nj, te256_nj),
        ("strict_pre_error_512", v512, lat512, tr512_out, va512_out, te512_out, va512_nosurp, te512_nosurp, va512_nj, te512_nj),
    ):
        lin_err = run_frozen_linear_probe(
            *lat["train"], vw["train"]["y_err"],
            *lat["val"], vw["val"]["y_err"],
            *lat["test"], vw["test"]["y_err"],
            device=device,
        )
        lin_loop = run_frozen_linear_probe(
            *lat["train"], vw["train"]["y_loop"],
            *lat["val"], vw["val"]["y_loop"],
            *lat["test"], vw["test"]["y_loop"],
            device=device,
        )
        mlp_err = run_frozen_mlp_probe(
            *lat["train"], vw["train"]["y_err"],
            *lat["val"], vw["val"]["y_err"],
            *lat["test"], vw["test"]["y_err"],
            device=device,
        )
        tfidf_err = run_lexical_tfidf_baseline(
            vw["train"]["text"], vw["train"]["y_err"],
            vw["val"]["text"], vw["val"]["y_err"],
            vw["test"]["text"], vw["test"]["y_err"],
        )
        tfidf_loop = run_lexical_tfidf_baseline(
            vw["train"]["text"], vw["train"]["y_loop"],
            vw["val"]["text"], vw["val"]["y_loop"],
            vw["test"]["text"], vw["test"]["y_loop"],
        )
        surp_only_err = run_surprise_only_probe(
            tr_o["dyn_feat"], vw["train"]["y_err"],
            va_o["dyn_feat"], vw["val"]["y_err"],
            te_o["dyn_feat"], vw["test"]["y_err"],
        )
        jepa_nosurp_err = evaluate_calibrated_binary_head(
            va_ns["err_logits"], vw["val"]["y_err"], te_ns["err_logits"], vw["test"]["y_err"]
        )
        nojepa_enc_err = evaluate_calibrated_binary_head(
            va_nj["err_logits"], vw["val"]["y_err"], te_nj["err_logits"], vw["test"]["y_err"]
        )
        nojepa_enc_loop = evaluate_calibrated_binary_head(
            va_nj["loop_logits"], vw["val"]["y_loop"], te_nj["loop_logits"], vw["test"]["y_loop"]
        )

        jepa_err_ref = (jepa_res_256 if tag.endswith("256") else jepa_res_512)["p_error_ahead"]
        jepa_loop_ref = (jepa_res_256 if tag.endswith("256") else jepa_res_512)["p_loop_or_wait_tax"]

        # Blend JEPA Critic v2 + Lexical TF-IDF (fit strictly on `val` logits -> cold test!)
        tf_va_l = tfidf_err.pop("_val_logits")
        tf_te_l = tfidf_err.pop("_test_logits")
        tfidf_loop.pop("_val_logits", None)
        tfidf_loop.pop("_test_logits", None)
        blend_clf = LogisticRegression(C=1.0, max_iter=500).fit(
            np.column_stack([va_o["err_logits"], tf_va_l]), vw["val"]["y_err"]
        )
        blend_va_l = blend_clf.decision_function(np.column_stack([va_o["err_logits"], tf_va_l]))
        blend_te_l = blend_clf.decision_function(np.column_stack([te_o["err_logits"], tf_te_l]))
        jepa_plus_tfidf_err = evaluate_calibrated_binary_head(
            blend_va_l, vw["val"]["y_err"], blend_te_l, vw["test"]["y_err"]
        )
        jepa_plus_tfidf_err["blend_weights_jepa_tfidf"] = [round(float(x), 4) for x in blend_clf.coef_[0]]

        ablations[tag] = {
            "p_error_ahead": {
                "jepa_critic_v2_full": jepa_err_ref,
                "jepa_critic_v2_no_surprise_eval": jepa_nosurp_err,
                "temporal_encoder_no_jepa_loss": nojepa_enc_err,
                "jepa_12d_surprise_only": surp_only_err,
                "frozen_lfm3_linear_probe": lin_err,
                "frozen_lfm3_mlp_probe": mlp_err,
                "lexical_tfidf_logreg": tfidf_err,
                "jepa_plus_tfidf_fusion": jepa_plus_tfidf_err,
                "summary_deltas_test_platt": {
                    "jepa_vs_linear_probe_auroc": round(
                        jepa_err_ref["test_platt_calibrated"]["auroc"] - lin_err["test_platt_calibrated"]["auroc"], 4
                    ),
                    "jepa_vs_linear_probe_auprc": round(
                        jepa_err_ref["test_platt_calibrated"]["auprc"] - lin_err["test_platt_calibrated"]["auprc"], 4
                    ),
                    "jepa_vs_mlp_probe_auroc": round(
                        jepa_err_ref["test_platt_calibrated"]["auroc"] - mlp_err["test_platt_calibrated"]["auroc"], 4
                    ),
                    "jepa_vs_nojepa_enc_auroc": round(
                        jepa_err_ref["test_platt_calibrated"]["auroc"] - nojepa_enc_err["test_platt_calibrated"]["auroc"], 4
                    ),
                    "jepa_vs_tfidf_auroc": round(
                        jepa_err_ref["test_platt_calibrated"]["auroc"] - tfidf_err["test_platt_calibrated"]["auroc"], 4
                    ),
                    "fusion_vs_tfidf_auroc": round(
                        jepa_plus_tfidf_err["test_platt_calibrated"]["auroc"] - tfidf_err["test_platt_calibrated"]["auroc"], 4
                    ),
                },
            },
            "p_loop_or_wait_tax": {
                "jepa_critic_v2_full": jepa_loop_ref,
                "temporal_encoder_no_jepa_loss": nojepa_enc_loop,
                "frozen_lfm3_linear_probe": lin_loop,
                "lexical_tfidf_logreg": tfidf_loop,
                "summary_deltas_test_platt": {
                    "jepa_vs_linear_probe_auroc": round(
                        jepa_loop_ref["test_platt_calibrated"]["auroc"] - lin_loop["test_platt_calibrated"]["auroc"], 4
                    ),
                    "jepa_vs_nojepa_enc_auroc": round(
                        jepa_loop_ref["test_platt_calibrated"]["auroc"] - nojepa_enc_loop["test_platt_calibrated"]["auroc"], 4
                    ),
                    "jepa_vs_tfidf_auroc": round(
                        jepa_loop_ref["test_platt_calibrated"]["auroc"] - tfidf_loop["test_platt_calibrated"]["auroc"], 4
                    ),
                },
            },
        }

    # 6. Save checkpoint (including fitted post-hoc calibration params!) & full JSON report
    ckpt_path = Path(args.ckpt_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_bundle = {
        "strict_pre_error_256": {
            "p_error_ahead": jepa_res_256["p_error_ahead"]["calibration_params"],
            "p_loop_or_wait_tax": jepa_res_256["p_loop_or_wait_tax"]["calibration_params"],
            "remaining_turns_bucket_T": jepa_res_256["remaining_turns_bucket"]["test_temp_calibrated"]["temperature"],
        },
        "strict_pre_error_512": {
            "p_error_ahead": jepa_res_512["p_error_ahead"]["calibration_params"],
            "p_loop_or_wait_tax": jepa_res_512["p_loop_or_wait_tax"]["calibration_params"],
            "remaining_turns_bucket_T": jepa_res_512["remaining_turns_bucket"]["test_temp_calibrated"]["temperature"],
        },
    }
    torch.save(
        {
            "version": "jepa_critic_v2",
            "config": cfg.__dict__,
            "best_epoch": info_full["best_epoch"],
            "state_dict": best_sd,
            "calibration": calibration_bundle,
            "vocab_softmax_params": 0,
        },
        ckpt_path,
    )

    def _split_summary(vw: dict) -> dict:
        out_s = {}
        for sp in ("train", "val", "test"):
            ye, yl, yr = vw[sp]["y_err"], vw[sp]["y_loop"], vw[sp]["y_rem"]
            out_s[sp] = {
                "n": int(len(ye)),
                "err_pos": int(ye.sum()),
                "err_rate": round(float(ye.mean()), 4),
                "loop_pos": int(yl.sum()),
                "loop_rate": round(float(yl.mean()), 4),
                "rem_counts": {str(k): int((yr == k).sum()) for k in (0, 1, 2)},
            }
        return out_s

    report = {
        "version": "jepa_critic_v2",
        "gpu": gpu_name,
        "model_dir": args.model_dir,
        "sources": {"vault_glob": args.vault_glob, "blackbox_glob": args.blackbox_glob},
        "config": cfg.__dict__,
        "params": {
            "trainable": n_trainable,
            "ema_target": n_ema,
            "vocab_softmax_params": 0,
        },
        "dataset_audit": {
            **audit,
            "mine_wall_s": round(mine_s, 2),
            "strict_pre_error_256_splits": _split_summary(v256),
            "strict_pre_error_512_splits": _split_summary(v512),
        },
        "throughput_and_memory": {
            "frozen_lfm3_extract_tok_per_s": round(ext_tok_s, 1),
            "frozen_lfm3_extract_s": round(ext_s, 2),
            "frozen_lfm3_extract_total_tokens": total_ext_toks,
            "post_unload_parent_base_vram_gib": round(base_vram_gib, 4),
            "jepa_train_avg_tok_per_s": info_full["train_avg_tok_per_s"],
            "jepa_train_steady_b128_tok_per_s": round(steady_tok_s, 1),
            "jepa_train_total_tokens": info_full["train_tokens_total"],
            "jepa_train_wall_s": info_full["train_wall_s"],
            "jepa_standalone_peak_vram_gib": round(peak_vram_gib, 3),
            "b1_inference_latency_256_ms": b1_lat_256,
            "b1_inference_latency_512_ms": b1_lat_512,
        },
        "training_summary": {
            "jepa_v2_best_epoch": info_full["best_epoch"],
            "jepa_v2_best_val_composite": info_full["best_val_composite"],
            "nojepa_control_best_epoch": info_nojepa["best_epoch"],
            "nojepa_control_best_val_composite": info_nojepa["best_val_composite"],
        },
        "calibration_bundle": calibration_bundle,
        "heldout_jepa_v2": {
            "strict_pre_error_256": jepa_res_256,
            "strict_pre_error_512": jepa_res_512,
        },
        "ablations": ablations,
        "checkpoint": str(ckpt_path),
    }

    rep_path = Path(args.report_out)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"\n[JEPA-v2 DONE] Saved report -> {rep_path} & ckpt -> {ckpt_path}", flush=True)
    for tag in ("strict_pre_error_256", "strict_pre_error_512"):
        ab = ablations[tag]["p_error_ahead"]
        print(f"\n=== {tag} (p_error_ahead, test_platt_calibrated) ===", flush=True)
        for name in (
            "jepa_critic_v2_full",
            "jepa_critic_v2_no_surprise_eval",
            "temporal_encoder_no_jepa_loss",
            "jepa_12d_surprise_only",
            "frozen_lfm3_linear_probe",
            "frozen_lfm3_mlp_probe",
            "lexical_tfidf_logreg",
            "jepa_plus_tfidf_fusion",
        ):
            m = ab[name]["test_platt_calibrated"]
            op5 = ab[name]["operating_points_platt"]["auto_intervene_fpr_le_5pct"]["test_cold"]
            print(
                f"  {name:34s} AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} F1={m['best_f1']:.4f} "
                f"P@R50={m['prec_at_rec50']:.4f} ECE={m['ece_15']:.4f} Brier={m['brier']:.4f} | "
                f"@FPR<=5%: P={op5['precision']:.3f} R={op5['recall']:.3f} FPR={op5['fpr']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

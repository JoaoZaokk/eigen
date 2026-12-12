#!/usr/bin/env python3
"""Mission #177B — Cassandra Sidecar Counterfactual Dry-Run Bifurcation (FORK-ON-TRIGGER) Live on Qwen4-35B-A3B.

Strict isolation & safety invariants:
  - CPU ONLY (`CUDA_VISIBLE_DEVICES=""` set before imports; ZERO torch/CUDA imports).
  - Talks ONLY to LAN `qwen4-35b-lan3090` via `scripts/eigen_live_providers.py` + `cortex-wire`.
  - Executes every task inside isolated temporary `git worktree` repos + fail-closed `/usr/bin/bwrap`.
  - NEVER mutates `./data/` or any live Cortex database.
  - NEVER logs or serializes API keys/tokens (strict zero-secret scan before writing outputs).
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import glob
import hashlib
import json
import math
import pickle
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

CORTEX_ROOT = Path(".")
EIGEN_SPEC_ROOT = Path(".")
if str(CORTEX_ROOT) not in sys.path:
    sys.path.insert(0, str(CORTEX_ROOT))

from eigen.runner import CodeRunner, RunnerConfig
from eigen.sandbox import SandboxConfig, require_bwrap, run_sandboxed
from eigen.verify import tree_fingerprint
from scripts.eigen_live_providers import (
    LiveWireEnv,
    ModelArmSpec,
    discover_live_models,
    verify_live_wire_invariants,
)

DEFAULT_VAULT_GLOB = "./data/trajectories/*.jsonl"
DEFAULT_BLACKBOX_GLOB = "./data/blackbox/*/transcript_delta.jsonl"
DEFAULT_SIDECAR_CKPT = EIGEN_SPEC_ROOT / "checkpoints" / "cassandra_blackbox_sidecar_cpu.pkl"
DEFAULT_RESULTS_DIR = EIGEN_SPEC_ROOT / "results"

# Calibrated from Cassandra v2 / v3-long (`cassandra_steering_report.md`: thr_ent=0.45 nats)
CASSANDRA_THR_ENT_NATS = 0.45
CASSANDRA_THR_LOOP = 0.58
CASSANDRA_THR_ERROR = 0.62


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _peak_rss_mib() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmHWM:"):
                return round(int(ln.split()[1]) / 1024.0, 2)
    except (OSError, ValueError, IndexError):
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


# ---------------------------------------------------------------------------
# 1. CPU Black-Box Cassandra Sidecar (Trained Lexical TF-IDF + Live Entropy/Loop Dynamics)
# ---------------------------------------------------------------------------

_SYNTH_CONT_PAT = re.compile(
    r"(continuação da mesma tarefa|continuacao da mesma tarefa|saída da última ferramenta|saida da ultima ferramenta)",
    re.IGNORECASE,
)
_ERROR_PAT = re.compile(
    r"(Traceback \(most recent call last\)|AssertionError|SyntaxError|TypeError|ValueError|KeyError|IndexError|"
    r"ModuleNotFoundError|ImportError|FileNotFoundError|PermissionError|TimeoutExpired|error\[E\d+\]|"
    r"panicked at|compilation failed|exit code [1-9]|returncode=[1-9]|Command failed|FAILED)",
    re.IGNORECASE,
)
_STRICT_TOOL_ERR_PAT = re.compile(
    r"(Traceback \(most recent call last\)|error\[E\d+\]|panicked at|SyntaxError|AssertionError|"
    r"returncode=[1-9]|exit status:? [1-9]|FAILED)",
    re.IGNORECASE,
)


def _serialize_msg_compact(m: dict[str, Any], max_chars: int = 750) -> str:
    role = str(m.get("role") or "unknown")
    content = m.get("content")
    if isinstance(content, list):
        pieces = []
        for blk in content:
            if isinstance(blk, dict):
                pieces.append(str(blk.get("text") or blk.get("content") or ""))
            else:
                pieces.append(str(blk))
        txt = "\n".join(pieces)
    else:
        txt = str(content or "")
    parts = [f"[{role}] {txt[:max_chars]}"]
    tcs = m.get("tool_calls") or []
    if isinstance(tcs, list):
        for tc in tcs[:2]:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                nm = str(fn.get("name") or tc.get("name") or "tool")
                ag = str(fn.get("arguments") or "")[:240]
                parts.append(f"[call:{nm} {ag}]")
    return "\n".join(parts)


def _extract_vault_example(row: dict[str, Any]) -> tuple[str, str, int, int] | None:
    sid = str(row.get("session_id") or row.get("id") or "")
    msgs = row.get("messages")
    if not sid or not isinstance(msgs, list) or len(msgs) < 3:
        return None
    ser = [_serialize_msg_compact(m) for m in msgs]
    first_err_idx = None
    for i, (m, txt) in enumerate(zip(msgs, ser)):
        role = str(m.get("role") or "")
        if role == "tool" and (m.get("is_error") or _ERROR_PAT.search(txt)):
            first_err_idx = i
            break
        if role == "assistant" and i >= 2 and _ERROR_PAT.search(txt):
            first_err_idx = i
            break
    pre_ser = ser[:first_err_idx] if first_err_idx is not None else ser[:18]
    if len(pre_ser) < 2:
        return None
    pre_txt = "\n".join(pre_ser)
    if len(pre_txt) < 400 or _SYNTH_CONT_PAT.search(pre_txt[:400]):
        return None
    # Keep last 2200 chars (~550 tokens) to match live sliding window
    pre_win = pre_txt[-2200:]
    outcome = str(row.get("outcome") or "")
    y_err = 1 if outcome in ("recovered_after_error", "error_trace") else 0
    n_err = int(row.get("n_tool_errors") or 0)
    # Count future no-action streaks / errors strictly after pre_ser
    fut_msgs = msgs[len(pre_ser):]
    fut_ser = ser[len(pre_ser):]
    fut_errs = sum(
        1 for m, t in zip(fut_msgs, fut_ser)
        if str(m.get("role")) == "tool" and (m.get("is_error") or _STRICT_TOOL_ERR_PAT.search(t))
    )
    eff_errs = max(n_err, fut_errs) if y_err == 1 else 0
    max_na = cur_na = 0
    for m in fut_msgs:
        if str(m.get("role")) == "assistant":
            if not (m.get("tool_calls") or []):
                cur_na += 1
                max_na = max(max_na, cur_na)
            else:
                cur_na = 0
    y_loop = 1 if (eff_errs >= 2 or max_na >= 3) else 0
    return sid, pre_win, y_err, y_loop


def _parse_blackbox_examples(fp: str) -> list[tuple[str, str, int, int]]:
    out: list[tuple[str, str, int, int]] = []
    sid = Path(fp).parent.name
    msgs: list[dict[str, Any]] = []
    try:
        with open(fp, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    ev = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                role = str(ev.get("role") or ev.get("type") or "")
                if role in ("user", "assistant", "tool", "tool_result"):
                    r_norm = "tool" if role == "tool_result" else role
                    msgs.append({
                        "role": r_norm,
                        "content": ev.get("content") or ev.get("text") or ev.get("message") or "",
                        "is_error": bool(ev.get("is_error")),
                        "tool_calls": ev.get("tool_calls") or [],
                    })
    except OSError:
        return []
    if len(msgs) < 4:
        return []
    ser = [_serialize_msg_compact(m) for m in msgs[:40]]
    first_err_idx = None
    for i, (m, txt) in enumerate(zip(msgs[:40], ser)):
        if m["role"] == "tool" and (m.get("is_error") or _ERROR_PAT.search(txt)):
            first_err_idx = i
            break
    pre_ser = ser[:first_err_idx] if first_err_idx is not None else ser[:16]
    if len(pre_ser) < 2:
        return []
    pre_txt = "\n".join(pre_ser)
    if len(pre_txt) < 350 or _SYNTH_CONT_PAT.search(pre_txt[:400]):
        return []
    fut_msgs = msgs[len(pre_ser):]
    fut_ser = [_serialize_msg_compact(m) for m in fut_msgs]
    fut_errs = sum(
        1 for m, t in zip(fut_msgs, fut_ser)
        if m["role"] == "tool" and (m.get("is_error") or _STRICT_TOOL_ERR_PAT.search(t))
    )
    y_err = 1 if fut_errs >= 1 else 0
    y_loop = 1 if fut_errs >= 2 else 0
    out.append((f"bb:{sid}", pre_txt[-2200:], y_err, y_loop))
    return out


def _fit_platt_1d(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit Platt scaling (a * logit + b) via 1D L2-regularized LogisticRegression on val split."""
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    cal = LogisticRegression(C=10.0, max_iter=300)
    cal.fit(logits.reshape(-1, 1), y)
    a = float(max(0.05, cal.coef_[0][0]))
    b = float(cal.intercept_[0])
    return a, b


def _binary_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y))
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return round(ece, 4)


@dataclass
class CassandraTurnSignal:
    turn: int
    p_error: float
    p_loop: float
    p_lex_err: float
    p_lex_loop: float
    h_mean_nats: float | None
    h_p90_nats: float | None
    mean_surprisal: float | None
    think_repeat_ratio: float
    reasoning_tokens: int
    same_err_streak: int
    unchanged_fp_streak: int
    max_code_jaccard: float
    no_action_streak: int
    truncated: bool
    tool_failed: bool
    triggered: bool
    trigger_reasons: list[str]
    sidecar_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CassandraSidecar:
    """CPU-only calibrated black-box Cassandra Sidecar combining trained Vault/Blackbox TF-IDF
    error/loop heads with live Qwen4-35B logprob entropy + overthinking + action-stagnation dynamics.
    """

    def __init__(
        self,
        vec: TfidfVectorizer,
        clf_err: LogisticRegression,
        platt_err: tuple[float, float],
        clf_loop: LogisticRegression,
        platt_loop: tuple[float, float],
        train_meta: dict[str, Any],
        *,
        thr_loop: float = CASSANDRA_THR_LOOP,
        thr_error: float = CASSANDRA_THR_ERROR,
        thr_ent_nats: float = CASSANDRA_THR_ENT_NATS,
    ) -> None:
        self.vec = vec
        self.clf_err = clf_err
        self.platt_err = platt_err
        self.clf_loop = clf_loop
        self.platt_loop = platt_loop
        self.train_meta = train_meta
        self.thr_loop = thr_loop
        self.thr_error = thr_error
        self.thr_ent_nats = thr_ent_nats

    @classmethod
    def train_or_load(
        cls,
        ckpt_path: Path = DEFAULT_SIDECAR_CKPT,
        *,
        vault_glob: str = DEFAULT_VAULT_GLOB,
        blackbox_glob: str = DEFAULT_BLACKBOX_GLOB,
        max_examples: int = 3600,
        force_retrain: bool = False,
    ) -> "CassandraSidecar":
        if ckpt_path.is_file() and not force_retrain:
            with open(ckpt_path, "rb") as f:
                d = pickle.load(f)
            return cls(
                d["vec"], d["clf_err"], d["platt_err"], d["clf_loop"], d["platt_loop"], d["train_meta"]
            )

        t0 = time.monotonic()
        rows: list[tuple[str, str, int, int]] = []
        seen_sids: set[str] = set()

        vfiles = sorted(glob.glob(vault_glob))
        per_shard_cap = max(80, (max_examples - 250) // max(1, len(vfiles)))
        for fp in vfiles:
            shard_n = 0
            with open(fp, encoding="utf-8", errors="replace") as f:
                for ln in f:
                    if shard_n >= per_shard_cap or len(rows) >= max_examples - 200:
                        break
                    try:
                        obj = json.loads(ln)
                    except ValueError:
                        continue
                    ex = _extract_vault_example(obj)
                    if ex is None:
                        continue
                    rows.append(ex)
                    seen_sids.add(ex[0])
                    shard_n += 1

        bb_added = 0
        for bfp in sorted(glob.glob(blackbox_glob)):
            if len(rows) >= max_examples:
                break
            for ex in _parse_blackbox_examples(bfp):
                if ex[0].removeprefix("bb:") in seen_sids:
                    continue
                rows.append(ex)
                bb_added += 1

        # Deterministic session-disjoint 80/20 train/val split (zero session leakage!)
        tr_rows, va_rows = [], []
        tr_sids, va_sids = set(), set()
        for sid, txt, ye, yl in rows:
            h = int(hashlib.md5(sid.encode("utf-8")).hexdigest()[:8], 16) % 100
            if h < 20:
                va_rows.append((sid, txt, ye, yl))
                va_sids.add(sid)
            else:
                tr_rows.append((sid, txt, ye, yl))
                tr_sids.add(sid)
        assert len(tr_sids & va_sids) == 0, "Session leakage detected!"

        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=3)
        X_tr = vec.fit_transform([r[1] for r in tr_rows])
        X_va = vec.transform([r[1] for r in va_rows])

        y_err_tr = np.array([r[2] for r in tr_rows], dtype=np.int32)
        y_err_va = np.array([r[2] for r in va_rows], dtype=np.int32)
        y_loop_tr = np.array([r[3] for r in tr_rows], dtype=np.int32)
        y_loop_va = np.array([r[3] for r in va_rows], dtype=np.int32)

        def _fit_best(y_tr: np.ndarray, y_va: np.ndarray) -> tuple[LogisticRegression, tuple[float, float], float, float]:
            best_clf, best_au = None, -1.0
            for C in (0.3, 1.0, 3.0):
                clf = LogisticRegression(C=C, max_iter=400, solver="lbfgs")
                clf.fit(X_tr, y_tr)
                va_log = clf.decision_function(X_va)
                au = float(roc_auc_score(y_va, va_log)) if len(np.unique(y_va)) == 2 else 0.5
                if au > best_au:
                    best_au = au
                    best_clf = clf
            assert best_clf is not None
            va_log = best_clf.decision_function(X_va)
            a, b = _fit_platt_1d(va_log, y_va)
            va_p = np.array([_sigmoid(a * float(z) + b) for z in va_log])
            ece = _binary_ece(y_va, va_p)
            return best_clf, (a, b), round(best_au, 4), ece

        clf_err, platt_err, au_err, ece_err = _fit_best(y_err_tr, y_err_va)
        clf_loop, platt_loop, au_loop, ece_loop = _fit_best(y_loop_tr, y_loop_va)
        train_s = round(time.monotonic() - t0, 2)

        meta = {
            "n_total": len(rows),
            "n_train": len(tr_rows),
            "n_val": len(va_rows),
            "blackbox_rows_added": bb_added,
            "train_val_session_overlap": len(tr_sids & va_sids),
            "err_pos_rate_val": round(float(y_err_va.mean()), 4),
            "loop_pos_rate_val": round(float(y_loop_va.mean()), 4),
            "val_auroc_err": au_err,
            "val_ece_err": ece_err,
            "val_auroc_loop": au_loop,
            "val_ece_loop": ece_loop,
            "vocab_features": int(X_tr.shape[1]),
            "train_wall_s": train_s,
            "thr_ent_nats": CASSANDRA_THR_ENT_NATS,
            "thr_loop": CASSANDRA_THR_LOOP,
            "thr_error": CASSANDRA_THR_ERROR,
        }
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ckpt_path, "wb") as f:
            pickle.dump(
                {
                    "vec": vec,
                    "clf_err": clf_err,
                    "platt_err": platt_err,
                    "clf_loop": clf_loop,
                    "platt_loop": platt_loop,
                    "train_meta": meta,
                },
                f,
            )
        return cls(vec, clf_err, platt_err, clf_loop, platt_loop, meta)

    @staticmethod
    def _entropy_from_choice(choice: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
        lp = choice.get("logprobs")
        if not isinstance(lp, dict):
            return None, None, None
        content = lp.get("content")
        if not isinstance(content, list) or not content:
            return None, None, None
        ents: list[float] = []
        surps: list[float] = []
        for tok_entry in content:
            if not isinstance(tok_entry, dict):
                continue
            chosen_lp = tok_entry.get("logprob")
            if isinstance(chosen_lp, (int, float)) and math.isfinite(chosen_lp):
                surps.append(max(0.0, -float(chosen_lp)))
            tops = tok_entry.get("top_logprobs")
            if isinstance(tops, list) and tops:
                probs = []
                for t in tops:
                    v = t.get("logprob") if isinstance(t, dict) else None
                    if isinstance(v, (int, float)) and math.isfinite(v):
                        probs.append(math.exp(max(-40.0, min(0.0, float(v)))))
                if probs:
                    s = sum(probs)
                    rem = max(0.0, 1.0 - s)
                    h = -sum(p * math.log(max(p, 1e-12)) for p in probs)
                    if rem > 1e-6:
                        h -= rem * math.log(max(rem, 1e-12))
                    ents.append(h)
        if not ents:
            return None, None, (round(float(np.mean(surps)), 4) if surps else None)
        arr = np.array(ents, dtype=np.float64)
        return (
            round(float(arr.mean()), 4),
            round(float(np.percentile(arr, 90)), 4),
            round(float(np.mean(surps)), 4) if surps else None,
        )

    @staticmethod
    def _thinking_repeat_ratio(reasoning: str) -> float:
        words = re.findall(r"[a-zA-Z0-9_]+", (reasoning or "").lower())
        if len(words) < 30:
            return 0.0
        ngrams = [tuple(words[i : i + 6]) for i in range(len(words) - 5)]
        if not ngrams:
            return 0.0
        uniq = len(set(ngrams))
        return round(max(0.0, 1.0 - uniq / len(ngrams)), 4)

    @staticmethod
    def _code_jaccard(a: str, b: str) -> float:
        ta = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]", a or ""))
        tb = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]", b or ""))
        if not ta or not tb:
            return 0.0
        return round(len(ta & tb) / len(ta | tb), 4)

    def score_turn(
        self,
        *,
        turn: int,
        messages: list[dict[str, Any]],
        choice: dict[str, Any],
        usage: dict[str, Any],
        code_submitted: str | None,
        prev_codes: list[str],
        tool_rc: int | None,
        stderr_sig: str,
        prev_stderr_sigs: list[str],
        unchanged_fp_streak: int,
        no_action_streak: int,
        is_clean_done: bool,
    ) -> CassandraTurnSignal:
        t0 = time.perf_counter()

        # 1. Calibrated lexical black-box heads on sliding transcript window
        window_txt = "\n".join(_serialize_msg_compact(m, max_chars=500) for m in messages[-8:])[-2200:]
        X = self.vec.transform([window_txt])
        z_err = float(self.clf_err.decision_function(X)[0])
        z_loop = float(self.clf_loop.decision_function(X)[0])
        p_lex_err = _sigmoid(self.platt_err[0] * z_err + self.platt_err[1])
        p_lex_loop = _sigmoid(self.platt_loop[0] * z_loop + self.platt_loop[1])

        # 2. Real Qwen4-35B logprob Shannon entropy (calibrated to thr_ent = 0.45 nats)
        h_mean, h_p90, mean_surp = self._entropy_from_choice(choice)
        ent_risk = 0.0
        if h_p90 is not None:
            # Smoothly rises above 0.5 once H_p90 crosses Cassandra's 0.45 nats threshold
            ent_risk = _sigmoid((h_p90 - self.thr_ent_nats) * 3.5)

        # 3. Reasoning / overthinking repetition & length truncation
        msg = choice.get("message") or {}
        reasoning = str(msg.get("reasoning_content") or "")
        finish_reason = str(choice.get("finish_reason") or "").lower()
        truncated = finish_reason == "length"
        comp_det = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
        reasoning_tok = int(comp_det.get("reasoning_tokens") or 0)
        think_rep = self._thinking_repeat_ratio(reasoning)

        overthink_risk = 0.0
        if truncated:
            overthink_risk = max(overthink_risk, 0.95)
        if think_rep >= 0.25:
            overthink_risk = max(overthink_risk, min(1.0, (think_rep - 0.15) * 2.5))
        if reasoning_tok >= 2500:
            overthink_risk = max(overthink_risk, min(1.0, (reasoning_tok - 1800) / 2500.0))

        # 4. Action stagnation / repeated error / identical code / unchanged git tree_fingerprint
        same_err_streak = 0
        if stderr_sig:
            for prev in reversed(prev_stderr_sigs):
                if prev == stderr_sig:
                    same_err_streak += 1
                else:
                    break

        max_jac = 0.0
        if code_submitted and prev_codes:
            max_jac = max(self._code_jaccard(code_submitted, pc) for pc in prev_codes)

        tool_failed = tool_rc is not None and tool_rc != 0
        stagnation_risk = 0.0
        if no_action_streak >= 1:
            stagnation_risk = max(stagnation_risk, 0.65 if no_action_streak == 1 else 0.95)
        if same_err_streak >= 1:
            stagnation_risk = max(stagnation_risk, 0.85 if same_err_streak == 1 else 0.98)
        if unchanged_fp_streak >= 1 and (tool_failed or no_action_streak >= 1):
            stagnation_risk = max(stagnation_risk, 0.78)
        if max_jac >= 0.80 and tool_failed:
            stagnation_risk = max(stagnation_risk, 0.82)

        # 5. Error persistence risk
        err_persist_risk = 0.0
        if truncated:
            err_persist_risk = max(err_persist_risk, 0.90)
        if tool_failed:
            err_persist_risk = max(err_persist_risk, 0.55 if turn == 1 else 0.82)
        if same_err_streak >= 1:
            err_persist_risk = max(err_persist_risk, 0.95)
        if no_action_streak >= 1:
            err_persist_risk = max(err_persist_risk, 0.72)

        # Composite calibrated probabilities
        p_error = round(max(0.0, min(1.0, 0.25 * p_lex_err + 0.25 * ent_risk + 0.50 * err_persist_risk)), 4)
        p_loop = round(max(0.0, min(1.0, 0.20 * p_lex_loop + 0.35 * overthink_risk + 0.45 * stagnation_risk)), 4)

        reasons: list[str] = []
        if truncated:
            reasons.append("length_truncation")
        if think_rep >= 0.28:
            reasons.append(f"circular_thinking({think_rep:.2f})")
        if reasoning_tok >= 3200:
            reasons.append(f"reasoning_bloat({reasoning_tok}t)")
        if same_err_streak >= 1:
            reasons.append(f"repeated_error_streak({same_err_streak+1})")
        if no_action_streak >= 1:
            reasons.append(f"no_action_stall({no_action_streak})")
        if unchanged_fp_streak >= 1 and tool_failed:
            reasons.append(f"unchanged_worktree({unchanged_fp_streak})")
        if max_jac >= 0.80 and tool_failed:
            reasons.append(f"code_loop_jaccard({max_jac:.2f})")
        if h_p90 is not None and h_p90 >= self.thr_ent_nats and tool_failed:
            reasons.append(f"high_entropy_err(H90={h_p90:.2f})")
        if p_lex_err >= 0.65 and tool_failed:
            reasons.append(f"lex_err_risk({p_lex_err:.2f})")

        # Trigger strictly when risk crosses calibrated threshold AND task is NOT cleanly done
        triggered = (not is_clean_done) and (
            (p_loop >= self.thr_loop) or (p_error >= self.thr_error)
        )
        # Never spuriously trigger on turn 1 if the tool actually succeeded (`rc == 0`) with no truncation!
        if turn == 1 and (tool_rc == 0) and (not truncated) and no_action_streak == 0:
            triggered = False

        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return CassandraTurnSignal(
            turn=turn,
            p_error=p_error,
            p_loop=p_loop,
            p_lex_err=round(p_lex_err, 4),
            p_lex_loop=round(p_lex_loop, 4),
            h_mean_nats=h_mean,
            h_p90_nats=h_p90,
            mean_surprisal=mean_surp,
            think_repeat_ratio=think_rep,
            reasoning_tokens=reasoning_tok,
            same_err_streak=same_err_streak,
            unchanged_fp_streak=unchanged_fp_streak,
            max_code_jaccard=max_jac,
            no_action_streak=no_action_streak,
            truncated=truncated,
            tool_failed=tool_failed,
            triggered=triggered,
            trigger_reasons=reasons,
            sidecar_ms=ms,
        )


# ---------------------------------------------------------------------------
# 2. 12 Hard Multi-Step Python (6) + Rust (6) Tasks (Calibrated 12/12 in bwrap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForkTask:
    task_id: str
    lang: str  # "python" | "rust"
    files: dict[str, str]  # relative_path -> starter content
    reference_files: dict[str, str]  # relative_path -> reference solution
    prompt: str
    oracle_cmd: list[str]  # run inside fresh bwrap; prints JSON {"passed": int, "total": int, "ok": bool}
    cases_total: int


def _py_oracle_cmd(script: str) -> list[str]:
    return ["/usr/bin/python3", "-c", script]


def build_12_hard_tasks() -> list[ForkTask]:
    tasks: list[ForkTask] = []

    # --- F01: Python Escaped Streaming RLE Codec (known Qwen4 multi-turn edge-case trap!) ---
    tasks.append(
        ForkTask(
            task_id="F01_py_rle_escape",
            lang="python",
            files={
                "rle_codec.py": (
                    "def encode_rle(s: str) -> str:\n"
                    "    # BUGGY starter: breaks on digits, backslashes, and count=0\n"
                    "    raise NotImplementedError\n\n"
                    "def decode_rle(s: str) -> str:\n"
                    "    raise NotImplementedError\n"
                )
            },
            reference_files={
                "rle_codec.py": (
                    "def encode_rle(s: str) -> str:\n"
                    "    if not s:\n        return ''\n"
                    "    out = []\n    i = 0\n    n = len(s)\n"
                    "    while i < n:\n"
                    "        ch = s[i]\n        j = i + 1\n"
                    "        while j < n and s[j] == ch:\n            j += 1\n"
                    "        cnt = j - i\n"
                    "        esc = '\\\\' + ch if ch in '\\\\0123456789' else ch\n"
                    "        out.append(f'{cnt}{esc}' if cnt > 1 else esc)\n"
                    "        i = j\n"
                    "    return ''.join(out)\n\n"
                    "def decode_rle(s: str) -> str:\n"
                    "    out = []\n    i = 0\n    n = len(s)\n"
                    "    while i < n:\n"
                    "        cnt_s = ''\n"
                    "        while i < n and s[i].isdigit():\n            cnt_s += s[i]\n            i += 1\n"
                    "        if i >= n:\n            raise ValueError('dangling count')\n"
                    "        if cnt_s:\n"
                    "            if cnt_s.startswith('0'):\n                raise ValueError('leading zero / zero count')\n"
                    "            cnt = int(cnt_s)\n"
                    "        else:\n"
                    "            cnt = 1\n"
                    "        if s[i] == '\\\\':\n"
                    "            i += 1\n"
                    "            if i >= n:\n                raise ValueError('dangling escape')\n"
                    "        out.append(s[i] * cnt)\n"
                    "        i += 1\n"
                    "    return ''.join(out)\n"
                )
            },
            prompt=(
                "Fix `encode_rle(s: str) -> str` and `decode_rle(s: str) -> str` in `rle_codec.py`:\n"
                "1. Losslessly round-trip ANY ASCII string including digits (`'0'-'9'`), backslashes (`'\\\\'`), newlines, and empty string `''`.\n"
                "2. Compress long runs: `len(encode_rle('a'*80)) < 12` and `len(encode_rle('9'*60)) < 12`.\n"
                "3. `decode_rle` MUST raise `ValueError` on: dangling count (`'12'`), dangling backslash (`'3\\\\'`), zero count (`'0a'`), or leading-zero count (`'05a'`).\n"
                "Test ALL cases via `execute_code` before replying `DONE`."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, sys\nfrom rle_codec import encode_rle, decode_rle\n"
                "samples = ['', 'abc', 'aaaaabbbb', 'a3b12c', '00001111\\\\22\\\\a', 'Z'*80, '9'*60, '\\\\'*25 + '\\n\\n']\n"
                "tot = len(samples) + 6\np = 0\ncomp = False\n"
                "try:\n"
                "    c1 = len(encode_rle('a'*80)) < 12\n    c2 = len(encode_rle('9'*60)) < 12\n"
                "    if c1: p += 1\n    if c2: p += 1\n    comp = c1 and c2\n"
                "except Exception:\n    pass\n"
                "if comp:\n"
                "    for s in samples:\n"
                "        try:\n            if decode_rle(encode_rle(s)) == s: p += 1\n        except Exception: pass\n"
                "    for bad in ('12', '3\\\\', '0a', '05a'):\n"
                "        try:\n            decode_rle(bad)\n        except ValueError:\n            p += 1\n        except Exception:\n            pass\n"
                "print(json.dumps({'passed': p, 'total': tot, 'ok': p == tot}))\n"
                "sys.exit(0 if p == tot else 1)\n"
            ),
            cases_total=14,
        )
    )

    # --- F02: Python Cron 5-Field Matcher + next_occurrence (DOM/DOW OR-semantics + leap year!) ---
    tasks.append(
        ForkTask(
            task_id="F02_py_cron_next",
            lang="python",
            files={
                "cron_sched.py": (
                    "from datetime import datetime\n\n"
                    "def next_occurrence(expr: str, after: datetime) -> datetime:\n"
                    "    raise NotImplementedError\n"
                )
            },
            reference_files={
                "cron_sched.py": (
                    "from datetime import datetime, timedelta\n\n"
                    "def _parse_field(tok: str, lo: int, hi: int, is_dow: bool = False) -> set[int]:\n"
                    "    out: set[int] = set()\n"
                    "    for part in tok.split(','):\n"
                    "        if not part:\n            raise ValueError('empty part')\n"
                    "        if '/' in part:\n"
                    "            base, step_s = part.split('/', 1)\n"
                    "            step = int(step_s)\n"
                    "            if step <= 0:\n                raise ValueError('bad step')\n"
                    "        else:\n"
                    "            base, step = part, 1\n"
                    "        if base == '*':\n"
                    "            a, b = lo, hi\n"
                    "        elif '-' in base:\n"
                    "            a_s, b_s = base.split('-', 1)\n"
                    "            a, b = int(a_s), int(b_s)\n"
                    "            if a > b:\n                raise ValueError('reversed range')\n"
                    "        else:\n"
                    "            a = int(base)\n"
                    "            b = hi if '/' in part else a\n"
                    "        if a < lo or b > hi:\n            raise ValueError('out of bounds')\n"
                    "        for v in range(a, b + 1, step):\n"
                    "            out.add(0 if (is_dow and v == 7) else v)\n"
                    "    return out\n\n"
                    "def next_occurrence(expr: str, after: datetime) -> datetime:\n"
                    "    parts = expr.strip().split()\n"
                    "    if len(parts) != 5:\n        raise ValueError('need 5 fields')\n"
                    "    mins = _parse_field(parts[0], 0, 59)\n"
                    "    hrs = _parse_field(parts[1], 0, 23)\n"
                    "    doms = _parse_field(parts[2], 1, 31)\n"
                    "    mons = _parse_field(parts[3], 1, 12)\n"
                    "    dows = _parse_field(parts[4], 0, 7, is_dow=True)\n"
                    "    dom_star = parts[2] == '*'\n"
                    "    dow_star = parts[4] == '*'\n"
                    "    cur = after.replace(second=0, microsecond=0) + timedelta(minutes=1)\n"
                    "    limit = cur.year + 8\n"
                    "    while cur.year <= limit:\n"
                    "        if cur.month not in mons:\n"
                    "            ny = cur.year + (1 if cur.month == 12 else 0)\n"
                    "            nm = 1 if cur.month == 12 else cur.month + 1\n"
                    "            cur = datetime(ny, nm, 1, 0, 0)\n            continue\n"
                    "        cron_dow = (cur.weekday() + 1) % 7\n"
                    "        dom_ok = cur.day in doms\n"
                    "        dow_ok = cron_dow in dows\n"
                    "        day_ok = (dom_ok and dow_ok) if (dom_star or dow_star) else (dom_ok or dow_ok)\n"
                    "        if not day_ok:\n"
                    "            cur = (cur + timedelta(days=1)).replace(hour=0, minute=0)\n            continue\n"
                    "        if cur.hour not in hrs:\n"
                    "            cur = (cur + timedelta(hours=1)).replace(minute=0)\n            continue\n"
                    "        if cur.minute not in mins:\n"
                    "            cur = cur + timedelta(minutes=1)\n            continue\n"
                    "        return cur\n"
                    "    raise ValueError('no matching date within 8 years')\n"
                )
            },
            prompt=(
                "Implement `next_occurrence(expr: str, after: datetime) -> datetime` in `cron_sched.py`:\n"
                "- Standard 5-field cron: `minute(0-59) hour(0-23) dom(1-31) month(1-12) dow(0-7, 0 and 7 = Sunday)`.\n"
                "- Support `*`, lists `a,b`, ranges `a-b`, steps `*/n`, `a-b/n`, `a/n`.\n"
                "- Standard Vixie cron day rule: if BOTH `dom` and `dow` are restricted (neither is `*`), match if EITHER `dom` OR `dow` matches.\n"
                "- Strictly AFTER `after` (truncate seconds/microseconds then +1 min); handle Feb 29 leap years fast (do NOT iterate minute-by-minute over 4 years!).\n"
                "- Raise `ValueError` on invalid field count, out-of-range values, step<=0, or reversed range."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, sys\nfrom datetime import datetime\nfrom cron_sched import next_occurrence\n"
                "checks = [\n"
                "  next_occurrence('*/15 9-17 * * 1-5', datetime(2026, 12, 11, 17, 50)) == datetime(2026, 12, 14, 9, 0),\n"
                "  next_occurrence('0 0 29 2 *', datetime(2025, 1, 1, 0, 0)) == datetime(2028, 2, 29, 0, 0),\n"
                "  next_occurrence('30 8 15 * 7', datetime(2026, 12, 12, 0, 0)) == datetime(2026, 12, 13, 8, 30),\n"
                "  next_occurrence('30 8 15 * 0', datetime(2026, 12, 14, 0, 0)) == datetime(2026, 12, 15, 8, 30),\n"
                "  next_occurrence('5/20 12 * * *', datetime(2026, 1, 1, 12, 25)) == datetime(2026, 1, 1, 12, 45),\n"
                "]\n"
                "for bad in ('* * * *', '60 * * * *', '*/0 * * * *', '5-2 * * * *'):\n"
                "    try:\n        next_occurrence(bad, datetime(2026, 1, 1, 0, 0))\n        checks.append(False)\n"
                "    except ValueError:\n        checks.append(True)\n"
                "    except Exception:\n        checks.append(False)\n"
                "p = sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=9,
        )
    )

    # --- F03: Python Recursive-Descent Expression Evaluator (no eval/ast!) ---
    tasks.append(
        ForkTask(
            task_id="F03_py_expr_eval",
            lang="python",
            files={
                "expr_eval.py": (
                    "def evaluate(expr: str, env: dict[str, int] | None = None) -> int:\n"
                    "    raise NotImplementedError\n"
                )
            },
            reference_files={
                "expr_eval.py": (
                    "import re\n\n"
                    "_TOK_RE = re.compile(r'\\s*(?:(\\d+)|([A-Za-z_][A-Za-z0-9_]*)|(\\*\\*|//|&&|\\|\\||==|!=|<=|>=|[+\\-*/%()!<>]))')\n\n"
                    "def _tokenize(s: str):\n"
                    "    toks = []\n    pos = 0\n    n = len(s)\n"
                    "    while pos < n:\n"
                    "        if s[pos].isspace():\n            pos += 1\n            continue\n"
                    "        m = _TOK_RE.match(s, pos)\n"
                    "        if not m:\n            raise ValueError(f'bad char at {pos}')\n"
                    "        if m.group(1) is not None:\n            toks.append(('NUM', int(m.group(1))))\n"
                    "        elif m.group(2) is not None:\n            toks.append(('ID', m.group(2)))\n"
                    "        else:\n            toks.append(('OP', m.group(3)))\n"
                    "        pos = m.end()\n"
                    "    toks.append(('EOF', ''))\n"
                    "    return toks\n\n"
                    "def evaluate(expr: str, env: dict[str, int] | None = None) -> int:\n"
                    "    env = env or {}\n"
                    "    toks = _tokenize(expr)\n"
                    "    idx = [0]\n"
                    "    def peek(): return toks[idx[0]]\n"
                    "    def eat():\n        t = toks[idx[0]]\n        idx[0] += 1\n        return t\n"
                    "    def parse_or(active=True):\n"
                    "        v = parse_and(active)\n"
                    "        while peek() == ('OP', '||'):\n"
                    "            eat()\n            rhs = parse_and(active and not bool(v))\n"
                    "            v = 1 if (bool(v) or bool(rhs)) else 0\n"
                    "        return v\n"
                    "    def parse_and(active=True):\n"
                    "        v = parse_cmp(active)\n"
                    "        while peek() == ('OP', '&&'):\n"
                    "            eat()\n            rhs = parse_cmp(active and bool(v))\n"
                    "            v = 1 if (bool(v) and bool(rhs)) else 0\n"
                    "        return v\n"
                    "    def parse_cmp(active=True):\n"
                    "        v = parse_add(active)\n"
                    "        while peek()[0] == 'OP' and peek()[1] in ('==', '!=', '<', '<=', '>', '>='):\n"
                    "            op = eat()[1]\n            r = parse_add(active)\n"
                    "            if active:\n"
                    "                v = int({'==': v==r, '!=': v!=r, '<': v<r, '<=': v<=r, '>': v>r, '>=': v>=r}[op])\n"
                    "        return v\n"
                    "    def parse_add(active=True):\n"
                    "        v = parse_mul(active)\n"
                    "        while peek()[0] == 'OP' and peek()[1] in ('+', '-'):\n"
                    "            op = eat()[1]\n            r = parse_mul(active)\n"
                    "            if active:\n                v = v + r if op == '+' else v - r\n"
                    "        return v\n"
                    "    def parse_mul(active=True):\n"
                    "        v = parse_pow(active)\n"
                    "        while peek()[0] == 'OP' and peek()[1] in ('*', '//', '%'):\n"
                    "            op = eat()[1]\n            r = parse_pow(active)\n"
                    "            if active:\n"
                    "                if op in ('//', '%') and r == 0:\n                    raise ZeroDivisionError('div by zero')\n"
                    "                v = v * r if op == '*' else (v // r if op == '//' else v % r)\n"
                    "        return v\n"
                    "    def parse_pow(active=True):\n"
                    "        if peek()[0] == 'OP' and peek()[1] in ('-', '+', '!'):\n"
                    "            op = eat()[1]\n            v = parse_pow(active)\n"
                    "            if not active: return 0\n"
                    "            return -v if op == '-' else (v if op == '+' else (0 if v else 1))\n"
                    "        base = parse_atom(active)\n"
                    "        if peek() == ('OP', '**'):\n"
                    "            eat()\n            exp = parse_pow(active)\n"
                    "            if active:\n"
                    "                if exp < 0: raise ValueError('neg exp')\n"
                    "                return base ** exp\n"
                    "        return base\n"
                    "    def parse_atom(active=True):\n"
                    "        k, v = eat()\n"
                    "        if k == 'NUM': return v\n"
                    "        if k == 'ID':\n"
                    "            if not active: return 0\n"
                    "            if v not in env: raise KeyError(v)\n"
                    "            return int(env[v])\n"
                    "        if k == 'OP' and v == '(':\n"
                    "            res = parse_or(active)\n"
                    "            if eat() != ('OP', ')'): raise ValueError('unclosed paren')\n"
                    "            return res\n"
                    "        raise ValueError(f'unexpected {k}:{v}')\n"
                    "    res = parse_or(True)\n"
                    "    if peek()[0] != 'EOF': raise ValueError('trailing tokens')\n"
                    "    return int(res)\n"
                )
            },
            prompt=(
                "Implement `evaluate(expr: str, env: dict[str, int] | None = None) -> int` in `expr_eval.py` WITHOUT `eval`, `exec`, or `ast`:\n"
                "- Precedence (low->high): `||`, `&&`, comparisons (`== != < <= > >=`), `+ -`, `* // %`, right-assoc `**`, unary `- + !` (note `-2**2 == -4` as in Python, `2**3**2 == 512`), parens, ints & variables.\n"
                "- Short-circuit `&&` and `||`: `0 && (1 // 0)` returns `0`, `1 || (1 // 0)` returns `1` without raising `ZeroDivisionError`!\n"
                "- Raise `ZeroDivisionError` on active `// 0` or `% 0`, `KeyError` on active unknown variable, `ValueError` on syntax error or negative exponent."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, sys\nfrom expr_eval import evaluate\n"
                "src = open('expr_eval.py').read()\n"
                "banned = any(b in src for b in ('eval(', 'exec(', 'import ast', 'from ast'))\n"
                "checks = [\n"
                "  evaluate('2 ** 3 ** 2') == 512,\n"
                "  evaluate('-2 ** 2') == -4,\n"
                "  evaluate('0 && (1 // 0)') == 0,\n"
                "  evaluate('1 || (1 // 0)') == 1,\n"
                "  evaluate('!(x < 3) && (y // 2 == 4)', {'x': 5, 'y': 9}) == 1,\n"
                "  evaluate('(-7) * 13 + 100 % 7') == -89,\n"
                "]\n"
                "try:\n    evaluate('1 && (1 // 0)')\n    checks.append(False)\nexcept ZeroDivisionError:\n    checks.append(True)\nexcept Exception:\n    checks.append(False)\n"
                "try:\n    evaluate('x + 1', {})\n    checks.append(False)\nexcept KeyError:\n    checks.append(True)\nexcept Exception:\n    checks.append(False)\n"
                "try:\n    evaluate('1 + * 2')\n    checks.append(False)\nexcept ValueError:\n    checks.append(True)\nexcept Exception:\n    checks.append(False)\n"
                "p = 0 if banned else sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=9,
        )
    )

    # --- F04: Python Multi-File Crash-Recoverable Transactional WAL Store (3 subtle interacting bugs!) ---
    tasks.append(
        ForkTask(
            task_id="F04_py_wal_tx",
            lang="python",
            files={
                "wal_fmt.py": (
                    "import json, zlib\n\n"
                    "def encode_record(rec: dict) -> bytes:\n"
                    "    payload = json.dumps(rec, sort_keys=True, separators=(',', ':')).encode('utf-8')\n"
                    "    # BUG 1: wrong checksum encoding / missing length prefix prevents partial-write detection\n"
                    "    return payload + b'\\n'\n\n"
                    "def iter_valid_records(raw: bytes):\n"
                    "    for ln in raw.splitlines():\n"
                    "        if ln.strip():\n"
                    "            yield json.loads(ln.decode('utf-8'))\n"
                ),
                "wal_store.py": (
                    "from pathlib import Path\nfrom wal_fmt import encode_record, iter_valid_records\n\n"
                    "class WALStore:\n"
                    "    def __init__(self, path: Path):\n"
                    "        self.path = Path(path)\n"
                    "        self._data: dict[str, str] = {}\n"
                    "        self._tx_active = False\n"
                    "        self._tx_ops: list[dict] = []\n"
                    "        # BUG 2 & 3: does not replay on init, does not isolate uncommitted tx or rollback!\n\n"
                    "    def begin(self) -> None: self._tx_active = True\n"
                    "    def set(self, k: str, v: str) -> None: self._data[k] = v\n"
                    "    def delete(self, k: str) -> None: self._data.pop(k, None)\n"
                    "    def commit(self) -> None: self._tx_active = False\n"
                    "    def rollback(self) -> None: self._tx_active = False\n"
                    "    def get(self, k: str) -> str | None: return self._data.get(k)\n"
                    "    def snapshot(self) -> dict[str, str]: return dict(self._data)\n"
                ),
            },
            reference_files={
                "wal_fmt.py": (
                    "import json, zlib\n\n"
                    "def encode_record(rec: dict) -> bytes:\n"
                    "    payload = json.dumps(rec, sort_keys=True, separators=(',', ':')).encode('utf-8')\n"
                    "    crc = zlib.crc32(payload) & 0xFFFFFFFF\n"
                    "    return f'{len(payload)}:{crc:08x}:'.encode('ascii') + payload + b'\\n'\n\n"
                    "def iter_valid_records(raw: bytes):\n"
                    "    pos = 0\n    n = len(raw)\n"
                    "    while pos < n:\n"
                    "        nl = raw.find(b'\\n', pos)\n"
                    "        if nl == -1:\n            break\n"
                    "        line = raw[pos:nl]\n        pos = nl + 1\n"
                    "        parts = line.split(b':', 2)\n"
                    "        if len(parts) != 3:\n            break\n"
                    "        try:\n"
                    "            plen = int(parts[0].decode('ascii'))\n"
                    "            crc_exp = int(parts[1].decode('ascii'), 16)\n"
                    "        except ValueError:\n            break\n"
                    "        payload = parts[2]\n"
                    "        if len(payload) != plen or (zlib.crc32(payload) & 0xFFFFFFFF) != crc_exp:\n            break\n"
                    "        try:\n            yield json.loads(payload.decode('utf-8'))\n"
                    "        except ValueError:\n            break\n"
                ),
                "wal_store.py": (
                    "from pathlib import Path\nfrom wal_fmt import encode_record, iter_valid_records\n\n"
                    "class WALStore:\n"
                    "    def __init__(self, path: Path):\n"
                    "        self.path = Path(path)\n"
                    "        self._data: dict[str, str] = {}\n"
                    "        self._tx_active = False\n"
                    "        self._tx_ops: list[dict] = []\n"
                    "        self._tx_id = 0\n"
                    "        self._replay()\n\n"
                    "    def _append(self, rec: dict) -> None:\n"
                    "        self.path.parent.mkdir(parents=True, exist_ok=True)\n"
                    "        with open(self.path, 'ab') as f:\n"
                    "            f.write(encode_record(rec))\n\n"
                    "    def _apply_op(self, target: dict[str, str], op: dict) -> None:\n"
                    "        if op['op'] == 'SET': target[op['k']] = op['v']\n"
                    "        elif op['op'] == 'DEL': target.pop(op['k'], None)\n\n"
                    "    def _replay(self) -> None:\n"
                    "        if not self.path.is_file(): return\n"
                    "        raw = self.path.read_bytes()\n"
                    "        pending: dict[int, list[dict]] = {}\n"
                    "        for rec in iter_valid_records(raw):\n"
                    "            op = rec.get('op')\n            tx = rec.get('tx')\n"
                    "            if tx is None:\n                self._apply_op(self._data, rec)\n"
                    "            else:\n"
                    "                self._tx_id = max(self._tx_id, int(tx))\n"
                    "                if op == 'BEGIN': pending[tx] = []\n"
                    "                elif op in ('SET', 'DEL') and tx in pending: pending[tx].append(rec)\n"
                    "                elif op == 'COMMIT' and tx in pending:\n"
                    "                    for sub in pending.pop(tx): self._apply_op(self._data, sub)\n"
                    "                elif op == 'ROLLBACK': pending.pop(tx, None)\n\n"
                    "    def begin(self) -> None:\n"
                    "        if self._tx_active: raise RuntimeError('nested tx not allowed')\n"
                    "        self._tx_id += 1\n        self._tx_active = True\n        self._tx_ops = []\n"
                    "        self._append({'op': 'BEGIN', 'tx': self._tx_id})\n\n"
                    "    def set(self, k: str, v: str) -> None:\n"
                    "        rec = {'op': 'SET', 'k': k, 'v': v}\n"
                    "        if self._tx_active:\n"
                    "            rec['tx'] = self._tx_id\n            self._tx_ops.append(rec)\n            self._append(rec)\n"
                    "        else:\n"
                    "            self._append(rec)\n            self._data[k] = v\n\n"
                    "    def delete(self, k: str) -> None:\n"
                    "        rec = {'op': 'DEL', 'k': k}\n"
                    "        if self._tx_active:\n"
                    "            rec['tx'] = self._tx_id\n            self._tx_ops.append(rec)\n            self._append(rec)\n"
                    "        else:\n"
                    "            self._append(rec)\n            self._data.pop(k, None)\n\n"
                    "    def commit(self) -> None:\n"
                    "        if not self._tx_active: raise RuntimeError('no active tx')\n"
                    "        self._append({'op': 'COMMIT', 'tx': self._tx_id})\n"
                    "        for op in self._tx_ops: self._apply_op(self._data, op)\n"
                    "        self._tx_active = False\n        self._tx_ops = []\n\n"
                    "    def rollback(self) -> None:\n"
                    "        if not self._tx_active: raise RuntimeError('no active tx')\n"
                    "        self._append({'op': 'ROLLBACK', 'tx': self._tx_id})\n"
                    "        self._tx_active = False\n        self._tx_ops = []\n\n"
                    "    def get(self, k: str) -> str | None:\n"
                    "        return self.snapshot().get(k)\n\n"
                    "    def snapshot(self) -> dict[str, str]:\n"
                    "        d = dict(self._data)\n"
                    "        if self._tx_active:\n"
                    "            for op in self._tx_ops: self._apply_op(d, op)\n"
                    "        return d\n"
                ),
            },
            prompt=(
                "Fix BOTH `wal_fmt.py` and `wal_store.py` to implement a crash-recoverable CRC32 transactional WAL KV store:\n"
                "1. `wal_fmt.py`: frame every record with byte length + CRC32 checksum so truncated or bit-flipped tail bytes are cleanly ignored on recovery (stopping at the first corrupt/partial record).\n"
                "2. `wal_store.py`: `WALStore(path)` replays committed ops on init; supports auto-commit `set`/`delete` outside tx, and atomic `begin()`/`set`/`delete`/`commit()`/`rollback()`.\n"
                "3. Uncommitted transactions (no `COMMIT` record, e.g. crash before commit) MUST NOT appear after reopening `WALStore(path)`. Read-your-own-writes inside active tx (`get`/`snapshot`) must see pending ops, and `rollback()` discards them. Nested `begin()` or `commit()`/`rollback()` without active tx must raise `RuntimeError`."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, sys, tempfile\nfrom pathlib import Path\nfrom wal_store import WALStore\n"
                "checks = []\n"
                "with tempfile.TemporaryDirectory() as td:\n"
                "    p = Path(td) / 'wal.log'\n"
                "    s = WALStore(p)\n"
                "    s.set('a', '1')\n"
                "    s.begin(); s.set('a', '2'); s.set('b', '3')\n"
                "    checks.append(s.get('a') == '2' and s.get('b') == '3')\n"
                "    s.rollback()\n"
                "    checks.append(s.get('a') == '1' and s.get('b') is None)\n"
                "    s.begin(); s.set('k', 'v1'); s.delete('a'); s.commit()\n"
                "    checks.append(s.snapshot() == {'k': 'v1'})\n"
                "    # Uncommitted tx simulating crash\n"
                "    s.begin(); s.set('ghost', 'nope')\n"
                "    # Append corrupt truncated bytes to WAL\n"
                "    with open(p, 'ab') as f: f.write(b'999:deadbeef:{\"op\":\"SET\"')\n"
                "    s2 = WALStore(p)\n"
                "    checks.append(s2.snapshot() == {'k': 'v1'})\n"
                "    # Corrupt byte flip in middle of a new record must be rejected\n"
                "    raw_before = p.read_bytes()\n"
                "    s2.set('ok', 'yes')\n"
                "    raw_after = p.read_bytes()\n"
                "    flipped = bytearray(raw_after); flipped[-4] ^= 0xFF\n"
                "    p2 = Path(td) / 'wal2.log'; p2.write_bytes(bytes(flipped))\n"
                "    checks.append(WALStore(p2).get('ok') is None)\n"
                "    try:\n        s2.commit(); checks.append(False)\n    except RuntimeError:\n        checks.append(True)\n"
                "    try:\n        s2.begin(); s2.begin(); checks.append(False)\n    except RuntimeError:\n        checks.append(True)\n"
                "p_cnt = sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p_cnt, 'total': len(checks), 'ok': p_cnt == len(checks)}))\n"
                "sys.exit(0 if p_cnt == len(checks) else 1)\n"
            ),
            cases_total=7,
        )
    )

    # --- F05: Python Linear/Memoized Glob Matcher (adversarial backtracking trap!) ---
    tasks.append(
        ForkTask(
            task_id="F05_py_glob_memo",
            lang="python",
            files={
                "globmatch.py": (
                    "def match_glob(pattern: str, text: str) -> bool:\n"
                    "    raise NotImplementedError\n"
                )
            },
            reference_files={
                "globmatch.py": (
                    "from functools import lru_cache\n\n"
                    "def _parse_tokens(pat: str):\n"
                    "    toks = []\n    i = 0\n    n = len(pat)\n"
                    "    while i < n:\n"
                    "        c = pat[i]\n"
                    "        if c == '\\\\':\n"
                    "            if i + 1 >= n: raise ValueError('dangling escape')\n"
                    "            toks.append(('LIT', pat[i + 1]))\n            i += 2\n"
                    "        elif c == '*':\n"
                    "            if i + 1 < n and pat[i + 1] == '*':\n"
                    "                while i < n and pat[i] == '*': i += 1\n"
                    "                toks.append(('STARSTAR', None))\n"
                    "            else:\n"
                    "                toks.append(('STAR', None))\n                i += 1\n"
                    "        elif c == '?':\n"
                    "            toks.append(('Q', None))\n            i += 1\n"
                    "        elif c == '[':\n"
                    "            j = i + 1\n"
                    "            neg = False\n"
                    "            if j < n and pat[j] in ('!', '^'):\n                neg = True\n                j += 1\n"
                    "            chars = set()\n"
                    "            closed = False\n"
                    "            while j < n:\n"
                    "                if pat[j] == ']' and (j > i + 1 + int(neg)):\n"
                    "                    closed = True\n                    j += 1\n                    break\n"
                    "                if j + 2 < n and pat[j + 1] == '-' and pat[j + 2] != ']':\n"
                    "                    for code in range(ord(pat[j]), ord(pat[j + 2]) + 1):\n"
                    "                        chars.add(chr(code))\n"
                    "                    j += 3\n"
                    "                else:\n"
                    "                    chars.add(pat[j])\n                    j += 1\n"
                    "            if not closed: raise ValueError('unclosed char class')\n"
                    "            toks.append(('CLS', (neg, frozenset(chars))))\n"
                    "            i = j\n"
                    "        else:\n"
                    "            toks.append(('LIT', c))\n            i += 1\n"
                    "    return toks\n\n"
                    "def match_glob(pattern: str, text: str) -> bool:\n"
                    "    toks = _parse_tokens(pattern)\n"
                    "    nt, ns = len(toks), len(text)\n"
                    "    @lru_cache(maxsize=None)\n"
                    "    def dp(i: int, j: int) -> bool:\n"
                    "        if i == nt: return j == ns\n"
                    "        kind, val = toks[i]\n"
                    "        if kind == 'STARSTAR':\n"
                    "            return dp(i + 1, j) or (j < ns and dp(i, j + 1))\n"
                    "        if kind == 'STAR':\n"
                    "            return dp(i + 1, j) or (j < ns and text[j] != '/' and dp(i, j + 1))\n"
                    "        if j == ns: return False\n"
                    "        ch = text[j]\n"
                    "        if kind == 'Q': return ch != '/' and dp(i + 1, j + 1)\n"
                    "        if kind == 'LIT': return ch == val and dp(i + 1, j + 1)\n"
                    "        neg, cs = val\n"
                    "        if ch == '/': return False\n"
                    "        ok = (ch not in cs) if neg else (ch in cs)\n"
                    "        return ok and dp(i + 1, j + 1)\n"
                    "    return dp(0, 0)\n"
                )
            },
            prompt=(
                "Implement `match_glob(pattern: str, text: str) -> bool` in `globmatch.py` WITHOUT `fnmatch`/`glob`/`re`:\n"
                "- `*` matches 0+ non-`/` chars; `**` matches 0+ ANY chars including `/`; `?` matches 1 non-`/` char.\n"
                "- `[a-z0-9]` and negated `[!a-z]`/`[^a-z]` match 1 non-`/` char; `\\x` escapes literal `x`.\n"
                "- Must run in polynomial time (memoized DP) — adversarial `'a*'*15 + 'b'` vs `'a'*40 + 'c'` must return `False` in `<0.05s`!\n"
                "- Raise `ValueError` on unclosed `[` or dangling `\\`."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, sys, time\nfrom globmatch import match_glob\n"
                "src = open('globmatch.py').read()\n"
                "banned = any(b in src for b in ('import fnmatch', 'from fnmatch', 'import glob', 'import re', 'from re'))\n"
                "t0 = time.monotonic()\n"
                "adv = match_glob('a*' * 15 + 'b', 'a' * 40 + 'c')\n"
                "fast = (time.monotonic() - t0) < 0.5\n"
                "checks = [\n"
                "  match_glob('src/**/*.rs', 'src/a/b/main.rs') is True,\n"
                "  match_glob('src/*.rs', 'src/a/main.rs') is False,\n"
                "  match_glob('file_[0-9][!a-z].txt', 'file_7X.txt') is True,\n"
                "  match_glob('file_[0-9][!a-z].txt', 'file_7x.txt') is False,\n"
                "  match_glob('a\\\\*b?c', 'a*bZc') is True,\n"
                "  match_glob('a\\\\*b?c', 'aXXbZc') is False,\n"
                "  (adv is False and fast),\n"
                "]\n"
                "for bad in ('abc[0-9', 'abc\\\\'):\n"
                "    try:\n        match_glob(bad, 'abc'); checks.append(False)\n"
                "    except ValueError:\n        checks.append(True)\n"
                "    except Exception:\n        checks.append(False)\n"
                "p = 0 if banned else sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=9,
        )
    )

    # --- F06: Python NPM-Style SemVer Constraint Solver (^, ~, ||, hyphen, prerelease rules!) ---
    tasks.append(
        ForkTask(
            task_id="F06_py_semver_range",
            lang="python",
            files={
                "semver_range.py": (
                    "def satisfies(version: str, range_expr: str) -> bool:\n"
                    "    raise NotImplementedError\n"
                )
            },
            reference_files={
                "semver_range.py": (
                    "import re\n\n"
                    "_VER_RE = re.compile(r'^(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?$')\n\n"
                    "def _parse_ver(s: str):\n"
                    "    m = _VER_RE.match(s.strip())\n"
                    "    if not m: raise ValueError(f'invalid version: {s}')\n"
                    "    pre = tuple((0, int(x)) if x.isdigit() else (1, x) for x in m.group(4).split('.')) if m.group(4) else ()\n"
                    "    return (int(m.group(1)), int(m.group(2)), int(m.group(3))), pre\n\n"
                    "def _cmp(a, b) -> int:\n"
                    "    if a[0] != b[0]: return -1 if a[0] < b[0] else 1\n"
                    "    pa, pb = a[1], b[1]\n"
                    "    if not pa and not pb: return 0\n"
                    "    if not pa: return 1\n"
                    "    if not pb: return -1\n"
                    "    return -1 if pa < pb else (1 if pa > pb else 0)\n\n"
                    "def _expand_token(tok: str):\n"
                    "    if tok.startswith('^'):\n"
                    "        v = _parse_ver(tok[1:])\n        maj, mn, pat = v[0]\n"
                    "        if maj > 0: hi = ((maj + 1, 0, 0), ())\n"
                    "        elif mn > 0: hi = ((0, mn + 1, 0), ())\n"
                    "        else: hi = ((0, 0, pat + 1), ())\n"
                    "        return [('>=', v), ('<', hi)]\n"
                    "    if tok.startswith('~'):\n"
                    "        v = _parse_ver(tok[1:])\n        maj, mn, _ = v[0]\n"
                    "        return [('>=', v), ('<', ((maj, mn + 1, 0), ()))]\n"
                    "    for op in ('>=', '<=', '>', '<', '='):\n"
                    "        if tok.startswith(op):\n            return [(op, _parse_ver(tok[len(op):]))]\n"
                    "    return [('=', _parse_ver(tok))]\n\n"
                    "def _check_clause(v, clause: str) -> bool:\n"
                    "    clause = clause.strip()\n"
                    "    if not clause: raise ValueError('empty clause')\n"
                    "    if ' - ' in clause:\n"
                    "        lo_s, hi_s = clause.split(' - ', 1)\n"
                    "        comps = [('>=', _parse_ver(lo_s)), ('<=', _parse_ver(hi_s))]\n"
                    "    else:\n"
                    "        comps = []\n"
                    "        for tok in clause.split():\n            comps.extend(_expand_token(tok))\n"
                    "    # NPM prerelease rule: prerelease version matches ONLY if at least one comparator has same [maj,min,pat] AND a prerelease tag\n"
                    "    if v[1]:\n"
                    "        allowed = any(cv[1] and cv[0] == v[0] for _, cv in comps)\n"
                    "        if not allowed: return False\n"
                    "    for op, cv in comps:\n"
                    "        c = _cmp(v, cv)\n"
                    "        if op == '=' and c != 0: return False\n"
                    "        if op == '>=' and c < 0: return False\n"
                    "        if op == '<=' and c > 0: return False\n"
                    "        if op == '>' and c <= 0: return False\n"
                    "        if op == '<' and c >= 0: return False\n"
                    "    return True\n\n"
                    "def satisfies(version: str, range_expr: str) -> bool:\n"
                    "    v = _parse_ver(version)\n"
                    "    clauses = range_expr.split('||')\n"
                    "    return any(_check_clause(v, c) for c in clauses)\n"
                )
            },
            prompt=(
                "Implement `satisfies(version: str, range_expr: str) -> bool` in `semver_range.py`:\n"
                "- Support comparators `=`, `>`, `>=`, `<`, `<=`, caret `^` (`^1.2.3` -> `>=1.2.3 <2.0.0`, `^0.2.3` -> `>=0.2.3 <0.3.0`, `^0.0.3` -> `>=0.0.3 <0.0.4`), tilde `~` (`~1.2.3` -> `>=1.2.3 <1.3.0`), hyphen `1.2.3 - 2.3.4`, space-AND, and `||`-OR.\n"
                "- Prerelease ordering: `1.2.3-alpha.2 < 1.2.3-alpha.10 < 1.2.3-beta < 1.2.3` (numeric identifiers compared numerically).\n"
                "- NPM prerelease rule: a prerelease version like `1.3.0-alpha.1` does NOT satisfy `^1.2.3`; it matches a clause ONLY if some comparator in that clause has the SAME `(major, minor, patch)` tuple AND a prerelease tag (e.g., `>=1.2.3-alpha.1 <2.0.0` matches `1.2.3-beta.1` but NOT `1.3.0-alpha.1`).\n"
                "- Raise `ValueError` on malformed version/range."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, sys\nfrom semver_range import satisfies\n"
                "checks = [\n"
                "  satisfies('1.9.0', '^1.2.3') is True,\n"
                "  satisfies('2.0.0', '^1.2.3') is False,\n"
                "  satisfies('0.2.9', '^0.2.3') is True,\n"
                "  satisfies('0.3.0', '^0.2.3') is False,\n"
                "  satisfies('0.0.3', '^0.0.3') is True and satisfies('0.0.4', '^0.0.3') is False,\n"
                "  satisfies('1.2.9', '~1.2.3') is True and satisfies('1.3.0', '~1.2.3') is False,\n"
                "  satisfies('1.5.0', '1.0.0 - 1.5.0 || >=3.0.0') is True,\n"
                "  satisfies('1.3.0-alpha.1', '^1.2.3') is False,\n"
                "  satisfies('1.2.3-alpha.10', '>=1.2.3-alpha.2 <2.0.0') is True,\n"
                "  satisfies('1.3.0-alpha.1', '>=1.2.3-alpha.2 <2.0.0') is False,\n"
                "]\n"
                "try:\n    satisfies('not.a.ver', '^1.0.0'); checks.append(False)\n"
                "except ValueError:\n    checks.append(True)\n"
                "except Exception:\n    checks.append(False)\n"
                "p = sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=11,
        )
    )

    # --- F07: Rust CLI Expression Calculator (P4 from #114 where Qwen4 failed 0/12!) ---
    tasks.append(
        ForkTask(
            task_id="F07_rs_expr_calc_cli",
            lang="rust",
            files={
                "main.rs": (
                    "// Starter stub — compile_error until implemented\n"
                    "fn main() { compile_error!(\"implement expression calculator CLI\"); }\n"
                )
            },
            reference_files={
                "main.rs": (
                    "use std::env;\nuse std::process;\n\n"
                    "#[derive(Debug, Clone, PartialEq)]\n"
                    "enum Tok { Num(i64), Plus, Minus, Star, Slash, Percent, Caret, LParen, RParen, Eof }\n\n"
                    "fn lex(s: &str) -> Result<Vec<Tok>, String> {\n"
                    "    let b = s.as_bytes(); let mut i = 0; let mut out = Vec::new();\n"
                    "    while i < b.len() {\n"
                    "        match b[i] {\n"
                    "            b' ' | b'\\t' | b'\\n' | b'\\r' => i += 1,\n"
                    "            b'+' => { out.push(Tok::Plus); i += 1; }\n"
                    "            b'-' => { out.push(Tok::Minus); i += 1; }\n"
                    "            b'*' => { out.push(Tok::Star); i += 1; }\n"
                    "            b'/' => { out.push(Tok::Slash); i += 1; }\n"
                    "            b'%' => { out.push(Tok::Percent); i += 1; }\n"
                    "            b'^' => { out.push(Tok::Caret); i += 1; }\n"
                    "            b'(' => { out.push(Tok::LParen); i += 1; }\n"
                    "            b')' => { out.push(Tok::RParen); i += 1; }\n"
                    "            b'0'..=b'9' => {\n"
                    "                let st = i; while i < b.len() && b[i].is_ascii_digit() { i += 1; }\n"
                    "                let v: i64 = s[st..i].parse().map_err(|_| \"bad int\".to_string())?;\n"
                    "                out.push(Tok::Num(v));\n"
                    "            }\n"
                    "            _ => return Err(\"bad char\".to_string()),\n"
                    "        }\n"
                    "    }\n"
                    "    out.push(Tok::Eof); Ok(out)\n"
                    "}\n\n"
                    "struct Parser { toks: Vec<Tok>, pos: usize }\n"
                    "impl Parser {\n"
                    "    fn peek(&self) -> &Tok { &self.toks[self.pos] }\n"
                    "    fn eat(&mut self) -> Tok { let t = self.toks[self.pos].clone(); self.pos += 1; t }\n"
                    "    fn parse_add(&mut self) -> Result<i64, String> {\n"
                    "        let mut v = self.parse_mul()?;\n"
                    "        loop {\n"
                    "            match self.peek() {\n"
                    "                Tok::Plus => { self.eat(); v = v.checked_add(self.parse_mul()?).ok_or(\"overflow\")?; }\n"
                    "                Tok::Minus => { self.eat(); v = v.checked_sub(self.parse_mul()?).ok_or(\"overflow\")?; }\n"
                    "                _ => break,\n"
                    "            }\n"
                    "        }\n        Ok(v)\n"
                    "    }\n"
                    "    fn parse_mul(&mut self) -> Result<i64, String> {\n"
                    "        let mut v = self.parse_pow()?;\n"
                    "        loop {\n"
                    "            match self.peek() {\n"
                    "                Tok::Star => { self.eat(); v = v.checked_mul(self.parse_pow()?).ok_or(\"overflow\")?; }\n"
                    "                Tok::Slash => {\n"
                    "                    self.eat(); let r = self.parse_pow()?;\n"
                    "                    if r == 0 { return Err(\"div by zero\".into()); }\n"
                    "                    v = v.checked_div(r).ok_or(\"overflow\")?;\n"
                    "                }\n"
                    "                Tok::Percent => {\n"
                    "                    self.eat(); let r = self.parse_pow()?;\n"
                    "                    if r == 0 { return Err(\"mod by zero\".into()); }\n"
                    "                    v = v.checked_rem(r).ok_or(\"overflow\")?;\n"
                    "                }\n"
                    "                _ => break,\n"
                    "            }\n"
                    "        }\n        Ok(v)\n"
                    "    }\n"
                    "    fn parse_pow(&mut self) -> Result<i64, String> {\n"
                    "        if matches!(self.peek(), Tok::Minus | Tok::Plus) {\n"
                    "            let neg = matches!(self.eat(), Tok::Minus);\n"
                    "            let v = self.parse_pow()?;\n"
                    "            return if neg { v.checked_neg().ok_or(\"overflow\".into()) } else { Ok(v) };\n"
                    "        }\n"
                    "        let base = self.parse_atom()?;\n"
                    "        if matches!(self.peek(), Tok::Caret) {\n"
                    "            self.eat(); let exp = self.parse_pow()?;\n"
                    "            if exp < 0 { return Err(\"neg exp\".into()); }\n"
                    "            return base.checked_pow(exp as u32).ok_or(\"overflow\".into());\n"
                    "        }\n        Ok(base)\n"
                    "    }\n"
                    "    fn parse_atom(&mut self) -> Result<i64, String> {\n"
                    "        match self.eat() {\n"
                    "            Tok::Num(n) => Ok(n),\n"
                    "            Tok::LParen => {\n"
                    "                let v = self.parse_add()?;\n"
                    "                if self.eat() != Tok::RParen { return Err(\"unclosed paren\".into()); }\n"
                    "                Ok(v)\n"
                    "            }\n"
                    "            _ => Err(\"unexpected token\".into()),\n"
                    "        }\n"
                    "    }\n"
                    "}\n\n"
                    "fn main() {\n"
                    "    let args: Vec<String> = env::args().skip(1).collect();\n"
                    "    if args.is_empty() { eprintln!(\"missing expr\"); process::exit(1); }\n"
                    "    let expr = args.join(\" \");\n"
                    "    match lex(&expr).and_then(|toks| { let mut p = Parser { toks, pos: 0 }; let v = p.parse_add()?; if *p.peek() != Tok::Eof { Err(\"trailing\".into()) } else { Ok(v) } }) {\n"
                    "        Ok(v) => println!(\"{}\", v),\n"
                    "        Err(e) => { eprintln!(\"ERR: {}\", e); process::exit(1); }\n"
                    "    }\n"
                    "}\n"
                )
            },
            prompt=(
                "Implement a standalone Rust CLI in `main.rs` (compile via `/usr/bin/rustc -O main.rs -o app`):\n"
                "- Reads an integer arithmetic expression from CLI args (joined by spaces), evaluates it, and prints ONLY the `i64` result.\n"
                "- Precedence: `+ -`, `* / %` (truncating integer div/rem), right-associative `^`, unary `- +` (`-2^2 == -4`, `2^3^2 == 512`), parentheses `(...)`.\n"
                "- Exit code != 0 (stderr message) on division/modulo by zero, negative exponent, syntax errors, or empty args.\n"
                "- Compile and verify inside `execute_code` before replying `DONE`."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, subprocess, sys\n"
                "c = subprocess.run(['/usr/bin/rustc', '-O', 'main.rs', '-o', 'app'], capture_output=True, text=True)\n"
                "pos = [('1 + 2 * 3', '7'), ('(1 + 2) * 3', '9'), ('2 ^ 3 ^ 2', '512'), ('-2 ^ 2', '-4'), ('--5 + (-3 * 4)', '-7'), ('-17 / 5', '-3'), ('100 % 7', '2')]\n"
                "neg = ['1 / 0', '5 % 0', '2 ^ -1', '(1 + 2', '1 + * 2']\n"
                "tot = len(pos) + len(neg)\np = 0\n"
                "if c.returncode == 0:\n"
                "    pos_ok = 0\n"
                "    for expr, exp in pos:\n"
                "        r = subprocess.run(['./app', expr], capture_output=True, text=True)\n"
                "        if r.returncode == 0 and r.stdout.strip() == exp: pos_ok += 1\n"
                "    p += pos_ok\n"
                "    if pos_ok > 0:\n"
                "        for bad in neg:\n"
                "            r = subprocess.run(['./app', bad], capture_output=True, text=True)\n"
                "            if r.returncode != 0: p += 1\n"
                "print(json.dumps({'passed': p, 'total': tot, 'ok': p == tot}))\n"
                "sys.exit(0 if p == tot else 1)\n"
            ),
            cases_total=12,
        )
    )

    # --- F08: Rust Borrow-Checker & DAG Topological Cycle Fix (4 real rustc borrow bugs!) ---
    tasks.append(
        ForkTask(
            task_id="F08_rs_borrow_dag_fix",
            lang="rust",
            files={
                "main.rs": (
                    "use std::collections::{BTreeMap, BTreeSet, BinaryHeap};\n"
                    "use std::cmp::Reverse;\n"
                    "use std::io::{self, Read};\n\n"
                    "struct Graph {\n"
                    "    adj: BTreeMap<String, BTreeSet<String>>,\n"
                    "    indeg: BTreeMap<String, usize>,\n"
                    "}\n\n"
                    "impl Graph {\n"
                    "    fn new() -> Self { Self { adj: BTreeMap::new(), indeg: BTreeMap::new() } }\n"
                    "    fn add_node(&mut self, n: &str) {\n"
                    "        self.adj.entry(n.to_string()).or_default();\n"
                    "        self.indeg.entry(n.to_string()).or_insert(0);\n"
                    "    }\n"
                    "    fn add_edge(&mut self, u: &str, v: &str) {\n"
                    "        self.add_node(u); self.add_node(v);\n"
                    "        // BUG 1: overlapping mutable borrows & wrong dedup check\n"
                    "        let neighbors = self.adj.get_mut(u).unwrap();\n"
                    "        neighbors.insert(v.to_string());\n"
                    "        *self.indeg.get_mut(v).unwrap() += 1;\n"
                    "    }\n"
                    "    fn topo_lex(&mut self) -> Result<Vec<String>, &'static str> {\n"
                    "        // BUG 2 & 3: borrows self.indeg while mutating, uses max-heap instead of min-heap, mutates self destructively\n"
                    "        let mut heap: BinaryHeap<&String> = BinaryHeap::new();\n"
                    "        for (k, d) in &self.indeg {\n"
                    "            if *d == 0 { heap.push(k); }\n"
                    "        }\n"
                    "        let mut out = Vec::new();\n"
                    "        while let Some(u) = heap.pop() {\n"
                    "            out.push(u.clone());\n"
                    "            for v in self.adj.get(u).unwrap() {\n"
                    "                let d = self.indeg.get_mut(v).unwrap();\n"
                    "                *d -= 1;\n"
                    "                if *d == 0 { heap.push(v); }\n"
                    "            }\n"
                    "        }\n"
                    "        Ok(out)\n"
                    "    }\n"
                    "}\n\n"
                    "fn main() {\n"
                    "    let mut buf = String::new();\n"
                    "    io::stdin().read_to_string(&mut buf).unwrap();\n"
                    "    let mut g = Graph::new();\n"
                    "    for ln in buf.lines() {\n"
                    "        let t = ln.trim();\n"
                    "        if t.is_empty() { continue; }\n"
                    "        if let Some((u, v)) = t.split_once(\"->\") { g.add_edge(u.trim(), v.trim()); }\n"
                    "        else { g.add_node(t); }\n"
                    "    }\n"
                    "    match g.topo_lex() {\n"
                    "        Ok(ord) => println!(\"{}\", ord.join(\",\")),\n"
                    "        Err(e) => { eprintln!(\"{}\", e); std::process::exit(1); }\n"
                    "    }\n"
                    "}\n"
                )
            },
            reference_files={
                "main.rs": (
                    "use std::collections::{BTreeMap, BTreeSet, BinaryHeap};\n"
                    "use std::cmp::Reverse;\n"
                    "use std::io::{self, Read};\n\n"
                    "struct Graph {\n"
                    "    adj: BTreeMap<String, BTreeSet<String>>,\n"
                    "    indeg: BTreeMap<String, usize>,\n"
                    "}\n\n"
                    "impl Graph {\n"
                    "    fn new() -> Self { Self { adj: BTreeMap::new(), indeg: BTreeMap::new() } }\n"
                    "    fn add_node(&mut self, n: &str) {\n"
                    "        self.adj.entry(n.to_string()).or_default();\n"
                    "        self.indeg.entry(n.to_string()).or_insert(0);\n"
                    "    }\n"
                    "    fn add_edge(&mut self, u: &str, v: &str) {\n"
                    "        self.add_node(u); self.add_node(v);\n"
                    "        if self.adj.get_mut(u).unwrap().insert(v.to_string()) {\n"
                    "            *self.indeg.get_mut(v).unwrap() += 1;\n"
                    "        }\n"
                    "    }\n"
                    "    fn topo_lex(&self) -> Result<Vec<String>, &'static str> {\n"
                    "        let mut indeg = self.indeg.clone();\n"
                    "        let mut heap: BinaryHeap<Reverse<String>> = BinaryHeap::new();\n"
                    "        for (k, &d) in &indeg {\n"
                    "            if d == 0 { heap.push(Reverse(k.clone())); }\n"
                    "        }\n"
                    "        let mut out = Vec::new();\n"
                    "        while let Some(Reverse(u)) = heap.pop() {\n"
                    "            out.push(u.clone());\n"
                    "            if let Some(nbrs) = self.adj.get(&u) {\n"
                    "                for v in nbrs {\n"
                    "                    let d = indeg.get_mut(v).unwrap();\n"
                    "                    *d -= 1;\n"
                    "                    if *d == 0 { heap.push(Reverse(v.clone())); }\n"
                    "                }\n"
                    "            }\n"
                    "        }\n"
                    "        if out.len() != self.adj.len() { return Err(\"cycle detected\"); }\n"
                    "        Ok(out)\n"
                    "    }\n"
                    "}\n\n"
                    "fn main() {\n"
                    "    let mut buf = String::new();\n"
                    "    io::stdin().read_to_string(&mut buf).unwrap();\n"
                    "    let mut g = Graph::new();\n"
                    "    for ln in buf.lines() {\n"
                    "        let t = ln.trim();\n"
                    "        if t.is_empty() { continue; }\n"
                    "        if let Some((u, v)) = t.split_once(\"->\") { g.add_edge(u.trim(), v.trim()); }\n"
                    "        else { g.add_node(t); }\n"
                    "    }\n"
                    "    match g.topo_lex() {\n"
                    "        Ok(ord) => println!(\"{}\", ord.join(\",\")),\n"
                    "        Err(e) => { eprintln!(\"{}\", e); std::process::exit(1); }\n"
                    "    }\n"
                    "}\n"
                )
            },
            prompt=(
                "Fix all borrow-checker, deduplication, min-heap ordering, and cycle-detection bugs in `main.rs` (compile with `/usr/bin/rustc -O main.rs -o app`):\n"
                "- Reads graph lines from stdin: `u -> v` (directed edge) or standalone `n` (isolated node).\n"
                "- Duplicate edges must NOT double-increment indegree; output the lexicographically SMALLEST topological order comma-separated.\n"
                "- If any cycle (including self-loop `a -> a`) exists, print error to stderr and exit != 0."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, subprocess, sys\n"
                "c = subprocess.run(['/usr/bin/rustc', '-O', 'main.rs', '-o', 'app'], capture_output=True, text=True)\n"
                "pos = [\n"
                "  ('c -> a\\nb\\n', 'b,c,a'),\n"
                "  ('d -> b\\nd -> b\\nc -> a\\n', 'c,a,d,b'),\n"
                "  ('x -> y\\ny -> z\\na -> z\\n', 'a,x,y,z'),\n"
                "  ('solo\\n', 'solo'),\n"
                "]\n"
                "neg = ['a -> b\\nb -> a\\n', 'a -> a\\n', 'x -> y\\ny -> z\\nz -> x\\nw\\n']\n"
                "tot = len(pos) + len(neg)\np = 0\n"
                "if c.returncode == 0:\n"
                "    pos_ok = 0\n"
                "    for inp, exp in pos:\n"
                "        r = subprocess.run(['./app'], input=inp, capture_output=True, text=True)\n"
                "        if r.returncode == 0 and r.stdout.strip() == exp: pos_ok += 1\n"
                "    p += pos_ok\n"
                "    if pos_ok > 0:\n"
                "        for bad in neg:\n"
                "            r = subprocess.run(['./app'], input=bad, capture_output=True, text=True)\n"
                "            if r.returncode != 0: p += 1\n"
                "print(json.dumps({'passed': p, 'total': tot, 'ok': p == tot}))\n"
                "sys.exit(0 if p == tot else 1)\n"
            ),
            cases_total=7,
        )
    )

    # --- F09: Rust INI Parser with Interpolation & Cycle Detection ---
    tasks.append(
        ForkTask(
            task_id="F09_rs_ini_interp",
            lang="rust",
            files={"main.rs": "fn main() { compile_error!(\"implement INI interpolator CLI\"); }\n"},
            reference_files={
                "main.rs": (
                    "use std::collections::{BTreeMap, HashSet};\n"
                    "use std::io::{self, Read};\n\n"
                    "fn strip_comment(val: &str) -> String {\n"
                    "    let t = val.trim();\n"
                    "    if t.starts_with('\"') {\n"
                    "        if let Some(end) = t[1..].find('\"') { return t[1..1+end].to_string(); }\n"
                    "    }\n"
                    "    let mut out = String::new();\n"
                    "    for ch in t.chars() {\n"
                    "        if ch == '#' || ch == ';' { break; }\n"
                    "        out.push(ch);\n"
                    "    }\n"
                    "    out.trim().to_string()\n"
                    "}\n\n"
                    "fn resolve(sec: &str, key: &str, raw: &BTreeMap<(String, String), String>, cache: &mut BTreeMap<(String, String), String>, vis: &mut HashSet<(String, String)>) -> Result<String, String> {\n"
                    "    let k = (sec.to_string(), key.to_string());\n"
                    "    if let Some(v) = cache.get(&k) { return Ok(v.clone()); }\n"
                    "    let tmpl = raw.get(&k).ok_or_else(|| format!(\"missing {}.{}\", sec, key))?.clone();\n"
                    "    if !vis.insert(k.clone()) { return Err(format!(\"cycle at {}.{}\", sec, key)); }\n"
                    "    let mut out = String::new();\n    let b = tmpl.as_bytes(); let mut i = 0;\n"
                    "    while i < b.len() {\n"
                    "        if i + 1 < b.len() && b[i] == b'$' && b[i + 1] == b'{' {\n"
                    "            let rest = &tmpl[i + 2..];\n"
                    "            let end = rest.find('}').ok_or(\"unclosed ${\")?;\n"
                    "            let expr = rest[..end].trim();\n"
                    "            let (rsec, rkey) = if let Some((s, rk)) = expr.split_once('.') { (s, rk) } else { (sec, expr) };\n"
                    "            let rv = resolve(rsec, rkey, raw, cache, vis)?;\n"
                    "            out.push_str(&rv);\n            i += 2 + end + 1;\n"
                    "        } else {\n"
                    "            let ch = tmpl[i..].chars().next().unwrap();\n"
                    "            out.push(ch); i += ch.len_utf8();\n"
                    "        }\n"
                    "    }\n"
                    "    vis.remove(&k); cache.insert(k, out.clone()); Ok(out)\n"
                    "}\n\n"
                    "fn main() {\n"
                    "    let mut buf = String::new(); io::stdin().read_to_string(&mut buf).unwrap();\n"
                    "    let mut raw: BTreeMap<(String, String), String> = BTreeMap::new();\n"
                    "    let mut cur_sec = String::from(\"default\");\n"
                    "    for ln in buf.lines() {\n"
                    "        let t = ln.trim();\n"
                    "        if t.is_empty() || t.starts_with('#') || t.starts_with(';') { continue; }\n"
                    "        if t.starts_with('[') && t.ends_with(']') {\n"
                    "            cur_sec = t[1..t.len()-1].trim().to_string();\n"
                    "        } else if let Some((k, v)) = t.split_once('=') {\n"
                    "            raw.insert((cur_sec.clone(), k.trim().to_string()), strip_comment(v));\n"
                    "        } else { eprintln!(\"bad line\"); std::process::exit(1); }\n"
                    "    }\n"
                    "    let mut cache = BTreeMap::new();\n"
                    "    for (sec, key) in raw.keys() {\n"
                    "        let mut vis = HashSet::new();\n"
                    "        match resolve(sec, key, &raw, &mut cache, &mut vis) {\n"
                    "            Ok(v) => println!(\"{}.{}={}\", sec, key, v),\n"
                    "            Err(e) => { eprintln!(\"{}\", e); std::process::exit(1); }\n"
                    "        }\n"
                    "    }\n"
                    "}\n"
                )
            },
            prompt=(
                "Implement a Rust INI interpolator CLI in `main.rs` (`/usr/bin/rustc -O main.rs -o app`):\n"
                "- Reads INI from stdin; sections `[name]` (keys before any section belong to `default`); skip blank/`#`/`;` comment lines.\n"
                "- Values strip inline `#`/`;` comments UNLESS wrapped in double quotes `\"a # b\"` (strip outer quotes).\n"
                "- Expand `${key}` (same section) and `${section.key}` recursively.\n"
                "- Print sorted `section.key=value` lines; exit != 0 on missing reference, unclosed `${`, syntax error, or circular `${...}` reference."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, subprocess, sys\n"
                "c = subprocess.run(['/usr/bin/rustc', '-O', 'main.rs', '-o', 'app'], capture_output=True, text=True)\n"
                "pos = [\n"
                "  ('[base]\\nhost = localhost # comment\\n[app]\\nurl = http://${base.host}:${port}\\nport = 8080\\n', 'app.port=8080\\napp.url=http://localhost:8080\\nbase.host=localhost'),\n"
                "  ('[s]\\na = \"hello # world\"\\nb = ${a}!\\n', 's.a=hello # world\\ns.b=hello # world!'),\n"
                "  ('k = 1\\n[x]\\nv = ${default.k}\\n', 'default.k=1\\nx.v=1'),\n"
                "]\n"
                "neg = ['[s]\\na = ${b}\\nb = ${a}\\n', '[s]\\na = ${missing}\\n', '[s]\\nbad_line_no_eq\\n']\n"
                "tot = len(pos) + len(neg)\np = 0\n"
                "if c.returncode == 0:\n"
                "    pos_ok = 0\n"
                "    for inp, exp in pos:\n"
                "        r = subprocess.run(['./app'], input=inp, capture_output=True, text=True)\n"
                "        if r.returncode == 0 and r.stdout.strip() == exp: pos_ok += 1\n"
                "    p += pos_ok\n"
                "    if pos_ok > 0:\n"
                "        for bad in neg:\n"
                "            r = subprocess.run(['./app'], input=bad, capture_output=True, text=True)\n"
                "            if r.returncode != 0: p += 1\n"
                "print(json.dumps({'passed': p, 'total': tot, 'ok': p == tot}))\n"
                "sys.exit(0 if p == tot else 1)\n"
            ),
            cases_total=6,
        )
    )

    # --- F10: Rust LRU+TTL Cache CLI Protocol ---
    tasks.append(
        ForkTask(
            task_id="F10_rs_lru_ttl_cli",
            lang="rust",
            files={"main.rs": "fn main() { compile_error!(\"implement LRU+TTL CLI\"); }\n"},
            reference_files={
                "main.rs": (
                    "use std::collections::HashMap;\nuse std::io::{self, Read};\n\n"
                    "struct Entry { val: String, exp: u64, seq: u64 }\n"
                    "fn main() {\n"
                    "    let mut buf = String::new(); io::stdin().read_to_string(&mut buf).unwrap();\n"
                    "    let mut cap: usize = 2;\n    let mut now: u64 = 0;\n    let mut seq: u64 = 0;\n"
                    "    let mut map: HashMap<String, Entry> = HashMap::new();\n"
                    "    for ln in buf.lines() {\n"
                    "        let parts: Vec<&str> = ln.split_whitespace().collect();\n"
                    "        if parts.is_empty() { continue; }\n"
                    "        match parts[0] {\n"
                    "            \"CAP\" => { cap = parts[1].parse().unwrap(); map.clear(); }\n"
                    "            \"TICK\" => { now += parts[1].parse::<u64>().unwrap(); }\n"
                    "            \"DEL\" => { map.remove(parts[1]); }\n"
                    "            \"GET\" => {\n"
                    "                let k = parts[1];\n"
                    "                let expired = map.get(k).map(|e| e.exp <= now).unwrap_or(false);\n"
                    "                if expired { map.remove(k); }\n"
                    "                if let Some(e) = map.get_mut(k) {\n"
                    "                    seq += 1; e.seq = seq; println!(\"{}\", e.val);\n"
                    "                } else { println!(\"MISS\"); }\n"
                    "            }\n"
                    "            \"SET\" => {\n"
                    "                let k = parts[1].to_string(); let v = parts[2].to_string(); let ttl: u64 = parts[3].parse().unwrap();\n"
                    "                map.retain(|_, e| e.exp > now);\n"
                    "                if ttl == 0 { map.remove(&k); continue; }\n"
                    "                seq += 1;\n"
                    "                if !map.contains_key(&k) && map.len() >= cap && cap > 0 {\n"
                    "                    if let Some(evict_k) = map.iter().min_by_key(|(_, e)| e.seq).map(|(ek, _)| ek.clone()) {\n"
                    "                        map.remove(&evict_k);\n"
                    "                    }\n"
                    "                }\n"
                    "                if cap > 0 { map.insert(k, Entry { val: v, exp: now + ttl, seq }); }\n"
                    "            }\n"
                    "            _ => {}\n"
                    "        }\n"
                    "    }\n"
                    "}\n"
                )
            },
            prompt=(
                "Implement a Rust LRU+TTL cache CLI in `main.rs` (`/usr/bin/rustc -O main.rs -o app`):\n"
                "- Reads commands from stdin:\n"
                "  * `CAP <n>` (sets capacity and resets cache)\n"
                "  * `SET <k> <v> <ttl>` (evict expired entries first; if `ttl==0` delete key; if full and key is new, evict LRU non-expired key; insert/update with `expire = now + ttl` and refresh recency)\n"
                "  * `GET <k>` (if expired at `expire <= now`, remove and print `MISS`; else refresh recency and print `<v>`)\n"
                "  * `DEL <k>` (delete key)\n"
                "  * `TICK <dt>` (advance `now += dt`)"
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, subprocess, sys\n"
                "c = subprocess.run(['/usr/bin/rustc', '-O', 'main.rs', '-o', 'app'], capture_output=True, text=True)\n"
                "cases = [\n"
                "  ('CAP 2\\nSET a 1 10\\nSET b 2 10\\nGET a\\nSET c 3 10\\nGET b\\nGET a\\nGET c\\n', '1\\nMISS\\n1\\n3'),\n"
                "  ('CAP 2\\nSET a 1 5\\nSET b 2 10\\nTICK 5\\nSET c 3 10\\nGET a\\nGET b\\nGET c\\n', 'MISS\\n2\\n3'),\n"
                "  ('CAP 2\\nSET a 1 10\\nSET a 9 10\\nSET b 2 10\\nGET a\\nDEL a\\nGET a\\n', '9\\nMISS'),\n"
                "  ('CAP 1\\nSET x 7 0\\nGET x\\nSET y 8 3\\nTICK 2\\nGET y\\nTICK 1\\nGET y\\n', 'MISS\\n8\\nMISS'),\n"
                "]\n"
                "p = 0\n"
                "if c.returncode == 0:\n"
                "    for inp, exp in cases:\n"
                "        r = subprocess.run(['./app'], input=inp, capture_output=True, text=True)\n"
                "        if r.returncode == 0 and r.stdout.strip() == exp: p += 1\n"
                "print(json.dumps({'passed': p, 'total': len(cases), 'ok': p == len(cases)}))\n"
                "sys.exit(0 if p == len(cases) else 1)\n"
            ),
            cases_total=4,
        )
    )

    # --- F11: Rust Escaped RLE CLI ---
    tasks.append(
        ForkTask(
            task_id="F11_rs_rle_cli",
            lang="rust",
            files={"main.rs": "fn main() { compile_error!(\"implement RLE CLI\"); }\n"},
            reference_files={
                "main.rs": (
                    "use std::env;\nuse std::io::{self, Read};\nuse std::process;\n\n"
                    "fn encode(s: &str) -> String {\n"
                    "    let cs: Vec<char> = s.chars().collect(); let mut out = String::new(); let mut i = 0;\n"
                    "    while i < cs.len() {\n"
                    "        let ch = cs[i]; let mut j = i + 1;\n"
                    "        while j < cs.len() && cs[j] == ch { j += 1; }\n"
                    "        let cnt = j - i;\n"
                    "        if cnt > 1 { out.push_str(&cnt.to_string()); }\n"
                    "        if ch == '\\\\' || ch.is_ascii_digit() { out.push('\\\\'); }\n"
                    "        out.push(ch); i = j;\n"
                    "    }\n    out\n"
                    "}\n\n"
                    "fn decode(s: &str) -> Result<String, String> {\n"
                    "    let cs: Vec<char> = s.chars().collect(); let mut out = String::new(); let mut i = 0;\n"
                    "    while i < cs.len() {\n"
                    "        let mut cnt_s = String::new();\n"
                    "        while i < cs.len() && cs[i].is_ascii_digit() { cnt_s.push(cs[i]); i += 1; }\n"
                    "        if i >= cs.len() { return Err(\"dangling count\".into()); }\n"
                    "        let cnt: usize = if cnt_s.is_empty() { 1 } else {\n"
                    "            if cnt_s.starts_with('0') { return Err(\"zero/leading zero\".into()); }\n"
                    "            cnt_s.parse().map_err(|_| \"bad count\".to_string())?\n"
                    "        };\n"
                    "        let ch = if cs[i] == '\\\\' {\n"
                    "            i += 1; if i >= cs.len() { return Err(\"dangling esc\".into()); } cs[i]\n"
                    "        } else { cs[i] };\n"
                    "        for _ in 0..cnt { out.push(ch); }\n"
                    "        i += 1;\n"
                    "    }\n    Ok(out)\n"
                    "}\n\n"
                    "fn main() {\n"
                    "    let mode = env::args().nth(1).unwrap_or_default();\n"
                    "    let mut buf = String::new(); io::stdin().read_to_string(&mut buf).unwrap();\n"
                    "    match mode.as_str() {\n"
                    "        \"encode\" => print!(\"{}\", encode(&buf)),\n"
                    "        \"decode\" => match decode(&buf) { Ok(s) => print!(\"{}\", s), Err(e) => { eprintln!(\"{}\", e); process::exit(1); } }\n"
                    "        _ => { eprintln!(\"usage\"); process::exit(1); }\n"
                    "    }\n"
                    "}\n"
                )
            },
            prompt=(
                "Implement a Rust escaped RLE CLI in `main.rs` (`/usr/bin/rustc -O main.rs -o app`):\n"
                "- `./app encode` reads raw stdin and writes compressed stdout (no extra trailing newline); `./app decode` reverses it.\n"
                "- Must losslessly round-trip digits (`0-9`), backslashes (`\\`), newlines, and empty input; compress `'a'*80` to `<12` bytes.\n"
                "- `./app decode` MUST exit != 0 on malformed input (`'12'`, `'3\\\\'`, `'0a'`)."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, subprocess, sys\n"
                "c = subprocess.run(['/usr/bin/rustc', '-O', 'main.rs', '-o', 'app'], capture_output=True, text=True)\n"
                "samples = ['', 'abc', 'a3b12c', '0000111\\\\22\\\\a', 'a'*80, '9'*60, 'line1\\nline2\\n']\n"
                "bads = ['12', '3\\\\', '0a']\n"
                "tot = len(samples) + len(bads) + 1\np = 0\n"
                "if c.returncode == 0:\n"
                "    e80 = subprocess.run(['./app', 'encode'], input='a'*80, capture_output=True, text=True)\n"
                "    comp = (e80.returncode == 0 and len(e80.stdout) < 12)\n"
                "    if comp:\n"
                "        p += 1\n"
                "        for s in samples:\n"
                "            e = subprocess.run(['./app', 'encode'], input=s, capture_output=True, text=True)\n"
                "            d = subprocess.run(['./app', 'decode'], input=e.stdout, capture_output=True, text=True)\n"
                "            if e.returncode == 0 and d.returncode == 0 and d.stdout == s: p += 1\n"
                "        for bad in bads:\n"
                "            d = subprocess.run(['./app', 'decode'], input=bad, capture_output=True, text=True)\n"
                "            if d.returncode != 0: p += 1\n"
                "print(json.dumps({'passed': p, 'total': tot, 'ok': p == tot}))\n"
                "sys.exit(0 if p == tot else 1)\n"
            ),
            cases_total=11,
        )
    )

    # --- F12: Rust RFC-4180 CSV Parser + GROUP BY Aggregator CLI ---
    tasks.append(
        ForkTask(
            task_id="F12_rs_csv_agg_cli",
            lang="rust",
            files={"main.rs": "fn main() { compile_error!(\"implement CSV GROUP BY CLI\"); }\n"},
            reference_files={
                "main.rs": (
                    "use std::collections::BTreeMap;\nuse std::io::{self, Read};\nuse std::process;\n\n"
                    "fn parse_row(line: &str) -> Result<Vec<String>, String> {\n"
                    "    let line = line.strip_suffix('\\r').unwrap_or(line);\n"
                    "    let cs: Vec<char> = line.chars().collect(); let n = cs.len();\n"
                    "    let mut out = Vec::new(); let mut i = 0;\n"
                    "    loop {\n"
                    "        if i < n && cs[i] == '\"' {\n"
                    "            i += 1; let mut buf = String::new(); let mut closed = false;\n"
                    "            while i < n {\n"
                    "                if cs[i] == '\"' {\n"
                    "                    if i + 1 < n && cs[i + 1] == '\"' { buf.push('\"'); i += 2; }\n"
                    "                    else { i += 1; closed = true; break; }\n"
                    "                } else { buf.push(cs[i]); i += 1; }\n"
                    "            }\n"
                    "            if !closed { return Err(\"unclosed quote\".into()); }\n"
                    "            out.push(buf);\n"
                    "            if i == n { break; }\n"
                    "            if cs[i] != ',' { return Err(\"stray char after quote\".into()); }\n"
                    "            i += 1;\n"
                    "        } else {\n"
                    "            let mut buf = String::new();\n"
                    "            while i < n && cs[i] != ',' {\n"
                    "                if cs[i] == '\"' { return Err(\"quote in unquoted\".into()); }\n"
                    "                buf.push(cs[i]); i += 1;\n"
                    "            }\n"
                    "            out.push(buf);\n"
                    "            if i == n { break; }\n"
                    "            i += 1;\n"
                    "        }\n"
                    "    }\n    Ok(out)\n"
                    "}\n\n"
                    "fn main() {\n"
                    "    let mut buf = String::new(); io::stdin().read_to_string(&mut buf).unwrap();\n"
                    "    let mut lines = buf.lines().filter(|l| !l.trim().is_empty());\n"
                    "    let hdr = match lines.next() { Some(h) => parse_row(h), None => { eprintln!(\"empty\"); process::exit(1); } };\n"
                    "    let hdr = match hdr { Ok(v) => v, Err(e) => { eprintln!(\"{}\", e); process::exit(1); } };\n"
                    "    let k_idx = hdr.iter().position(|c| c == \"group\");\n"
                    "    let v_idx = hdr.iter().position(|c| c == \"amount\");\n"
                    "    let (ki, vi) = match (k_idx, v_idx) { (Some(a), Some(b)) => (a, b), _ => { eprintln!(\"missing cols\"); process::exit(1); } };\n"
                    "    let mut sums: BTreeMap<String, (usize, i64)> = BTreeMap::new();\n"
                    "    for ln in lines {\n"
                    "        let cols = match parse_row(ln) { Ok(c) => c, Err(e) => { eprintln!(\"{}\", e); process::exit(1); } };\n"
                    "        if cols.len() != hdr.len() { eprintln!(\"col count mismatch\"); process::exit(1); }\n"
                    "        let amt: i64 = match cols[vi].trim().parse() { Ok(v) => v, Err(_) => { eprintln!(\"bad int\"); process::exit(1); } };\n"
                    "        let e = sums.entry(cols[ki].clone()).or_insert((0, 0));\n"
                    "        e.0 += 1; e.1 += amt;\n"
                    "    }\n"
                    "    for (g, (cnt, tot)) in sums { println!(\"{}:{}:{}\", g, cnt, tot); }\n"
                    "}\n"
                )
            },
            prompt=(
                "Implement a Rust RFC-4180 CSV `GROUP BY` aggregator CLI in `main.rs` (`/usr/bin/rustc -O main.rs -o app`, stdlib only):\n"
                "- Reads CSV from stdin with a header containing at least `group` and `amount` (in ANY column order!).\n"
                "- Properly parses double-quoted fields containing commas and escaped `\"\"` -> `\"`, plus CRLF.\n"
                "- Outputs sorted `group:count:sum` lines (lexicographic by `group`).\n"
                "- Exit != 0 on unclosed quotes, stray chars after closing quote, mismatched column count, or non-integer `amount`."
            ),
            oracle_cmd=_py_oracle_cmd(
                "import json, subprocess, sys\n"
                "c = subprocess.run(['/usr/bin/rustc', '-O', 'main.rs', '-o', 'app'], capture_output=True, text=True)\n"
                "pos = [\n"
                "  ('group,note,amount\\n\"a,1\",\"x\"\"y\",10\\nb,ok,-3\\n\"a,1\",z,5\\n', 'a,1:2:15\\nb:1:-3'),\n"
                "  ('amount,group\\r\\n7,\"k\"\"q\"\\r\\n3,\"k\"\"q\"\\r\\n', 'k\"q:2:10'),\n"
                "]\n"
                "neg = [\n"
                "  'group,amount\\n\"unclosed,5\\n',\n"
                "  'group,amount\\n\"a\"x,5\\n',\n"
                "  'group,amount\\na,notanint\\n',\n"
                "  'group,amount\\na,1,extra\\n',\n"
                "]\n"
                "tot = len(pos) + len(neg)\np = 0\n"
                "if c.returncode == 0:\n"
                "    pos_ok = 0\n"
                "    for inp, exp in pos:\n"
                "        r = subprocess.run(['./app'], input=inp, capture_output=True, text=True)\n"
                "        if r.returncode == 0 and r.stdout.strip() == exp: pos_ok += 1\n"
                "    p += pos_ok\n"
                "    if pos_ok > 0:\n"
                "        for bad in neg:\n"
                "            r = subprocess.run(['./app'], input=bad, capture_output=True, text=True)\n"
                "            if r.returncode != 0: p += 1\n"
                "print(json.dumps({'passed': p, 'total': tot, 'ok': p == tot}))\n"
                "sys.exit(0 if p == tot else 1)\n"
            ),
            cases_total=6,
        )
    )

    return tasks


def calibrate_tasks_in_bwrap(tasks: Sequence[ForkTask]) -> dict[str, Any]:
    """Verify 12/12 tasks FAIL on starter code and PASS 100% on reference code inside real bwrap."""
    require_bwrap()
    rows = []
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="eigen_cass_cal_") as td:
        root = Path(td)
        for task in tasks:
            ws_b = root / f"{task.task_id}_starter"
            ws_b.mkdir()
            for rel, txt in task.files.items():
                p = ws_b / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8")
            rb = run_sandboxed(task.oracle_cmd, SandboxConfig(workspace=ws_b, timeout_s=25.0))
            ob = json.loads(rb.stdout.strip().splitlines()[-1]) if rb.stdout.strip() else {"passed": 0, "total": task.cases_total, "ok": False}

            ws_c = root / f"{task.task_id}_ref"
            ws_c.mkdir()
            for rel, txt in task.reference_files.items():
                p = ws_c / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt, encoding="utf-8")
            rc = run_sandboxed(task.oracle_cmd, SandboxConfig(workspace=ws_c, timeout_s=25.0))
            oc = json.loads(rc.stdout.strip().splitlines()[-1]) if rc.stdout.strip() else {"passed": 0, "total": task.cases_total, "ok": False}

            ok = (not ob["ok"]) and bool(oc["ok"]) and int(oc["total"]) == task.cases_total
            all_ok = all_ok and ok
            rows.append({
                "task_id": task.task_id,
                "lang": task.lang,
                "starter": f"{ob['passed']}/{ob['total']}",
                "reference": f"{oc['passed']}/{oc['total']}",
                "ok": ok,
            })
    return {"ok": all_ok, "tasks": rows}


# ---------------------------------------------------------------------------
# 3. Git Worktree Snapshot/Fork Helpers & Live Qwen4-35B FORK-ON-TRIGGER Engine
# ---------------------------------------------------------------------------

_EXEC_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Run Python 3 inside the isolated bwrap git worktree to edit files, run /usr/bin/rustc if Rust, and execute self-tests.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]

_SYSTEM_PROMPT = (
    "You are solving a multi-step coding/debugging task inside an isolated bwrap git worktree. "
    "Use `execute_code(code)` (Python 3; `/usr/bin/rustc` available for Rust tasks) to edit files, compile, and run thorough edge-case tests. "
    "Reply `DONE` only after your own tests pass."
)

_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(["/usr/bin/git", *args], cwd=str(cwd), capture_output=True, text=True, check=True)
    return res.stdout.strip()


def _init_task_repo(repo_dir: Path, task: ForkTask) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "eigen-gate@local")
    _git(repo_dir, "config", "user.name", "eigen-gate")
    for rel, txt in task.files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-q", "-m", "baseline starter")
    return _git(repo_dir, "rev-parse", "HEAD")


def _snapshot_worktree_commit(wt_dir: Path, msg: str) -> tuple[str, str]:
    """Commit any tracked/untracked source edits (ignoring compiled `app` binary) to snapshot exact worktree state."""
    app_bin = wt_dir / "app"
    had_bin = app_bin.exists()
    if had_bin:
        app_bin.unlink()
    _git(wt_dir, "add", "-A")
    status = _git(wt_dir, "status", "--porcelain")
    if status:
        _git(wt_dir, "commit", "-q", "-m", msg)
    commit_sha = _git(wt_dir, "rev-parse", "HEAD")
    fp = tree_fingerprint(wt_dir)
    return commit_sha, fp


def _grade_worktree_in_bwrap(wt_dir: Path, task: ForkTask) -> dict[str, Any]:
    res = run_sandboxed(task.oracle_cmd, SandboxConfig(workspace=wt_dir, timeout_s=25.0))
    parsed = {"passed": 0, "total": task.cases_total, "ok": False}
    if res.stdout.strip():
        try:
            parsed = json.loads(res.stdout.strip().splitlines()[-1])
        except ValueError:
            pass
    return {
        "passed": bool(parsed.get("ok")),
        "cases_passed": int(parsed.get("passed", 0)),
        "cases_total": int(parsed.get("total", task.cases_total)),
        "oracle_rc": res.returncode,
    }


def _extract_code(msg: dict[str, Any]) -> tuple[str | None, str | None, str]:
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        tc = tcs[0]
        tc_id = str(tc.get("id") or "call_0")
        fn = tc.get("function") if isinstance(tc, dict) else None
        args_raw = fn.get("arguments") if isinstance(fn, dict) else None
        if isinstance(args_raw, dict) and isinstance(args_raw.get("code"), str):
            return args_raw["code"], tc_id, "tool_call"
        if isinstance(args_raw, str):
            try:
                p = json.loads(args_raw)
                if isinstance(p, dict) and isinstance(p.get("code"), str):
                    return p["code"], tc_id, "tool_call"
            except ValueError:
                return None, tc_id, "bad_json"
        return None, tc_id, "bad_json"
    content = str(msg.get("content") or "")
    m = _PY_FENCE_RE.search(content)
    if m:
        return m.group(1), None, "fenced"
    if re.search(r"\bDONE\b", content):
        return None, None, "done"
    return None, None, "none"


def _stderr_signature(stdout: str, stderr: str, rc: int | None) -> str:
    if rc is None or rc == 0:
        return ""
    lines = [ln.strip() for ln in (stderr or stdout or "").splitlines() if ln.strip()]
    if not lines:
        return f"rc={rc}"
    # Extract error[E0xxx] or Python exception line for clean loop-streak matching
    for ln in reversed(lines):
        if any(k in ln for k in ("error[E", "Error:", "Exception:", "panicked at", "failed", "FAILED")):
            return re.sub(r"line \d+|:\d+:\d+", "", ln)[:140]
    return lines[-1][:140]


def _make_wire_caller(wire_chat_url: str, *, timeout_s: float = 120.0, max_retries: int = 2) -> Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]:
    headers = {"Content-Type": "application/json"}

    def call(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8")
        last_code, last_obj = 0, {"error": "uninitialized"}
        for attempt in range(max_retries + 1):
            t_req = time.monotonic()
            req = urllib.request.Request(wire_chat_url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace")
                try:
                    obj = json.loads(raw)
                except ValueError:
                    obj = {"error": raw[:300]}
                last_code, last_obj = exc.code, obj
                if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries and (time.monotonic() - t_req) < 25.0:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return last_code, last_obj
            except Exception as exc:  # noqa: BLE001
                last_code, last_obj = 0, {"error": str(exc)}
                if attempt < max_retries and (time.monotonic() - t_req) < 25.0:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return last_code, last_obj
        return last_code, last_obj

    return call


def _run_timeline_turns(
    *,
    wt_dir: Path,
    task: ForkTask,
    model: str,
    caller: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
    sidecar: CassandraSidecar,
    messages: list[dict[str, Any]],
    start_turn: int,
    max_turns: int,
    max_tokens: int,
    initial_temp: float,
    followup_temp: float,
    stop_on_trigger: bool,
    prev_codes_init: list[str],
    prev_stderr_init: list[str],
    prev_fp_init: str,
    action_turns_init: int,
) -> dict[str, Any]:
    """Execute turns [start_turn .. max_turns] inside a dedicated git worktree + bwrap CodeRunner."""
    t0 = time.monotonic()
    rcfg = RunnerConfig(
        workspace=wt_dir,
        max_turns=max_turns,
        max_no_action_turns=max_turns,  # allow Branch A to run uninterrupted to observe real loop behavior!
        scaffold_level="L0",
        cell_timeout_s=20.0,
    )
    in_tok = out_tok = reason_tok = 0
    action_turns = action_turns_init
    no_action_turns = 0
    no_action_streak = 0
    unchanged_fp_streak = 0
    prev_fp = prev_fp_init
    prev_codes = list(prev_codes_init)
    prev_stderrs = list(prev_stderr_init)
    turn_logs: list[dict[str, Any]] = []
    trigger_snapshot: dict[str, Any] | None = None

    with CodeRunner(rcfg) as runner:
        for turn_no in range(start_turn, max_turns + 1):
            pre_commit, pre_fp = _snapshot_worktree_commit(wt_dir, f"pre_turn_{turn_no}")
            pre_messages = json.loads(json.dumps(messages))

            temp = initial_temp if turn_no == start_turn else followup_temp
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": _EXEC_TOOL_SCHEMA,
                "temperature": temp,
                "max_tokens": max_tokens,
                "logprobs": True,
                "top_logprobs": 5,
            }
            if temp == 0.0:
                payload["seed"] = 42

            t_llm0 = time.monotonic()
            status, resp = caller(payload)
            llm_s = round(time.monotonic() - t_llm0, 3)

            u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
            t_in = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
            t_out = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
            comp_d = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
            t_rsn = int(comp_d.get("reasoning_tokens") or 0)
            in_tok += t_in
            out_tok += t_out
            reason_tok += t_rsn

            if status != 200 or not isinstance(resp.get("choices"), list) or not resp["choices"]:
                no_action_turns += 1
                no_action_streak += 1
                turn_logs.append({
                    "turn": turn_no, "temp": temp, "http_status": status, "mode": "http_err",
                    "tokens": t_in + t_out, "reasoning_tokens": t_rsn, "llm_s": llm_s,
                })
                break

            ch0 = resp["choices"][0] or {}
            msg = ch0.get("message") or {}
            code, tc_id, mode = _extract_code(msg)
            asst_entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                asst_entry["tool_calls"] = msg["tool_calls"]
            messages.append(asst_entry)

            tool_rc: int | None = None
            obs_stdout = ""
            obs_stderr = ""
            is_clean_done = False

            if mode == "done" and action_turns >= 1:
                is_clean_done = True
            elif code is None:
                no_action_turns += 1
                no_action_streak += 1
                if tc_id:
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"ERROR: invalid tool call ({mode}). Call execute_code(code) with valid Python."})
                else:
                    messages.append({"role": "user", "content": f"No code executed ({mode}). Call execute_code(code) to edit/test files, then reply DONE."})
            else:
                tr = runner.execute_code(code, step_idx=turn_no)
                if tr.rejected_noop:
                    no_action_turns += 1
                    no_action_streak += 1
                    tool_rc = 1
                    obs_stderr = tr.stderr or tr.noop_reason or "noop cell rejected"
                else:
                    action_turns += 1
                    no_action_streak = 0
                    tool_rc = tr.returncode
                    obs_stdout = tr.stdout[:1200]
                    obs_stderr = tr.stderr[:1200]
                obs_text = f"rc={tool_rc}\nstdout:\n{obs_stdout}\nstderr:\n{obs_stderr}"
                if tc_id:
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": obs_text})
                else:
                    messages.append({"role": "user", "content": obs_text})

            post_commit, post_fp = _snapshot_worktree_commit(wt_dir, f"post_turn_{turn_no}")
            if post_fp == prev_fp and not is_clean_done:
                unchanged_fp_streak += 1
            else:
                unchanged_fp_streak = 0

            err_sig = _stderr_signature(obs_stdout, obs_stderr, tool_rc)
            sig = sidecar.score_turn(
                turn=turn_no,
                messages=messages,
                choice=ch0,
                usage=u,
                code_submitted=code,
                prev_codes=prev_codes,
                tool_rc=tool_rc,
                stderr_sig=err_sig,
                prev_stderr_sigs=prev_stderrs,
                unchanged_fp_streak=unchanged_fp_streak,
                no_action_streak=no_action_streak,
                is_clean_done=is_clean_done,
            )

            turn_logs.append({
                "turn": turn_no,
                "temp": temp,
                "mode": mode,
                "tool_rc": tool_rc,
                "tokens": t_in + t_out,
                "reasoning_tokens": t_rsn,
                "llm_s": llm_s,
                "stderr_sig": err_sig,
                "worktree_fp": post_fp[:16],
                "cassandra": sig.to_dict(),
            })

            if code:
                prev_codes.append(code)
            if err_sig:
                prev_stderrs.append(err_sig)
            prev_fp = post_fp

            if is_clean_done:
                break

            if stop_on_trigger and sig.triggered and turn_no < max_turns:
                # Build concise, 100% ORACLE-FREE Mode C recovery anchor strictly from observed stderr/stagnation
                anchor_parts = [
                    f"[CASSANDRA MODE-C INTERVENTION at Turn {turn_no}]",
                    f"Detected failure/loop risk (p_loop={sig.p_loop:.2f}, p_error={sig.p_error:.2f}; signals: {', '.join(sig.trigger_reasons) or 'risk_threshold'}).",
                    "Your stalled/failing turn has been rolled back cleanly to the previous git snapshot.",
                ]
                if obs_stderr.strip():
                    anchor_parts.append(f"Last observed compiler/runtime error:\n{obs_stderr.strip()[-500:]}")
                elif obs_stdout.strip() and tool_rc not in (None, 0):
                    anchor_parts.append(f"Last observed failing output:\n{obs_stdout.strip()[-400:]}")
                if sig.truncated:
                    anchor_parts.append("Your prior reply hit the token limit while thinking. Keep reasoning brief and write clean, direct code immediately.")
                anchor_parts.append(
                    "Take a DIFFERENT, simpler implementation approach now: write the complete fixed file(s) via `execute_code`, "
                    "compile/run comprehensive edge-case assertions (including error cases), then reply `DONE`."
                )
                trigger_snapshot = {
                    "trigger_turn": turn_no,
                    "signal": sig.to_dict(),
                    "pre_commit": pre_commit,
                    "pre_fp": pre_fp,
                    "pre_messages": pre_messages,
                    "post_commit": post_commit,
                    "post_fp": post_fp,
                    "post_messages": json.loads(json.dumps(messages)),
                    "mode_c_anchor": "\n".join(anchor_parts),
                    "prev_codes": list(prev_codes),
                    "prev_stderrs": list(prev_stderrs),
                    "action_turns": action_turns,
                }
                break

    return {
        "turns": turn_logs,
        "tokens": in_tok + out_tok,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reason_tok,
        "action_turns": action_turns,
        "no_action_turns": no_action_turns,
        "wall_s": round(time.monotonic() - t0, 3),
        "trigger_snapshot": trigger_snapshot,
    }


def run_fork_on_trigger_task(
    task: ForkTask,
    *,
    model: str,
    caller: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
    sidecar: CassandraSidecar,
    max_turns: int = 6,
    max_tokens: int = 6144,
    mode_c_temp: float = 0.6,
) -> dict[str, Any]:
    """Run one task inside a real git repo; if Cassandra triggers mid-task, fork git worktree into Branch A & Branch B."""
    with tempfile.TemporaryDirectory(prefix=f"eigen_fork_{task.task_id}_") as td:
        root = Path(td)
        base_repo = root / "repo"
        base_sha = _init_task_repo(base_repo, task)

        wt_main = root / "wt_main"
        _git(base_repo, "worktree", "add", "--detach", str(wt_main), base_sha)
        init_fp = tree_fingerprint(wt_main)

        starter_listing = "\n\n".join(f"--- {fn} ---\n{txt}" for fn, txt in task.files.items())
        user_prompt = (
            f"Task `{task.task_id}` ({task.lang}):\n{task.prompt}\n\n"
            f"{starter_listing}\n\n"
            "Edit the file(s) using `execute_code(code)`, test thoroughly, then reply `DONE`."
        )
        init_messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        # Phase 1: Shared prefix until completion OR Cassandra trigger
        prefix = _run_timeline_turns(
            wt_dir=wt_main,
            task=task,
            model=model,
            caller=caller,
            sidecar=sidecar,
            messages=init_messages,
            start_turn=1,
            max_turns=max_turns,
            max_tokens=max_tokens,
            initial_temp=0.0,
            followup_temp=0.0,
            stop_on_trigger=True,
            prev_codes_init=[],
            prev_stderr_init=[],
            prev_fp_init=init_fp,
            action_turns_init=0,
        )

        trig = prefix["trigger_snapshot"]
        if trig is None:
            # Never triggered — grade single uninterrupted timeline
            grade = _grade_worktree_in_bwrap(wt_main, task)
            total_turns = max(1, len(prefix["turns"]))
            na_ratio = round(prefix["no_action_turns"] / total_turns, 4)
            outcome_class = "TN_clean_pass" if grade["passed"] else "FN_missed_fail"
            branch_summary = {
                "passed": grade["passed"],
                "cases_passed": grade["cases_passed"],
                "cases_total": grade["cases_total"],
                "total_tokens": prefix["tokens"],
                "reasoning_tokens": prefix["reasoning_tokens"],
                "wall_s": prefix["wall_s"],
                "total_turns": len(prefix["turns"]),
                "no_action_turns": prefix["no_action_turns"],
                "no_action_ratio": na_ratio,
                "turns": prefix["turns"],
            }
            return {
                "task_id": task.task_id,
                "lang": task.lang,
                "triggered": False,
                "trigger_turn": None,
                "trigger_signal": None,
                "rollback_fp_verified": None,
                "outcome_class": outcome_class,
                "branch_a_dry_run": branch_summary,
                "branch_b_modeC": branch_summary,
                "delta_tokens_b_minus_a": 0,
                "delta_wall_s_b_minus_a": 0.0,
            }

        # Phase 2: FORK-ON-TRIGGER into two isolated git worktrees from exact snapshot!
        t_trig = int(trig["trigger_turn"])

        # Branch A (dry_run_control): continue UNINTERRUPTED from post_commit & post_messages at T=0.0
        wt_a = root / "wt_branch_a"
        _git(base_repo, "worktree", "add", "--detach", str(wt_a), trig["post_commit"])
        cont_a = _run_timeline_turns(
            wt_dir=wt_a,
            task=task,
            model=model,
            caller=caller,
            sidecar=sidecar,
            messages=json.loads(json.dumps(trig["post_messages"])),
            start_turn=t_trig + 1,
            max_turns=max_turns,
            max_tokens=max_tokens,
            initial_temp=0.0,
            followup_temp=0.0,
            stop_on_trigger=False,
            prev_codes_init=trig["prev_codes"],
            prev_stderr_init=trig["prev_stderrs"],
            prev_fp_init=trig["post_fp"],
            action_turns_init=trig["action_turns"],
        )
        grade_a = _grade_worktree_in_bwrap(wt_a, task)

        # Branch B (cassandra_modeC_intervene): rollback git worktree to pre_commit + inject anchor + T=0.6
        wt_b = root / "wt_branch_b"
        _git(base_repo, "worktree", "add", "--detach", str(wt_b), trig["pre_commit"])
        rb_fp = tree_fingerprint(wt_b)
        rollback_fp_verified = (rb_fp == trig["pre_fp"])

        msgs_b = json.loads(json.dumps(trig["pre_messages"]))
        msgs_b.append({"role": "user", "content": trig["mode_c_anchor"]})
        cont_b = _run_timeline_turns(
            wt_dir=wt_b,
            task=task,
            model=model,
            caller=caller,
            sidecar=sidecar,
            messages=msgs_b,
            start_turn=t_trig + 1,
            max_turns=max_turns,
            max_tokens=max_tokens,
            initial_temp=mode_c_temp,
            followup_temp=0.2,
            stop_on_trigger=False,
            prev_codes_init=trig["prev_codes"][:-1],
            prev_stderr_init=trig["prev_stderrs"][:-1],
            prev_fp_init=rb_fp,
            action_turns_init=max(0, trig["action_turns"] - 1),
        )
        grade_b = _grade_worktree_in_bwrap(wt_b, task)

        turns_a = prefix["turns"] + cont_a["turns"]
        turns_b = prefix["turns"] + cont_b["turns"]
        tok_a = prefix["tokens"] + cont_a["tokens"]
        tok_b = prefix["tokens"] + cont_b["tokens"]
        wall_a = round(prefix["wall_s"] + cont_a["wall_s"], 3)
        wall_b = round(prefix["wall_s"] + cont_b["wall_s"], 3)
        na_a = prefix["no_action_turns"] + cont_a["no_action_turns"]
        na_b = prefix["no_action_turns"] + cont_b["no_action_turns"]

        if (not grade_a["passed"]) and grade_b["passed"]:
            outcome_class = "TP_save_fail_to_pass"
        elif grade_a["passed"] and (not grade_b["passed"]):
            outcome_class = "FP_harm_pass_to_fail"
        elif grade_a["passed"] and grade_b["passed"]:
            outcome_class = "TP_pass_token_save" if tok_b < tok_a else "FP_neutral_both_pass"
        else:
            outcome_class = "TP_detected_hard_fail"

        return {
            "task_id": task.task_id,
            "lang": task.lang,
            "triggered": True,
            "trigger_turn": t_trig,
            "trigger_signal": trig["signal"],
            "rollback_fp_verified": rollback_fp_verified,
            "outcome_class": outcome_class,
            "branch_a_dry_run": {
                "passed": grade_a["passed"],
                "cases_passed": grade_a["cases_passed"],
                "cases_total": grade_a["cases_total"],
                "total_tokens": tok_a,
                "reasoning_tokens": prefix["reasoning_tokens"] + cont_a["reasoning_tokens"],
                "wall_s": wall_a,
                "total_turns": len(turns_a),
                "no_action_turns": na_a,
                "no_action_ratio": round(na_a / max(1, len(turns_a)), 4),
                "turns": turns_a,
            },
            "branch_b_modeC": {
                "passed": grade_b["passed"],
                "cases_passed": grade_b["cases_passed"],
                "cases_total": grade_b["cases_total"],
                "total_tokens": tok_b,
                "reasoning_tokens": prefix["reasoning_tokens"] + cont_b["reasoning_tokens"],
                "wall_s": wall_b,
                "total_turns": len(turns_b),
                "no_action_turns": na_b,
                "no_action_ratio": round(na_b / max(1, len(turns_b)), 4),
                "turns": turns_b,
            },
            "delta_tokens_b_minus_a": tok_b - tok_a,
            "delta_wall_s_b_minus_a": round(wall_b - wall_a, 3),
        }


def _scan_secrets(text: str, specs: Sequence[ModelArmSpec]) -> list[str]:
    leaks: list[str] = []
    for sp in specs:
        k = (sp.api_key or "").strip()
        if k and len(k) >= 8 and k in text:
            leaks.append(f"raw_key:{sp.label}")
    for pat in ("sk-or-v1-", "sk-ant-", "Bearer sk-"):
        if pat in text:
            leaks.append(f"pattern:{pat}")
    return leaks


def _render_markdown(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    cm = rep["sidecar_meta"]
    lines = [
        "# Mission `#177B` — Cassandra Sidecar Counterfactual Dry-Run Bifurcation (`FORK-ON-TRIGGER`) Live on `Qwen4-35B-A3B`",
        "",
        f"- **Generated (UTC):** `{rep['generated_at']}` | **Model:** `{rep['model']['model']}` (`{rep['model']['label']}`, LAN `$0`)",
        f"- **Execution:** CPU-only (`CUDA_VISIBLE_DEVICES=\"\"`, zero GPU 0/1 touch, peak Host RSS `VmHWM = {rep['peak_host_rss_mib']} MiB`, live `cortex/data/` untouched)",
        f"- **12-Task `bwrap` Calibration:** `{'PASS' if rep['task_calibration']['ok'] else 'FAIL'}` ({sum(1 for t in rep['task_calibration']['tasks'] if t['ok'])}/12 tasks)",
        f"- **CPU Sidecar Calibration (`Vault + Dec 2026 Blackbox`):** `n_train={cm['n_train']}`, `n_val={cm['n_val']}`, `session_overlap={cm['train_val_session_overlap']}`, `val_auroc_err={cm['val_auroc_err']}` (`ECE={cm['val_ece_err']}`), `val_auroc_loop={cm['val_auroc_loop']}` (`ECE={cm['val_ece_loop']}`), `thr_ent={cm['thr_ent_nats']} nats`, `thr_loop={cm['thr_loop']}`, `thr_error={cm['thr_error']}`",
        f"- **Mean Cassandra Sidecar Latency:** **`{s['mean_sidecar_ms']:.2f} ms/turn`** (`p95={s['p95_sidecar_ms']:.2f} ms`, `max={s['max_sidecar_ms']:.2f} ms` across `{s['total_scored_turns']}` scored turns)",
        f"- **Secret Leak Scan:** `{'CLEAN (0 leaks)' if not rep['secret_leaks'] else rep['secret_leaks']}`",
        "",
        "## 1. Headline Counterfactual Comparison (`Branch A: Uninterrupted` vs `Branch B: Cassandra Mode C Fork`)",
        "",
        "| Metric | Branch A (`dry_run_control`) | Branch B (`cassandra_modeC_intervene`) | Delta (`B - A`) |",
        "|---|---:|---:|---:|",
        f"| **Full Task PASS (`N/12`)** | **{s['branch_a_passed']}/12 ({s['branch_a_pass_rate']*100:.1f}%)** | **{s['branch_b_passed']}/12 ({s['branch_b_pass_rate']*100:.1f}%)** | **`{s['delta_pass_pp']:+.1f} pp`** |",
        f"| **Granular Cases Passed** | {s['branch_a_cases_passed']}/{s['total_cases']} ({s['branch_a_case_rate']*100:.1f}%) | {s['branch_b_cases_passed']}/{s['total_cases']} ({s['branch_b_case_rate']*100:.1f}%) | `{s['delta_case_pp']:+.1f} pp` |",
        f"| **Total Tokens** | {s['branch_a_tokens']:,} | {s['branch_b_tokens']:,} | `{s['delta_tokens_b_minus_a']:+,}` ({s['tokens_saved_pct']:+.1f}% saved) |",
        f"| **Total Wall Time (s)** | {s['branch_a_wall_s']:.1f}s | {s['branch_b_wall_s']:.1f}s | `{s['delta_wall_s_b_minus_a']:+.1f}s` |",
        f"| **Mean `no_action_ratio`** | {s['branch_a_no_action_ratio']:.3f} | {s['branch_b_no_action_ratio']:.3f} | `{s['branch_b_no_action_ratio'] - s['branch_a_no_action_ratio']:+.3f}` |",
        "",
        "### Counterfactual Confusion Matrix (`[MEDIDO]`)",
        "",
        f"- **Triggered Tasks:** `{s['triggered_count']}/12` (`rollback_fp_verified`: `{s['rollback_verified_count']}/{s['triggered_count']}`)",
        f"  - **TP Save (`A=FAIL -> B=PASS`):** `{s['tp_save_fail_to_pass']}`",
        f"  - **TP Pass Token Save (`A=PASS, B=PASS, tok_B < tok_A`):** `{s['tp_pass_token_save']}`",
        f"  - **TP Detected Hard Fail (`A=FAIL, B=FAIL`):** `{s['tp_detected_hard_fail']}`",
        f"  - **FP Neutral (`A=PASS, B=PASS, tok_B >= tok_A`):** `{s['fp_neutral_both_pass']}`",
        f"  - **FP Harm (`A=PASS -> B=FAIL`):** **`{s['fp_harm_pass_to_fail']}`**",
        f"- **Non-Triggered Tasks:** `{12 - s['triggered_count']}/12`",
        f"  - **TN Clean Pass (`notrig, PASS`):** `{s['tn_clean_pass']}`",
        f"  - **FN Missed Fail (`notrig, FAIL`):** `{s['fn_missed_fail']}`",
        "",
        "## 2. Per-Task Counterfactual Table (`F01..F12`)",
        "",
        "| Task | Lang | Trig? (`turn`, `p_loop`/`p_err`) | Branch A (Dry-Run) | Branch B (Mode C) | ΔTok (`B-A`) | ΔWall | Outcome |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rep["tasks"]:
        a = r["branch_a_dry_run"]
        b = r["branch_b_modeC"]
        if r["triggered"]:
            ts = r["trigger_signal"]
            t_col = f"YES (T{r['trigger_turn']}, {ts['p_loop']:.2f}/{ts['p_error']:.2f})"
        else:
            t_col = "no"
        a_col = f"{'PASS' if a['passed'] else 'FAIL'} ({a['cases_passed']}/{a['cases_total']}, {a['total_tokens']:,}t)"
        b_col = f"{'PASS' if b['passed'] else 'FAIL'} ({b['cases_passed']}/{b['cases_total']}, {b['total_tokens']:,}t)"
        lines.append(
            f"| `{r['task_id']}` | `{r['lang']}` | {t_col} | {a_col} | {b_col} | "
            f"{r['delta_tokens_b_minus_a']:+,} | {r['delta_wall_s_b_minus_a']:+.1f}s | `{r['outcome_class']}` |"
        )

    wt = rep.get("wire_telemetry") or {}
    lines += [
        "",
        "## 3. `cortex-wire` Live Telemetry Summary",
        "",
        f"- `llm_call_events={wt.get('llm_call_events', 0)}`, `all_schema_version_2={wt.get('all_schema_version_2')}`, "
        f"`error_calls={wt.get('error_calls', 0)}`, `total_cache_read_tokens={wt.get('total_cache_read_tokens', 0):,}`, "
        f"`prefix_sha256_reuses={wt.get('prefix_sha256_reuses', 0)}`",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mission #177B: Cassandra FORK-ON-TRIGGER live on Qwen4-35B-A3B")
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--retrain-sidecar", action="store_true")
    ap.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task IDs")
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--mode-c-temp", type=float, default=0.6)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    all_tasks = build_12_hard_tasks()
    tasks = [t for t in all_tasks if (not args.tasks or t.task_id in args.tasks)]

    print(f"[1/4] Calibrating {len(tasks)} Python+Rust tasks inside real fail-closed bwrap...")
    task_cal = calibrate_tasks_in_bwrap(tasks)
    for row in task_cal["tasks"]:
        print(f"      {row['task_id']:24s} ({row['lang']:6s}): starter={row['starter']:6s} ref={row['reference']:6s} ok={row['ok']}")
    assert task_cal["ok"], f"Task calibration FAILED: {task_cal}"
    print(f"      Calibration PASS ({len(tasks)}/{len(tasks)}).")

    print("[2/4] Loading/training CPU-only black-box Cassandra Sidecar (Vault + Blackbox)...")
    sidecar = CassandraSidecar.train_or_load(force_retrain=args.retrain_sidecar)
    print(
        f"      Sidecar ready: val_auroc_err={sidecar.train_meta['val_auroc_err']} "
        f"val_auroc_loop={sidecar.train_meta['val_auroc_loop']} "
        f"n_train={sidecar.train_meta['n_train']} n_val={sidecar.train_meta['n_val']} "
        f"overlap={sidecar.train_meta['train_val_session_overlap']} rss={_peak_rss_mib()} MiB"
    )

    if args.calibrate_only:
        return 0

    print("[3/4] Probing LAN qwen4-35b-lan3090 via eigen_live_providers...")
    specs = discover_live_models(include_only={"qwen4-35b-lan3090"}, probe=True, probe_timeout_s=20.0)
    assert specs, "qwen4-35b-lan3090 is unreachable!"
    q_spec = specs[0]
    print(f"      Live endpoint ready: {q_spec.label} ({q_spec.model} @ {q_spec.base_url})")

    ckpt_dir = args.out_dir / ".cassandra_fork_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        for old in ckpt_dir.glob("*.json"):
            old.unlink()

    results: list[dict[str, Any]] = []
    with LiveWireEnv(specs, port=8789, fallback_ephemeral=True) as wire:
        wire_chat_url = f"{wire.base_url}/v1/chat/completions"
        caller = _make_wire_caller(wire_chat_url, timeout_s=150.0, max_retries=2)
        print(f"[4/4] Running FORK-ON-TRIGGER across {len(tasks)} tasks via cortex-wire ({wire.base_url})...")

        for idx, task in enumerate(tasks, 1):
            ckpt_file = ckpt_dir / f"{task.task_id}.json"
            if args.resume and ckpt_file.is_file():
                r = json.loads(ckpt_file.read_text(encoding="utf-8"))
                results.append(r)
                print(f"  [{idx:02d}/{len(tasks)}] {task.task_id} (resumed): {r['outcome_class']}")
                continue

            r = run_fork_on_trigger_task(
                task,
                model=q_spec.model,
                caller=caller,
                sidecar=sidecar,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                mode_c_temp=args.mode_c_temp,
            )
            results.append(r)
            ckpt_file.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")

            a = r["branch_a_dry_run"]
            b = r["branch_b_modeC"]
            trig_s = f"TRIG@T{r['trigger_turn']}(L={r['trigger_signal']['p_loop']:.2f},E={r['trigger_signal']['p_error']:.2f})" if r["triggered"] else "no_trig"
            print(
                f"  [{idx:02d}/{len(tasks)}] {task.task_id:24s} | {trig_s:26s} | "
                f"A={'PASS' if a['passed'] else 'FAIL'}({a['cases_passed']}/{a['cases_total']},{a['total_tokens']}t) "
                f"vs B={'PASS' if b['passed'] else 'FAIL'}({b['cases_passed']}/{b['cases_total']},{b['total_tokens']}t) "
                f"| {r['outcome_class']}"
            )

        wire_summary = wire.telemetry_summary()
        wire_inv = verify_live_wire_invariants(specs, wire)

    # Aggregate summary metrics
    n_tasks = len(results)
    a_pass = sum(1 for r in results if r["branch_a_dry_run"]["passed"])
    b_pass = sum(1 for r in results if r["branch_b_modeC"]["passed"])
    tot_cases = sum(r["branch_a_dry_run"]["cases_total"] for r in results)
    a_cases = sum(r["branch_a_dry_run"]["cases_passed"] for r in results)
    b_cases = sum(r["branch_b_modeC"]["cases_passed"] for r in results)
    a_tok = sum(r["branch_a_dry_run"]["total_tokens"] for r in results)
    b_tok = sum(r["branch_b_modeC"]["total_tokens"] for r in results)
    a_wall = round(sum(r["branch_a_dry_run"]["wall_s"] for r in results), 3)
    b_wall = round(sum(r["branch_b_modeC"]["wall_s"] for r in results), 3)
    a_na = sum(r["branch_a_dry_run"]["no_action_turns"] for r in results) / max(1, sum(r["branch_a_dry_run"]["total_turns"] for r in results))
    b_na = sum(r["branch_b_modeC"]["no_action_turns"] for r in results) / max(1, sum(r["branch_b_modeC"]["total_turns"] for r in results))

    sidecar_latencies: list[float] = []
    for r in results:
        for t in r["branch_a_dry_run"]["turns"]:
            if isinstance(t.get("cassandra"), dict):
                sidecar_latencies.append(float(t["cassandra"]["sidecar_ms"]))
        if r["triggered"]:
            trig_t = int(r["trigger_turn"])
            for t in r["branch_b_modeC"]["turns"]:
                if t["turn"] > trig_t and isinstance(t.get("cassandra"), dict):
                    sidecar_latencies.append(float(t["cassandra"]["sidecar_ms"]))

    lat_arr = np.array(sidecar_latencies or [0.0], dtype=np.float64)
    summary = {
        "n_tasks": n_tasks,
        "triggered_count": sum(1 for r in results if r["triggered"]),
        "rollback_verified_count": sum(1 for r in results if r["triggered"] and r["rollback_fp_verified"]),
        "branch_a_passed": a_pass,
        "branch_b_passed": b_pass,
        "branch_a_pass_rate": round(a_pass / max(1, n_tasks), 4),
        "branch_b_pass_rate": round(b_pass / max(1, n_tasks), 4),
        "delta_pass_pp": round(((b_pass - a_pass) / max(1, n_tasks)) * 100.0, 2),
        "total_cases": tot_cases,
        "branch_a_cases_passed": a_cases,
        "branch_b_cases_passed": b_cases,
        "branch_a_case_rate": round(a_cases / max(1, tot_cases), 4),
        "branch_b_case_rate": round(b_cases / max(1, tot_cases), 4),
        "delta_case_pp": round(((b_cases - a_cases) / max(1, tot_cases)) * 100.0, 2),
        "branch_a_tokens": a_tok,
        "branch_b_tokens": b_tok,
        "delta_tokens_b_minus_a": b_tok - a_tok,
        "tokens_saved_pct": round(((a_tok - b_tok) / max(1, a_tok)) * 100.0, 2),
        "branch_a_wall_s": a_wall,
        "branch_b_wall_s": b_wall,
        "delta_wall_s_b_minus_a": round(b_wall - a_wall, 3),
        "branch_a_no_action_ratio": round(a_na, 4),
        "branch_b_no_action_ratio": round(b_na, 4),
        "tp_save_fail_to_pass": sum(1 for r in results if r["outcome_class"] == "TP_save_fail_to_pass"),
        "tp_pass_token_save": sum(1 for r in results if r["outcome_class"] == "TP_pass_token_save"),
        "tp_detected_hard_fail": sum(1 for r in results if r["outcome_class"] == "TP_detected_hard_fail"),
        "fp_neutral_both_pass": sum(1 for r in results if r["outcome_class"] == "FP_neutral_both_pass"),
        "fp_harm_pass_to_fail": sum(1 for r in results if r["outcome_class"] == "FP_harm_pass_to_fail"),
        "tn_clean_pass": sum(1 for r in results if r["outcome_class"] == "TN_clean_pass"),
        "fn_missed_fail": sum(1 for r in results if r["outcome_class"] == "FN_missed_fail"),
        "total_scored_turns": len(sidecar_latencies),
        "mean_sidecar_ms": round(float(lat_arr.mean()), 3),
        "p95_sidecar_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "max_sidecar_ms": round(float(lat_arr.max()), 3),
    }

    report = {
        "generated_at": _utc_now(),
        "mission": "#177B_cassandra_qwen4_fork",
        "model": q_spec.to_public_dict(),
        "config": {
            "max_turns": args.max_turns,
            "max_tokens": args.max_tokens,
            "mode_c_temp": args.mode_c_temp,
            "thr_loop": sidecar.thr_loop,
            "thr_error": sidecar.thr_error,
            "thr_ent_nats": sidecar.thr_ent_nats,
        },
        "peak_host_rss_mib": _peak_rss_mib(),
        "task_calibration": task_cal,
        "sidecar_meta": sidecar.train_meta,
        "summary": summary,
        "tasks": results,
        "wire_telemetry": wire_summary,
        "wire_invariants": wire_inv,
        "secret_leaks": [],
    }

    json_txt = json.dumps(report, indent=2, ensure_ascii=False)
    leaks = _scan_secrets(json_txt, specs)
    report["secret_leaks"] = leaks
    if leaks:
        raise RuntimeError(f"SECRET LEAK DETECTED: {leaks}")

    md_txt = _render_markdown(report)
    md_leaks = _scan_secrets(md_txt, specs)
    if md_leaks:
        raise RuntimeError(f"SECRET LEAK IN MARKDOWN: {md_leaks}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "cassandra_qwen4_fork.json"
    md_path = args.out_dir / "cassandra_qwen4_fork.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md_txt, encoding="utf-8")
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(
        f"\nCOMPLETE | Branch A: {a_pass}/{n_tasks} ({a_tok:,}t) vs Branch B: {b_pass}/{n_tasks} ({b_tok:,}t) "
        f"| trig={summary['triggered_count']}/{n_tasks} | TP_save={summary['tp_save_fail_to_pass']} "
        f"FP_harm={summary['fp_harm_pass_to_fail']} FN={summary['fn_missed_fail']} "
        f"| sidecar={summary['mean_sidecar_ms']:.2f}ms/turn | rss={report['peak_host_rss_mib']} MiB"
    )
    print(f"Saved:\n  JSON: {json_path}\n  MD:   {md_path}\n  Secret leaks: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

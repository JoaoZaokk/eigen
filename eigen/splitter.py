"""4-bucket deterministic trace splitter anchored on Layer 0 oracle verdicts."""

from __future__ import annotations

import json
import re
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

BUCKET_CLEAN_ORACLE = "clean_oracle"
BUCKET_ORGANIC_RECOVERED = "organic_recovered"
BUCKET_SCAFFOLD_STRIP_PAIRS = "scaffold_strip_pairs"
BUCKET_QUARANTINE_FORENSIC = "quarantine_forensic"

CLEAN_MAX_NO_ACTION_RATIO = 0.15

_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder\b[^>]*>.*?</system-reminder>", re.I | re.S)
_REFUSAL_RE = re.compile(
    r"\b(?:i\s+(?:cannot|can't|am\s+unable\s+to|must\s+refuse\s+to)\s+(?:assist|comply|help|fulfill|provide)"
    r"|as\s+an\s+ai(?:\s+language\s+model)?,?\s+i\s+(?:cannot|can't))\b",
    re.I,
)

_SCAFFOLD_CANON: dict[str, tuple[str, int]] = {
    "l3": ("L3_full", 3),
    "l3_full": ("L3_full", 3),
    "l2": ("L2_hooks_only", 2),
    "l2_hooks_only": ("L2_hooks_only", 2),
    "l1": ("L1_minimal", 1),
    "l1_minimal": ("L1_minimal", 1),
    "l0": ("L0_bare", 0),
    "l0_bare": ("L0_bare", 0),
}


@dataclass
class TraceClassification:
    run_id: str
    bucket: str
    oracle_verdict: str
    n_tool_errors: int
    redacted_thinking_count: int
    no_action_ratio: float
    has_refusal: bool
    valid_tool_calls: bool
    quarantine_reasons: list[str] = field(default_factory=list)
    tool_repair_pairs: list[dict[str, Any]] = field(default_factory=list)
    cleaned_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SplitReport:
    out_dir: str
    counts: dict[str, int]
    bucket_files: dict[str, str]
    quarantine_reasons: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_scaffold_label(level: str | None) -> tuple[str, int]:
    key = (level or "L0").strip().lower()
    return _SCAFFOLD_CANON.get(key, (str(level or "L0_bare"), -1))


def strip_system_reminders(text: str) -> str:
    """Remove `<system-reminder>...</system-reminder>` harness noise cleanly."""
    cleaned = _SYSTEM_REMINDER_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _sanitize_event(ev: dict[str, Any]) -> dict[str, Any]:
    out = dict(ev)
    for k in ("prompt_text", "assistant_text", "thinking"):
        val = out.get(k)
        if isinstance(val, str):
            out[k] = strip_system_reminders(val)
    return out


def _iter_raw_dicts(ev: dict[str, Any]) -> list[dict[str, Any]]:
    """Yield raw_payload dict and any nested control.db `raw` envelope dict defensively."""
    out: list[dict[str, Any]] = []
    raw = ev.get("raw_payload")
    if isinstance(raw, dict):
        out.append(raw)
        inner = raw.get("raw")
        if isinstance(inner, dict):
            out.append(inner)
    return out


def _count_redacted_thinking(run: dict[str, Any], events: Sequence[dict[str, Any]]) -> int:
    total = int(run.get("redacted_thinking_count") or 0)
    for ev in events:
        ev_cnt = 0
        if str(ev.get("event_type") or "").strip().lower() == "live-redacted-thinking":
            ev_cnt = max(ev_cnt, 1)
        if ev.get("redacted_thinking") or ev.get("redacted_thinking_count"):
            ev_cnt = max(ev_cnt, max(1, int(ev.get("redacted_thinking_count") or 1)))
        for raw in _iter_raw_dicts(ev):
            if raw.get("redacted_thinking") or raw.get("redacted_thinking_count"):
                ev_cnt = max(ev_cnt, max(1, int(raw.get("redacted_thinking_count") or 1)))
            if str(raw.get("thinking_kind") or "").lower() == "redacted_thinking":
                ev_cnt = max(ev_cnt, 1)
            for op_key in ("opaque_response", "opaque_replayed", "opaque_stripped", "opaque_envelopes"):
                op_list = raw.get(op_key)
                if isinstance(op_list, list):
                    op_hits = sum(
                        1
                        for item in op_list
                        if isinstance(item, dict)
                        and str(item.get("kind") or "").lower() in {"anthropic:redacted_thinking", "redacted_thinking"}
                    )
                    if op_hits:
                        ev_cnt = max(ev_cnt, op_hits)
        total += ev_cnt
    return total


def _has_refusal(run: dict[str, Any], events: Sequence[dict[str, Any]]) -> bool:
    if run.get("refusal") or str(run.get("trace_class") or "").lower() == "refusal":
        return True
    for ev in events:
        if ev.get("refusal") or str(ev.get("trace_class") or "").lower() == "refusal":
            return True
        for raw in _iter_raw_dicts(ev):
            if raw.get("refusal") or str(raw.get("stop_reason") or "").lower() == "refusal":
                return True
        atxt = ev.get("assistant_text")
        if isinstance(atxt, str) and _REFUSAL_RE.search(atxt):
            return True
    return False


def _validate_tool_calls(events: Sequence[dict[str, Any]]) -> bool:
    for ev in events:
        if "tool_input" in ev and ev["tool_input"] is not None:
            ti = ev["tool_input"]
            if isinstance(ti, str):
                try:
                    parsed = json.loads(ti)
                except ValueError:
                    return False
                if not isinstance(parsed, dict):
                    return False
            elif not isinstance(ti, dict):
                return False
        if "tool_calls" in ev and ev["tool_calls"] is not None:
            tcs = ev["tool_calls"]
            if not isinstance(tcs, list):
                return False
            for tc in tcs:
                if not isinstance(tc, dict):
                    return False
                args = tc.get("arguments") or tc.get("input")
                if args is not None and not isinstance(args, dict):
                    return False
    return True


def _is_tool_event(ev: dict[str, Any]) -> bool:
    return bool(ev.get("tool_name")) or str(ev.get("event_type") or "") in {
        "execute-code",
        "post-tool",
        "mcp-tool-call",
        "tool-call",
    }


def _extract_repair_pairs(events: Sequence[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    """Count tool errors and verify concrete `(failed_turn -> error_output -> repair_turn)` transitions."""
    n_errors = 0
    pending_fail: dict[str, Any] | None = None
    pairs: list[dict[str, Any]] = []

    for idx, ev in enumerate(events):
        if not _is_tool_event(ev):
            continue
        is_err = bool(ev.get("is_error"))
        out = ev.get("tool_output")
        if isinstance(out, dict) and out.get("ok") is False:
            is_err = True
        if is_err:
            n_errors += 1
            err_payload = out if out is not None else ev.get("raw_payload")
            has_err_output = bool(err_payload)
            if has_err_output and pending_fail is None:
                pending_fail = {
                    "turn_index": idx,
                    "event_id": ev.get("event_id"),
                    "tool_name": ev.get("tool_name"),
                    "tool_input": ev.get("tool_input"),
                    "error_output": err_payload,
                }
        elif pending_fail is not None and str(ev.get("turn_kind") or "action") != "no_action":
            pairs.append({
                "failed_turn": {
                    "turn_index": pending_fail["turn_index"],
                    "event_id": pending_fail["event_id"],
                    "tool_name": pending_fail["tool_name"],
                    "tool_input": pending_fail["tool_input"],
                },
                "error_output": pending_fail["error_output"],
                "repair_turn": {
                    "turn_index": idx,
                    "event_id": ev.get("event_id"),
                    "tool_name": ev.get("tool_name"),
                    "tool_input": ev.get("tool_input"),
                    "tool_output": out,
                },
            })
            pending_fail = None
    return n_errors, pairs


def classify_trace_run(
    run: dict[str, Any],
    events: Sequence[dict[str, Any]],
    *,
    max_no_action_ratio: float = CLEAN_MAX_NO_ACTION_RATIO,
) -> TraceClassification:
    """Deterministically route a completed run into clean_oracle, organic_recovered, or quarantine_forensic."""
    run_id = str(run.get("run_id") or "")
    verdict = str(run.get("oracle_verdict") or "fail").strip().lower()
    total_turns = max(int(run.get("total_turns") or 0), len(events), 1)
    ev_no_act = sum(1 for e in events if str(e.get("turn_kind") or "") == "no_action")
    no_act = max(int(run.get("no_action_turns") or 0), ev_no_act)
    no_action_ratio = max(0.0, min(1.0, no_act / float(total_turns)))

    redacted_cnt = _count_redacted_thinking(run, events)
    refusal = _has_refusal(run, events)
    valid_tc = _validate_tool_calls(events)
    ev_errors, repair_pairs = _extract_repair_pairs(events)
    n_tool_errors = max(int(run.get("n_tool_errors") or 0), ev_errors)

    reasons: list[str] = []
    if verdict != "pass":
        reasons.append(f"oracle_verdict={verdict}")
    if redacted_cnt > 0:
        reasons.append(f"redacted_thinking_count={redacted_cnt}")
    if refusal:
        reasons.append("model_refusal")
    if not valid_tc:
        reasons.append("invalid_tool_calls")

    cleaned = [_sanitize_event(e) for e in events]

    # Hard quarantine triggers — NEVER leak into clean_oracle or organic_recovered.
    if reasons:
        return TraceClassification(
            run_id=run_id,
            bucket=BUCKET_QUARANTINE_FORENSIC,
            oracle_verdict=verdict,
            n_tool_errors=n_tool_errors,
            redacted_thinking_count=redacted_cnt,
            no_action_ratio=no_action_ratio,
            has_refusal=refusal,
            valid_tool_calls=valid_tc,
            quarantine_reasons=reasons,
            tool_repair_pairs=[],
            cleaned_events=cleaned,
        )

    # Clean oracle: pass + 0 tool errors + 0 redacted + valid tool_calls + no_action_ratio <= 0.15
    if n_tool_errors == 0:
        if no_action_ratio <= max_no_action_ratio:
            return TraceClassification(
                run_id=run_id,
                bucket=BUCKET_CLEAN_ORACLE,
                oracle_verdict=verdict,
                n_tool_errors=0,
                redacted_thinking_count=0,
                no_action_ratio=no_action_ratio,
                has_refusal=False,
                valid_tool_calls=True,
                cleaned_events=cleaned,
            )
        return TraceClassification(
            run_id=run_id,
            bucket=BUCKET_QUARANTINE_FORENSIC,
            oracle_verdict=verdict,
            n_tool_errors=0,
            redacted_thinking_count=0,
            no_action_ratio=no_action_ratio,
            has_refusal=False,
            valid_tool_calls=True,
            quarantine_reasons=[f"no_action_ratio_exceeded:{no_action_ratio:.3f}>{max_no_action_ratio:.3f}"],
            cleaned_events=cleaned,
        )

    # Organic recovered: pass + n_tool_errors >= 1 WITH verified (failed_turn -> error_output -> repair_turn)
    if repair_pairs:
        return TraceClassification(
            run_id=run_id,
            bucket=BUCKET_ORGANIC_RECOVERED,
            oracle_verdict=verdict,
            n_tool_errors=n_tool_errors,
            redacted_thinking_count=0,
            no_action_ratio=no_action_ratio,
            has_refusal=False,
            valid_tool_calls=True,
            tool_repair_pairs=repair_pairs,
            cleaned_events=cleaned,
        )

    return TraceClassification(
        run_id=run_id,
        bucket=BUCKET_QUARANTINE_FORENSIC,
        oracle_verdict=verdict,
        n_tool_errors=n_tool_errors,
        redacted_thinking_count=0,
        no_action_ratio=no_action_ratio,
        has_refusal=False,
        valid_tool_calls=True,
        quarantine_reasons=["unverified_recovery_transition"],
        cleaned_events=cleaned,
    )


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def split_traces(
    runs: Sequence[dict[str, Any]],
    events_by_run: dict[str, Sequence[dict[str, Any]]],
    out_dir: Path,
    *,
    max_no_action_ratio: float = CLEAN_MAX_NO_ACTION_RATIO,
) -> SplitReport:
    """Route completed objetivo_runs + v2 traces into 4 deterministic JSONL buckets."""
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[dict[str, Any]]] = {
        BUCKET_CLEAN_ORACLE: [],
        BUCKET_ORGANIC_RECOVERED: [],
        BUCKET_SCAFFOLD_STRIP_PAIRS: [],
        BUCKET_QUARANTINE_FORENSIC: [],
    }
    q_reasons: dict[str, list[str]] = {}
    passing_by_step: dict[tuple[str, int], list[tuple[int, str, dict[str, Any], list[dict[str, Any]]]]] = {}

    for run in runs:
        rid = str(run.get("run_id") or "")
        evs = list(events_by_run.get(rid) or [])
        cls = classify_trace_run(run, evs, max_no_action_ratio=max_no_action_ratio)

        rec: dict[str, Any] = {
            "bucket": cls.bucket,
            "run_id": rid,
            "objetivo_id": run.get("objetivo_id"),
            "step_idx": run.get("step_idx"),
            "recipe_sha256": run.get("recipe_sha256"),
            "harness": run.get("harness"),
            "provider": run.get("provider"),
            "model": run.get("model"),
            "scaffold_level": normalize_scaffold_label(run.get("scaffold_level"))[0],
            "oracle_verdict": cls.oracle_verdict,
            "n_tool_errors": cls.n_tool_errors,
            "redacted_thinking_count": cls.redacted_thinking_count,
            "no_action_ratio": round(cls.no_action_ratio, 4),
            "events": cls.cleaned_events,
        }
        if cls.bucket == BUCKET_ORGANIC_RECOVERED:
            rec["tool_repair_pairs"] = cls.tool_repair_pairs
        elif cls.bucket == BUCKET_QUARANTINE_FORENSIC:
            rec["quarantine_reasons"] = cls.quarantine_reasons
            q_reasons[rid] = cls.quarantine_reasons
        buckets[cls.bucket].append(rec)

        # Eligible for scaffold_strip_pairs ONLY if non-quarantined passing run with known scaffold rank.
        if cls.bucket in (BUCKET_CLEAN_ORACLE, BUCKET_ORGANIC_RECOVERED):
            canon_lvl, rank = normalize_scaffold_label(run.get("scaffold_level"))
            obj_id = str(run.get("objetivo_id") or "")
            step_i = int(run.get("step_idx") or 0)
            if obj_id and rank >= 0:
                passing_by_step.setdefault((obj_id, step_i), []).append((rank, canon_lvl, run, cls.cleaned_events))

    # Build matched scaffold_strip_pairs ordered from higher scaffold -> lower scaffold (L3 -> L2 -> L1 -> L0).
    for (obj_id, step_i), entries in sorted(passing_by_step.items()):
        by_rank: dict[int, tuple[str, dict[str, Any], list[dict[str, Any]]]] = {}
        for rank, canon_lvl, run, cleaned in sorted(entries, key=lambda x: str(x[2].get("run_id") or "")):
            by_rank.setdefault(rank, (canon_lvl, run, cleaned))
        sorted_ranks = sorted(by_rank.keys(), reverse=True)
        if len(sorted_ranks) < 2:
            continue
        for idx in range(len(sorted_ranks) - 1):
            hi_r, lo_r = sorted_ranks[idx], sorted_ranks[idx + 1]
            hi_lvl, hi_run, hi_evs = by_rank[hi_r]
            lo_lvl, lo_run, lo_evs = by_rank[lo_r]
            buckets[BUCKET_SCAFFOLD_STRIP_PAIRS].append({
                "bucket": BUCKET_SCAFFOLD_STRIP_PAIRS,
                "objetivo_id": obj_id,
                "step_idx": step_i,
                "from_scaffold": hi_lvl,
                "to_scaffold": lo_lvl,
                "progression": [by_rank[r][0] for r in sorted_ranks],
                "source_run_id": hi_run.get("run_id"),
                "target_run_id": lo_run.get("run_id"),
                "source_events": hi_evs,
                "target_events": lo_evs,
            })

    bucket_files: dict[str, str] = {}
    for name, rows in buckets.items():
        path = out / f"{name}.jsonl"
        _write_jsonl(path, rows)
        bucket_files[name] = str(path)

    return SplitReport(
        out_dir=str(out),
        counts={k: len(v) for k, v in buckets.items()},
        bucket_files=bucket_files,
        quarantine_reasons=q_reasons,
    )


def split_from_control_db(
    control_db_path: Path,
    out_dir: Path,
    *,
    objetivo_id: str | None = None,
    extra_events_jsonl: Path | None = None,
) -> SplitReport:
    """Load objetivo_runs and trace_events from control.db and write all 4 JSONL buckets."""
    from . import control_store as ctrlmod

    con = ctrlmod.connect_control(control_db_path)
    try:
        runs = ctrlmod.list_objetivo_runs(con, objetivo_id=objetivo_id, limit=1000)
        events_by_run: dict[str, list[dict[str, Any]]] = {}
        for run in runs:
            rid = str(run["run_id"])
            obj = str(run["objetivo_id"])
            step_i = int(run["step_idx"])
            rows = con.execute(
                "SELECT * FROM trace_events WHERE session_id = ? ORDER BY epoch_ms ASC, id ASC",
                (rid,),
            ).fetchall()
            if not rows:
                scaf = run.get("scaffold_level")
                rows = con.execute(
                    "SELECT * FROM trace_events WHERE objetivo_id = ? AND step_idx = ? "
                    "AND (? IS NULL OR scaffold_level = ? OR scaffold_level IS NULL) "
                    "ORDER BY epoch_ms ASC, id ASC",
                    (obj, step_i, scaf, scaf),
                ).fetchall()
            parsed: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                if "id" in d and "event_id" not in d:
                    d["event_id"] = d["id"]
                raw_z = d.pop("raw_zlib", None)
                if isinstance(raw_z, (bytes, bytearray)) and raw_z:
                    try:
                        decoded = json.loads(zlib.decompress(raw_z).decode("utf-8", errors="replace"))
                        if isinstance(decoded, dict) and isinstance(decoded.get("raw"), dict):
                            d["raw_payload"] = decoded["raw"]
                        else:
                            d["raw_payload"] = decoded
                    except (zlib.error, ValueError):
                        pass
                for jcol in ("tool_input", "tool_output", "raw_payload"):
                    if isinstance(d.get(jcol), str):
                        try:
                            d[jcol] = json.loads(d[jcol])
                        except ValueError:
                            pass
                parsed.append(d)
            events_by_run[rid] = parsed
    finally:
        con.close()

    if extra_events_jsonl is not None and extra_events_jsonl.is_file():
        for line in extra_events_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            sid = str(ev.get("run_id") or ev.get("session_id") or "")
            if sid:
                events_by_run.setdefault(sid, []).append(ev)

    return split_traces(runs, events_by_run, out_dir)

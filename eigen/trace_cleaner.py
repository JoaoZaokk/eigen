"""Deterministic production-grade trace sanitizer for SFT, OPD, and compaction.

Six deterministic, composable stages (zero LLM calls, zero side effects):
1. `scaffold_strip`: strips `<system-reminder>`, harness hooks, marked blocks,
   and injected SSD experience cards.
2. `collapse_dead_end_loops`: collapses reverted/dead-end retry bursts and
   no-action loops while optionally preserving clean `(error -> fix)` pairs.
3. `secret_scrub`: scrubs API keys, Bearer tokens, private keys, JWTs, URL
   credentials, PII (emails, CPF/CNPJ, phones), and host/user absolute paths.
4. `compact_tool_output`: compacts giant `stdout`/`stderr`/string tool outputs
   preserving head + tail, exact byte/line counts, and exit code.
5. `trim_circular_thinking`: detects repeated reasoning n-grams and duplicated
   clauses while preserving key diagnostic and architectural decisions.
6. Deterministic `TraceCleanStats` report (`orig` vs `cleaned` bytes/tokens,
   collapsed loops, scrubbed secrets/PII/paths, compacted outputs, trimmed
   thinking).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Stage 1 patterns: Harness scaffold, hooks & SSD experience cards
# ---------------------------------------------------------------------------

_SCAFFOLD_BLOCK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # XML-style harness tags
    re.compile(r"<system-reminder\b[^>]*>.*?</system-reminder>", re.I | re.S),
    re.compile(r"<cortex-(?:briefing|guard|hook|memory|memories)\b[^>]*>.*?</cortex-(?:briefing|guard|hook|memory|memories)>", re.I | re.S),
    re.compile(r"<(?:eigen-)?ssd-card\b[^>]*>.*?</(?:eigen-)?ssd-card>", re.I | re.S),
    re.compile(r"<hook-output\b[^>]*>.*?</hook-output>", re.I | re.S),
    # Marked compiler/instruction blocks
    re.compile(r"<!--\s*EIGEN-RECIPE-START\s*-->.*?<!--\s*EIGEN-RECIPE-END\s*-->", re.I | re.S),
    re.compile(r"<!--\s*CORTEX-V5-START\s*-->.*?<!--\s*CORTEX-V5-END\s*-->", re.I | re.S),
    re.compile(r"#\s*EIGEN-RECIPE-START.*?#\s*EIGEN-RECIPE-END", re.I | re.S),
    # Delimited SSD experience / runbook cards
    re.compile(r"===\s*(?:EIGEN\s+)?SSD\s+(?:EXPERIENCE|RUNBOOK|COT|CACHE)\s+CARD[^\n]*===.*?===\s*END\s+(?:EIGEN\s+)?SSD[^\n]*===", re.I | re.S),
    re.compile(r"\[(?:EIGEN\s+)?SSD\s+(?:EXPERIENCE|RUNBOOK|COT|CACHE)\s+CARD[^\]]*\].*?(?=\n\n|\Z)", re.I | re.S),
    # Bracketed Cortex runtime briefing / memory / guard hook injections
    re.compile(r"(?:^|\n)\[CORTEX\s+(?:BRIEFING|MEM[ÓO]RIA|GUARD|HOOK)[^\]]*\][^\n]*(?:\n(?!\n)[^\n]*)*", re.I),
)

# ---------------------------------------------------------------------------
# Stage 3 patterns: Secrets, PII, and absolute host paths
# ---------------------------------------------------------------------------

_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.S,
)

_DIRECT_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bctx_[0-9a-f]{8}_[A-Za-z0-9_-]{20,}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\bsk-(?:ant-|proj-|or-v1-|live-|test-)?[A-Za-z0-9_-]{20,}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\brk_(?:live|test)_[A-Za-z0-9]{20,}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{24,}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "<REDACTED_SECRET>"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "<REDACTED_JWT>"),
)

_PREFIXED_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)(cf-access-client-secret\s*[:=]\s*['\"]?)[0-9a-fA-F]{16,}"),
    re.compile(r"(?i)(x-api-key\s*[:=]\s*['\"]?)[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(
        r"(?i)((?:api[_-]?key|secret[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|aws_secret_access_key|password|passwd)\s*[:=]\s*['\"]?)[A-Za-z0-9._~+/=-]{12,}"
    ),
)

_URL_CRED_RE = re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@")

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<REDACTED_EMAIL>"),
    (re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"), "<REDACTED_CPF>"),
    (re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b"), "<REDACTED_CNPJ>"),
    (
        re.compile(
            r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,3}\)|\d{2,3})[\s.-]\d{4,5}[\s.-]\d{4}(?!\w)"
        ),
        "<REDACTED_PHONE>",
    ),
)

_POSIX_HOME_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+(?=/|\b)")
_WIN_HOME_RE = re.compile(r"[A-Za-z]:(?:\\|/)Users(?:\\|/)[A-Za-z0-9._-]+(?=\\|/|\b)")

# ---------------------------------------------------------------------------
# Stage 5 patterns: Circular overthinking trimmer
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9_]+", re.I)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_DECISION_ANCHOR_RE = re.compile(
    r"\b(?:therefore|conclusion|decision|root\s+cause|the\s+bug\s+is|fix\s*:|solution\s*:|"
    r"final\s+(?:plan|answer|fix)|will\s+(?:edit|patch|fix|write|update)|verdict|assert|"
    r"portanto|conclus[ãa]o|decis[ãa]o|causa\s+raiz|solu[çc][ãa]o|corre[çc][ãa]o)\b",
    re.I,
)


def estimate_tokens(text: str | None) -> int:
    """Deterministic ~4-char/token estimator for compaction accounting."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _json_byte_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8", "replace"))


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TraceCleanConfig:
    scaffold_strip: bool = True
    collapse_loops: bool = True
    preserve_error_fix_pairs: bool = True
    max_consecutive_repeats: int = 1
    secret_scrub: bool = True
    scrub_pii: bool = True
    scrub_paths: bool = True
    compact_outputs: bool = True
    max_tool_output_chars: int = 2400
    tool_head_chars: int = 1000
    tool_tail_chars: int = 1000
    trim_thinking: bool = True
    thinking_ngram_size: int = 6
    thinking_max_ngram_repeats: int = 2
    thinking_max_chars: int = 6000
    workspace_roots: tuple[str, ...] = ()
    home_dir: str | None = None


@dataclass
class LoopCollapseStats:
    collapsed_loops: int = 0
    collapsed_events: int = 0
    reverted_spans_collapsed: int = 0
    preserved_error_fix_pairs: int = 0


@dataclass
class TraceCleanStats:
    input_events: int = 0
    output_events: int = 0
    orig_bytes: int = 0
    cleaned_bytes: int = 0
    bytes_saved: int = 0
    compression_ratio: float = 1.0
    orig_tokens_est: int = 0
    cleaned_tokens_est: int = 0
    tokens_saved_est: int = 0
    scaffold_blocks_stripped: int = 0
    collapsed_loops: int = 0
    collapsed_events: int = 0
    reverted_spans_collapsed: int = 0
    preserved_error_fix_pairs: int = 0
    scrubbed_secrets: int = 0
    scrubbed_pii: int = 0
    scrubbed_paths: int = 0
    compacted_tool_outputs: int = 0
    tool_output_bytes_saved: int = 0
    trimmed_thinking_segments: int = 0
    thinking_bytes_saved: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TraceCleanResult:
    events: list[dict[str, Any]]
    stats: TraceCleanStats

    def to_dict(self) -> dict[str, Any]:
        return {"events": self.events, "stats": self.stats.to_dict()}


# ---------------------------------------------------------------------------
# Stage 1: Scaffold / Hook / SSD Card Stripper
# ---------------------------------------------------------------------------


def scaffold_strip(text: str | None) -> tuple[str, int]:
    """Strip `<system-reminder>`, harness hooks, marked blocks, and SSD cards."""
    if not text:
        return "", 0
    out = str(text)
    removed = 0
    for pat in _SCAFFOLD_BLOCK_PATTERNS:
        out, n = pat.subn("", out)
        removed += n
    if removed:
        out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, removed


# ---------------------------------------------------------------------------
# Stage 3: Secret / Token / PII / Absolute-Path Scrubber
# ---------------------------------------------------------------------------


def secret_scrub(
    text: str | None,
    *,
    workspace_roots: Sequence[str] = (),
    home_dir: str | None = None,
    scrub_pii: bool = True,
    scrub_paths: bool = True,
) -> tuple[str, dict[str, int]]:
    """Deterministically scrub secrets, PII, and absolute host/user paths."""
    counts = {"secrets": 0, "pii": 0, "paths": 0}
    if not text:
        return "", counts
    out = str(text)

    # 1. PEM private keys
    out, n = _PEM_KEY_RE.subn("<REDACTED_PRIVATE_KEY>", out)
    counts["secrets"] += n

    # 2. Direct token/key signatures
    for pat, repl in _DIRECT_SECRET_PATTERNS:
        out, n = pat.subn(repl, out)
        counts["secrets"] += n

    # 3. Header / key=value secret assignments
    for pat in _PREFIXED_SECRET_PATTERNS:
        out, n = pat.subn(r"\1<REDACTED_SECRET>", out)
        counts["secrets"] += n

    # 4. Embedded URL credentials
    out, n = _URL_CRED_RE.subn(r"\1<REDACTED_CRED>@", out)
    counts["secrets"] += n

    # 5. PII (emails, CPF, CNPJ, phone numbers)
    if scrub_pii:
        for pat, repl in _PII_PATTERNS:
            out, n = pat.subn(repl, out)
            counts["pii"] += n

    # 6. Absolute workspace roots & home directories (longest first)
    if scrub_paths:
        roots = sorted(
            {str(r).rstrip("/\\") for r in workspace_roots if str(r).strip()},
            key=len,
            reverse=True,
        )
        for root in roots:
            if root in out:
                n = out.count(root)
                out = out.replace(root, "<WORKSPACE>")
                counts["paths"] += n
        if home_dir and str(home_dir).strip():
            h = str(home_dir).rstrip("/\\")
            if h in out:
                n = out.count(h)
                out = out.replace(h, "<HOME>")
                counts["paths"] += n
        out, n = _POSIX_HOME_RE.subn("<HOME>", out)
        counts["paths"] += n
        out, n = _WIN_HOME_RE.subn("<HOME>", out)
        counts["paths"] += n

    return out, counts


# ---------------------------------------------------------------------------
# Stage 4: Giant Tool-Output Compactor
# ---------------------------------------------------------------------------


def _compact_string_field(
    text: str,
    *,
    max_chars: int,
    head_chars: int,
    tail_chars: int,
    exit_code: int | None = None,
) -> tuple[str, bool, int]:
    if len(text) <= max_chars:
        return text, False, 0
    total_bytes = len(text.encode("utf-8", "replace"))
    total_lines = text.count("\n") + 1
    eff_head = max(64, min(head_chars, max_chars // 2))
    eff_tail = max(64, min(tail_chars, max_chars - eff_head))
    head = text[:eff_head].rstrip("\n")
    tail = text[-eff_tail:].lstrip("\n")
    omitted_slice = text[eff_head : len(text) - eff_tail]
    omitted_chars = max(0, len(omitted_slice))
    omitted_lines = omitted_slice.count("\n")
    exit_part = f", exit_code={exit_code}" if exit_code is not None else ""
    banner = (
        f"\n... [COMPACTED: omitted {omitted_chars} chars / {omitted_lines} lines; "
        f"total={total_bytes} bytes, {total_lines} lines{exit_part}] ...\n"
    )
    compacted = f"{head}{banner}{tail}"
    saved = max(0, total_bytes - len(compacted.encode("utf-8", "replace")))
    return compacted, True, saved


def compact_tool_output(
    output: Any,
    *,
    max_chars: int = 2400,
    head_chars: int = 1000,
    tail_chars: int = 1000,
    exit_code: int | None = None,
) -> tuple[Any, bool, int]:
    """Compacts giant string or structured `{stdout, stderr, returncode}` tool output."""
    if output is None:
        return None, False, 0

    if isinstance(output, str):
        # Attempt structured JSON tool output compaction if it's serialized JSON with stdout/stderr
        stripped = output.strip()
        if stripped.startswith("{") and stripped.endswith("}") and len(output) > max_chars:
            try:
                parsed = json.loads(output)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and any(
                k in parsed for k in ("stdout", "stderr", "output", "content")
            ):
                comp_dict, did, saved = compact_tool_output(
                    parsed,
                    max_chars=max_chars,
                    head_chars=head_chars,
                    tail_chars=tail_chars,
                    exit_code=exit_code,
                )
                if did:
                    return json.dumps(comp_dict, ensure_ascii=False), True, saved
        return _compact_string_field(
            output,
            max_chars=max_chars,
            head_chars=head_chars,
            tail_chars=tail_chars,
            exit_code=exit_code,
        )

    if isinstance(output, dict):
        out = dict(output)
        rc = exit_code
        if rc is None:
            for rk in ("returncode", "exit_code"):
                if isinstance(out.get(rk), int) and not isinstance(out.get(rk), bool):
                    rc = out[rk]
                    break
        any_compacted = False
        total_saved = 0
        for fk in ("stdout", "stderr", "output", "content"):
            val = out.get(fk)
            if isinstance(val, str) and len(val) > max_chars:
                orig_bytes = len(val.encode("utf-8", "replace"))
                orig_lines = val.count("\n") + 1
                comp_s, did, saved = _compact_string_field(
                    val,
                    max_chars=max_chars,
                    head_chars=head_chars,
                    tail_chars=tail_chars,
                    exit_code=rc,
                )
                if did:
                    out[fk] = comp_s
                    out[f"{fk}_orig_bytes"] = orig_bytes
                    out[f"{fk}_orig_lines"] = orig_lines
                    any_compacted = True
                    total_saved += saved
        if any_compacted and rc is not None and "exit_code" not in out and "returncode" not in out:
            out["exit_code"] = rc
        return out, any_compacted, total_saved

    return output, False, 0


# ---------------------------------------------------------------------------
# Stage 5: Circular Overthinking Trimmer
# ---------------------------------------------------------------------------


def _norm_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def trim_circular_thinking(
    text: str | None,
    *,
    ngram_size: int = 6,
    max_ngram_repeats: int = 2,
    max_chars: int = 6000,
) -> tuple[str, int]:
    """Trims circular repeated reasoning n-grams/clauses while keeping key decisions."""
    if not text:
        return "", 0
    raw = str(text)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(raw) if c.strip()]
    if not clauses:
        return "", 0

    n = max(3, int(ngram_size))
    limit = max(1, int(max_ngram_repeats))
    ngram_counts: Counter[tuple[str, ...]] = Counter()
    seen_clause_hashes: set[str] = set()

    kept: list[str] = []
    trimmed_segments = 0
    pending_trimmed = 0

    def _flush_trimmed() -> None:
        nonlocal pending_trimmed
        if pending_trimmed > 0:
            kept.append(f"[... trimmed {pending_trimmed} circular thinking segment(s) ...]")
            pending_trimmed = 0

    for clause in clauses:
        words = _norm_words(clause)
        is_decision = bool(_DECISION_ANCHOR_RE.search(clause))
        clause_key = hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()[:16] if words else ""

        is_circular = False
        if clause_key and len(words) >= 4 and clause_key in seen_clause_hashes:
            is_circular = True
        elif len(words) >= n and not is_decision:
            ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
            repeated_hits = sum(1 for ng in ngrams if ngram_counts[ng] >= limit)
            if repeated_hits * 2 >= len(ngrams):
                is_circular = True

        if is_circular:
            trimmed_segments += 1
            pending_trimmed += 1
            continue

        _flush_trimmed()
        kept.append(clause)
        if clause_key:
            seen_clause_hashes.add(clause_key)
        if len(words) >= n:
            for i in range(len(words) - n + 1):
                ngram_counts[tuple(words[i : i + n])] += 1

    _flush_trimmed()
    out = "\n".join(kept)

    if max_chars > 0 and len(out) > max_chars:
        # Preserve head diagnosis + all decision lines + tail conclusion cleanly
        decision_lines = [c for c in kept if _DECISION_ANCHOR_RE.search(c)]
        budget_head = max(200, max_chars // 3)
        budget_tail = max(200, max_chars // 3)
        head_part = out[:budget_head].rstrip()
        tail_part = out[-budget_tail:].lstrip()
        mid_budget = max(0, max_chars - len(head_part) - len(tail_part) - 80)
        mid_decisions = ""
        for dl in decision_lines:
            if dl in head_part or dl in tail_part:
                continue
            cand = (mid_decisions + "\n" + dl).strip()
            if len(cand) <= mid_budget:
                mid_decisions = cand
        trimmed_segments += 1
        middle = (
            f"\n[... trimmed middle reasoning ...]\n{mid_decisions}\n[... continued ...]\n"
            if mid_decisions
            else "\n[... trimmed middle reasoning ...]\n"
        )
        out = f"{head_part}{middle}{tail_part}"

    return out, trimmed_segments


# ---------------------------------------------------------------------------
# Stage 2: Reverted / Dead-End Loop Collapser
# ---------------------------------------------------------------------------


def _event_is_error(ev: Mapping[str, Any]) -> bool:
    if ev.get("is_error") or ev.get("ok") is False:
        return True
    for rk in ("exit_code", "returncode"):
        rc = ev.get(rk)
        if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
            return True
    to = ev.get("tool_output")
    if isinstance(to, Mapping):
        if to.get("ok") is False:
            return True
        rc = to.get("returncode") if to.get("returncode") is not None else to.get("exit_code")
        if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
            return True
    return False


def _event_is_no_action(ev: Mapping[str, Any]) -> bool:
    if str(ev.get("turn_kind") or "").lower() == "no_action":
        return True
    if str(ev.get("trace_class") or "").lower() in {"no_action_noop", "circuit_break"}:
        return True
    return False


def _event_is_rollback(ev: Mapping[str, Any]) -> bool:
    if ev.get("rolled_back") is True:
        return True
    if str(ev.get("event_type") or "").lower() in {"rollback", "worktree-rollback"}:
        return True
    raw = ev.get("raw_payload")
    if isinstance(raw, Mapping) and raw.get("rolled_back") is True:
        return True
    return False


def _event_action_signature(ev: Mapping[str, Any]) -> str:
    """Stable signature for identifying identical/repeated dead-end retry turns."""
    tname = str(ev.get("tool_name") or "")
    tinput = ev.get("tool_input")
    if isinstance(tinput, Mapping):
        tinput_s = json.dumps(tinput, sort_keys=True, ensure_ascii=False, default=str)[:400]
    else:
        tinput_s = str(tinput or "")[:400]
    etype = str(ev.get("event_type") or "")
    tkind = str(ev.get("turn_kind") or "")
    err = _event_is_error(ev)
    # Include short error hint so repeated identical failures cluster tightly
    err_sig = ""
    to = ev.get("tool_output")
    if err and to is not None:
        if isinstance(to, Mapping):
            err_sig = str(to.get("stderr") or to.get("stdout") or "")[:160]
        else:
            err_sig = str(to)[:160]
    basis = f"{etype}|{tkind}|{tname}|{int(err)}|{tinput_s}|{err_sig}"
    return hashlib.sha256(basis.encode("utf-8", "replace")).hexdigest()[:20]


def collapse_dead_end_loops(
    events: Sequence[Mapping[str, Any]],
    *,
    preserve_error_fix_pairs: bool = True,
    max_consecutive_repeats: int = 1,
) -> tuple[list[dict[str, Any]], LoopCollapseStats]:
    """Collapse reverted dead-ends and repeated error/no-action cycles deterministically."""
    stats = LoopCollapseStats()
    work: list[dict[str, Any]] = [copy.deepcopy(dict(e)) for e in events]
    if not work:
        return [], stats

    # Pass 1: Remove explicitly reverted dead-end spans (walk back through failed/no-action attempts)
    after_rollback: list[dict[str, Any]] = []
    in_rollback_span = False
    for ev in work:
        if _event_is_rollback(ev):
            removed_here = 0
            while after_rollback and (
                _event_is_error(after_rollback[-1]) or _event_is_no_action(after_rollback[-1])
            ):
                after_rollback.pop()
                removed_here += 1
            if not in_rollback_span:
                stats.reverted_spans_collapsed += 1
                stats.collapsed_loops += 1
                in_rollback_span = True
            stats.collapsed_events += removed_here + 1
            continue
        in_rollback_span = False
        after_rollback.append(ev)

    # Pass 2: Collapse consecutive runs of repeated failing or no-action turns
    out: list[dict[str, Any]] = []
    i = 0
    n = len(after_rollback)
    while i < n:
        ev = after_rollback[i]
        is_err = _event_is_error(ev)
        is_noop = _event_is_no_action(ev)
        if not (is_err or is_noop):
            out.append(ev)
            i += 1
            continue

        sig = _event_action_signature(ev)
        j = i + 1
        while j < n:
            nxt = after_rollback[j]
            nxt_err = _event_is_error(nxt)
            nxt_noop = _event_is_no_action(nxt)
            if is_noop and nxt_noop:
                j += 1
            elif is_err and nxt_err and _event_action_signature(nxt) == sig:
                j += 1
            else:
                break

        run_len = j - i
        has_subsequent_fix = (
            j < n
            and not _event_is_error(after_rollback[j])
            and not _event_is_no_action(after_rollback[j])
        )

        if run_len > max_consecutive_repeats:
            stats.collapsed_loops += 1
            if is_err and preserve_error_fix_pairs and has_subsequent_fix:
                # Keep the LAST failing attempt immediately before the successful fix!
                kept_err = after_rollback[j - 1]
                kept_err["_collapsed_prior_retries"] = run_len - 1
                out.append(kept_err)
                stats.collapsed_events += run_len - 1
                stats.preserved_error_fix_pairs += 1
            elif is_noop:
                # Drop dead-end wait-tax no-action bursts cleanly (keep 0 if followed by real action, else 1)
                keep_n = 0 if has_subsequent_fix else min(max_consecutive_repeats, 1)
                if keep_n:
                    out.extend(after_rollback[j - keep_n : j])
                stats.collapsed_events += run_len - keep_n
            else:
                keep_n = max(1, min(max_consecutive_repeats, run_len))
                out.extend(after_rollback[j - keep_n : j])
                stats.collapsed_events += run_len - keep_n
        else:
            if is_err and preserve_error_fix_pairs and has_subsequent_fix:
                stats.preserved_error_fix_pairs += 1
            out.extend(after_rollback[i:j])
        i = j

    # Pass 3: Collapse 2-step oscillating error/noop cycles (A, B, A, B -> keep last pair or drop redundant cycles)
    final: list[dict[str, Any]] = []
    idx = 0
    m = len(out)
    while idx < m:
        if idx + 3 < m:
            a1, b1 = out[idx], out[idx + 1]
            if (_event_is_error(a1) or _event_is_no_action(a1)) and (
                _event_is_error(b1) or _event_is_no_action(b1)
            ):
                pair_sig = (_event_action_signature(a1), _event_action_signature(b1))
                end = idx + 2
                cycles = 1
                while end + 1 < m:
                    cand_sig = (
                        _event_action_signature(out[end]),
                        _event_action_signature(out[end + 1]),
                    )
                    if cand_sig == pair_sig:
                        cycles += 1
                        end += 2
                    else:
                        break
                if cycles >= 2:
                    stats.collapsed_loops += 1
                    stats.collapsed_events += (cycles - 1) * 2
                    # Keep the final cycle pair (for context / repair transition)
                    final.append(out[end - 2])
                    final.append(out[end - 1])
                    idx = end
                    continue
        final.append(out[idx])
        idx += 1

    return final, stats


# ---------------------------------------------------------------------------
# Full Pipeline: clean_trace_events & clean_trace_file
# ---------------------------------------------------------------------------


def _scrub_obj_recursive(
    obj: Any,
    cfg: TraceCleanConfig,
    stats: TraceCleanStats,
) -> Any:
    if isinstance(obj, str):
        cleaned, c = secret_scrub(
            obj,
            workspace_roots=cfg.workspace_roots,
            home_dir=cfg.home_dir,
            scrub_pii=cfg.scrub_pii,
            scrub_paths=cfg.scrub_paths,
        )
        stats.scrubbed_secrets += c["secrets"]
        stats.scrubbed_pii += c["pii"]
        stats.scrubbed_paths += c["paths"]
        return cleaned
    if isinstance(obj, list):
        return [_scrub_obj_recursive(x, cfg, stats) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub_obj_recursive(v, cfg, stats) for k, v in obj.items()}
    return obj


def _extract_exit_code(ev: Mapping[str, Any]) -> int | None:
    for k in ("exit_code", "returncode"):
        val = ev.get(k)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    to = ev.get("tool_output")
    if isinstance(to, Mapping):
        for k in ("returncode", "exit_code"):
            val = to.get(k)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def clean_trace_events(
    events: Sequence[Mapping[str, Any]],
    config: TraceCleanConfig | None = None,
) -> TraceCleanResult:
    """Run all 6 deterministic cleaning stages over a list of trace/message dicts."""
    cfg = config or TraceCleanConfig()
    orig_list = [dict(e) for e in events]
    stats = TraceCleanStats(
        input_events=len(orig_list),
        orig_bytes=_json_byte_size(orig_list),
        orig_tokens_est=estimate_tokens(json.dumps(orig_list, ensure_ascii=False, default=str)),
    )

    # Stage 2 first (structural loop & rollback collapsing before per-field scrubbing/compaction)
    if cfg.collapse_loops:
        working, lstats = collapse_dead_end_loops(
            orig_list,
            preserve_error_fix_pairs=cfg.preserve_error_fix_pairs,
            max_consecutive_repeats=cfg.max_consecutive_repeats,
        )
        stats.collapsed_loops = lstats.collapsed_loops
        stats.collapsed_events = lstats.collapsed_events
        stats.reverted_spans_collapsed = lstats.reverted_spans_collapsed
        stats.preserved_error_fix_pairs = lstats.preserved_error_fix_pairs
    else:
        working = [copy.deepcopy(e) for e in orig_list]

    cleaned_events: list[dict[str, Any]] = []
    for ev in working:
        item = copy.deepcopy(ev)

        # Stage 1: scaffold_strip on text fields
        if cfg.scaffold_strip:
            for field_name in ("prompt_text", "assistant_text", "content", "system", "text"):
                val = item.get(field_name)
                if isinstance(val, str):
                    stripped, n_rem = scaffold_strip(val)
                    item[field_name] = stripped
                    stats.scaffold_blocks_stripped += n_rem
                elif isinstance(val, list):
                    new_parts = []
                    for part in val:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            p2 = dict(part)
                            st, n_rem = scaffold_strip(p2["text"])
                            p2["text"] = st
                            stats.scaffold_blocks_stripped += n_rem
                            if st or p2.get("type") != "text":
                                new_parts.append(p2)
                        else:
                            new_parts.append(part)
                    item[field_name] = new_parts

        # Stage 5: trim circular thinking before secret scrub
        if cfg.trim_thinking:
            for tkey in ("thinking", "reasoning_content", "reasoning"):
                tval = item.get(tkey)
                if isinstance(tval, str) and tval:
                    b_before = len(tval.encode("utf-8", "replace"))
                    trimmed, n_seg = trim_circular_thinking(
                        tval,
                        ngram_size=cfg.thinking_ngram_size,
                        max_ngram_repeats=cfg.thinking_max_ngram_repeats,
                        max_chars=cfg.thinking_max_chars,
                    )
                    item[tkey] = trimmed
                    stats.trimmed_thinking_segments += n_seg
                    b_after = len(trimmed.encode("utf-8", "replace"))
                    if b_before > b_after:
                        stats.thinking_bytes_saved += b_before - b_after

        # Stage 4: compact giant tool outputs
        if cfg.compact_outputs and "tool_output" in item and item["tool_output"] is not None:
            comp_out, did_comp, saved_b = compact_tool_output(
                item["tool_output"],
                max_chars=cfg.max_tool_output_chars,
                head_chars=cfg.tool_head_chars,
                tail_chars=cfg.tool_tail_chars,
                exit_code=_extract_exit_code(item),
            )
            item["tool_output"] = comp_out
            if did_comp:
                stats.compacted_tool_outputs += 1
                stats.tool_output_bytes_saved += saved_b

        # Also compact chat-style `role == "tool"` messages with huge `content`
        if (
            cfg.compact_outputs
            and item.get("role") == "tool"
            and isinstance(item.get("content"), str)
            and len(item["content"]) > cfg.max_tool_output_chars
        ):
            comp_s, did_comp, saved_b = compact_tool_output(
                item["content"],
                max_chars=cfg.max_tool_output_chars,
                head_chars=cfg.tool_head_chars,
                tail_chars=cfg.tool_tail_chars,
                exit_code=_extract_exit_code(item),
            )
            item["content"] = comp_s
            if did_comp:
                stats.compacted_tool_outputs += 1
                stats.tool_output_bytes_saved += saved_b

        # Stage 3: secret/PII/absolute-path scrub recursively across the whole event
        if cfg.secret_scrub:
            item = _scrub_obj_recursive(item, cfg, stats)

        cleaned_events.append(item)

    stats.output_events = len(cleaned_events)
    stats.cleaned_bytes = _json_byte_size(cleaned_events)
    stats.bytes_saved = max(0, stats.orig_bytes - stats.cleaned_bytes)
    stats.compression_ratio = (
        round(stats.cleaned_bytes / float(stats.orig_bytes), 4)
        if stats.orig_bytes > 0
        else 1.0
    )
    stats.cleaned_tokens_est = estimate_tokens(
        json.dumps(cleaned_events, ensure_ascii=False, default=str)
    )
    stats.tokens_saved_est = max(0, stats.orig_tokens_est - stats.cleaned_tokens_est)
    return TraceCleanResult(events=cleaned_events, stats=stats)


def load_trace_events_file(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load events from `.jsonl` or `.json` (list or `{'events': [...]}`)."""
    raw = path.read_text(encoding="utf-8")
    stripped = raw.strip()
    if not stripped:
        return [], "jsonl"
    if path.suffix.lower() == ".json" or stripped.startswith("["):
        obj = json.loads(stripped)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)], "json_list"
        if isinstance(obj, dict) and isinstance(obj.get("events"), list):
            return [x for x in obj["events"] if isinstance(x, dict)], "json_obj"
        if isinstance(obj, dict):
            return [obj], "json_single"
        raise ValueError(f"Unsupported JSON trace structure in {path}")

    events: list[dict[str, Any]] = []
    for line in stripped.splitlines():
        ln = line.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        if isinstance(obj, dict):
            events.append(obj)
    return events, "jsonl"


def clean_trace_file(
    in_path: Path,
    out_path: Path,
    config: TraceCleanConfig | None = None,
) -> TraceCleanResult:
    """Clean a `.jsonl` or `.json` trace file and write cleaned output deterministically."""
    events, fmt = load_trace_events_file(in_path)
    res = clean_trace_events(events, config=config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".json":
        out_path.write_text(
            json.dumps(res.events, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        lines = [json.dumps(ev, ensure_ascii=False) for ev in res.events]
        out_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return res


__all__ = [
    "LoopCollapseStats",
    "TraceCleanConfig",
    "TraceCleanResult",
    "TraceCleanStats",
    "clean_trace_events",
    "clean_trace_file",
    "collapse_dead_end_loops",
    "compact_tool_output",
    "estimate_tokens",
    "load_trace_events_file",
    "scaffold_strip",
    "secret_scrub",
    "trim_circular_thinking",
]

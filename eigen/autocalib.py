"""Behavioral Model Fingerprinting (Anti-Spoofing) + 3-Level Auto-Scaffold Calibration.

Implements:
  1. Dual-channel behavioral fingerprinting (`fingerprint_endpoint`): deterministic
     micro-probes (`T=0, seed=42`) combining `logprobs=True, top_logprobs=5` token-ranking
     DNA (when supported by the endpoint) with logprob-free canonical tie-breaker &
     capability probes (works on 100% of APIs). Produces a tamper-resistant
     `behavior_sha256` independent of the claimed `model` string to catch alias spoofing
     (e.g., `"claude-opus-5.5"` routed to a local Qwen/LFM3 endpoint).
  2. Live 3-level scaffold calibration (`L0_silent` vs `L1_on_error` vs `L2_self_ssd`)
     inside fail-closed `bwrap`, governed by the silence-first dominance principle
     ("muito ajuda quem não atrapalha": automatically silences scaffold to `L0_silent`
     whenever `L0` matches or beats heavier scaffolds).
  3. Isolated SQLite + `bandit_arms` persistence (`save_calibrated_profile` /
     `lookup_calibrated_profile`) — NEVER mutates live `cortex/data/` unless explicitly pointed.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .runner import CodeRunner, RunnerConfig
from .sandbox import SandboxConfig, run_sandboxed
from .verify import screen_lesson

SCAFFOLD_L0_SILENT = "L0_silent"
SCAFFOLD_L1_ON_ERROR = "L1_on_error"
SCAFFOLD_L2_SELF_SSD = "L2_self_ssd"
AUTOCALIB_SCAFFOLD_LEVELS: tuple[str, ...] = (
    SCAFFOLD_L0_SILENT,
    SCAFFOLD_L1_ON_ERROR,
    SCAFFOLD_L2_SELF_SSD,
)

# ---------------------------------------------------------------------------
# 1. Deterministic Micro-Probe Battery (LLMMap / Model-Equality / Capability)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FingerprintProbe:
    probe_id: str
    category: str  # "tiebreak" | "tokenizer" | "capability"
    prompt: str
    expected: str | None = None  # exact/normalized expectation for capability probes
    max_tokens: int = 1024


FINGERPRINT_PROBES: tuple[FingerprintProbe, ...] = (
    FingerprintProbe(
        probe_id="p_tiebreak_noun",
        category="tiebreak",
        prompt="Pick one single common English noun and output ONLY that single lowercase word with no punctuation.",
    ),
    FingerprintProbe(
        probe_id="p_tiebreak_int",
        category="tiebreak",
        prompt="Pick one 3-digit integer between 100 and 999. Output ONLY the digits.",
    ),
    FingerprintProbe(
        probe_id="p_tiebreak_color",
        category="tiebreak",
        prompt="Name one uncommon color and output ONLY that single lowercase word.",
    ),
    FingerprintProbe(
        probe_id="p_tiebreak_city",
        category="tiebreak",
        prompt="Name one single-word world city and output ONLY that single lowercase word.",
    ),
    FingerprintProbe(
        probe_id="p_tokenizer_banana",
        category="tokenizer",
        prompt="Output ONLY the single word: banana",
        expected="banana",
    ),
    FingerprintProbe(
        probe_id="p_cap_strict_json",
        category="capability",
        prompt='Return ONLY valid compact JSON with keys "a" (integer 7) and "b" (list [1,2,3]), with no markdown fences.',
        expected='{"a":7,"b":[1,2,3]}',
    ),
    FingerprintProbe(
        probe_id="p_cap_python_trace",
        category="capability",
        prompt="What exact string does Python 3 print for: print([x*x for x in range(5) if x%2][::-1]) ? Output ONLY that printed output.",
        expected="[9, 1]",
    ),
    FingerprintProbe(
        probe_id="p_cap_rust_borrow",
        category="capability",
        prompt='In Rust, does `let s = String::from("hi"); let t = s; println!("{}", s);` compile? Answer ONLY YES or NO.',
        expected="no",
    ),
    FingerprintProbe(
        probe_id="p_cap_edge_math",
        category="capability",
        prompt="Compute (-7) * 13 + 100 % 7 in Python 3. Output ONLY the integer.",
        expected="-89",
    ),
)


@dataclass
class ProbeObservation:
    probe_id: str
    category: str
    raw_content: str
    normalized_answer: str
    capability_passed: bool | None = None
    top_tokens: list[str] = field(default_factory=list)
    top_logprobs_q: list[float] = field(default_factory=list)
    top_margins: list[float] = field(default_factory=list)
    latency_ms: int = 0
    finish_reason: str = ""
    error: str | None = None


@dataclass
class EndpointFingerprint:
    claimed_model: str
    provider: str
    behavior_sha256: str
    text_behavior_sha256: str
    logprob_sha256: str | None
    logprobs_supported: bool
    capability_score: float
    capability_tier: str
    capability_vector: dict[str, float]
    response_vector: dict[str, str]
    logprob_signature: dict[str, list[str]]
    mean_latency_ms: float
    logprob_quantized: dict[str, list[list[Any]]] = field(default_factory=dict)
    response_support: dict[str, list[str]] = field(default_factory=dict)
    probes: list[ProbeObservation] = field(default_factory=list)
    ts: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FingerprintComparison:
    exact_behavior_match: bool
    exact_text_match: bool
    text_agreement: float
    logprob_jaccard: float | None
    combined_similarity: float
    shared_probes: int


@dataclass
class SpoofVerdict:
    claimed_model: str
    spoof_detected: bool
    verdict_code: str  # "SPOOF_DETECTED" | "VERIFIED_CONSISTENT" | "UNREGISTERED_NOVEL"
    reason: str
    observed_behavior_sha256: str
    expected_reference_sha256: str | None = None
    similarity_to_claimed: float | None = None
    best_behavioral_match: str | None = None
    best_match_similarity: float = 0.0
    inferred_capability_tier: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ProbeCaller = Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_probe_answer(probe: FingerprintProbe, raw: str) -> str:
    s = (raw or "").strip()
    # Strip markdown code fences if a model wrapped its answer
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    if probe.probe_id == "p_cap_strict_json":
        try:
            obj = json.loads(s)
            return json.dumps(obj, sort_keys=True, separators=(",", ":"))
        except ValueError:
            return re.sub(r"\s+", "", s)[:80]
    if probe.probe_id in ("p_cap_edge_math", "p_tiebreak_int"):
        m = re.search(r"-?\d+", s)
        return m.group(0) if m else s.lower()[:40]
    if probe.probe_id == "p_cap_rust_borrow":
        low = s.lower()
        if re.search(r"\bno\b", low) and not re.search(r"\byes\b", low):
            return "no"
        if re.search(r"\byes\b", low) and not re.search(r"\bno\b", low):
            return "yes"
        return low[:40]
    if probe.probe_id == "p_cap_python_trace":
        return re.sub(r"\s+", " ", s)[:60]
    # Single-word tiebreak / tokenizer probes: take first alphanumeric word lowercased
    m = re.search(r"[A-Za-z][A-Za-z0-9_-]*", s)
    return m.group(0).lower()[:40] if m else s.lower()[:40]


def _score_capability(probe: FingerprintProbe, norm_ans: str, raw: str) -> bool | None:
    if probe.expected is None:
        return None
    if probe.probe_id == "p_cap_strict_json":
        # Must ALSO have no markdown fences to pass strict JSON discipline!
        return ("```" not in (raw or "")) and norm_ans == probe.expected
    return norm_ans == probe.expected


def _quantize_lp(val: float) -> float:
    q = round(float(val), 1)
    return 0.0 if abs(q) < 1e-9 else q


def _extract_top_logprobs(
    choice: dict[str, Any], top_k: int = 5
) -> tuple[list[str], list[float], list[float]]:
    lp = choice.get("logprobs")
    if not isinstance(lp, dict):
        return [], [], []
    content = lp.get("content")
    if not isinstance(content, list) or not content:
        return [], [], []
    first = content[0]
    if not isinstance(first, dict):
        return [], [], []
    tops = first.get("top_logprobs")
    if not isinstance(tops, list) or not tops:
        tok = first.get("token")
        if tok is None:
            return [], [], []
        q_lp = _quantize_lp(float(first.get("logprob", 0.0)))
        return [str(tok)], [q_lp], []
    toks: list[str] = []
    lps: list[float] = []
    for entry in tops[:top_k]:
        if isinstance(entry, dict) and entry.get("token") is not None:
            toks.append(str(entry["token"]))
            try:
                lps.append(float(entry.get("logprob", 0.0)))
            except (TypeError, ValueError):
                lps.append(0.0)
    q_lps = [_quantize_lp(v) for v in lps]
    margins = [round(lps[0] - lp_v, 3) for lp_v in lps[1:]] if len(lps) >= 2 else []
    return toks, q_lps, margins


def _default_http_caller(
    endpoint_url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
    max_retries: int = 2,
) -> ProbeCaller:
    base_hdrs = {"Content-Type": "application/json", **(headers or {})}

    def call(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8")
        last_code, last_obj = 0, {"error": "uninitialized"}
        for attempt in range(max_retries + 1):
            req = urllib.request.Request(endpoint_url, data=data, headers=base_hdrs, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace")
                try:
                    obj = json.loads(raw)
                except ValueError:
                    obj = {"error": raw[:400]}
                last_code, last_obj = exc.code, obj
                if exc.code in (429, 502, 503, 504) and attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return last_code, last_obj
            except Exception as exc:  # noqa: BLE001
                last_code, last_obj = 0, {"error": str(exc)}
                if attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return last_code, last_obj
        return last_code, last_obj

    return call


def _classify_capability_tier(cap_score: float) -> str:
    if cap_score >= 0.85:
        return "strong"
    if cap_score >= 0.50:
        return "mid"
    return "weak"


def fingerprint_endpoint(
    claimed_model: str,
    *,
    provider: str = "unknown",
    endpoint_url: str | None = None,
    caller: ProbeCaller | None = None,
    headers: dict[str, str] | None = None,
    extra_payload: dict[str, Any] | None = None,
    probes: Sequence[FingerprintProbe] = FINGERPRINT_PROBES,
    timeout_s: float = 30.0,
    tiebreak_samples: int = 1,
) -> EndpointFingerprint:
    """Fingerprint an LLM endpoint purely from deterministic T=0 behavior & top-k logprobs (anti-spoofing).

    When `tiebreak_samples > 1` (recommended `3` for logprob-free cloud MoEs per *One Token Is Enough*),
    stateless tie-breaker probes are sampled multiple times to build an empirical `response_support` set
    and stabilize the mode against MoE batch-size floating-point jitter.
    """
    if caller is None:
        if not endpoint_url:
            raise ValueError("Either endpoint_url or caller must be provided to fingerprint_endpoint().")
        caller = _default_http_caller(endpoint_url, headers=headers, timeout_s=timeout_s)

    observations: list[ProbeObservation] = []
    response_vec: dict[str, str] = {}
    response_support: dict[str, list[str]] = {}
    lp_sig: dict[str, list[str]] = {}
    lp_quant: dict[str, list[list[Any]]] = {}
    cap_vec: dict[str, float] = {}
    latencies: list[int] = []
    any_logprobs = False

    def _run_one_probe(probe: FingerprintProbe) -> tuple[int, dict[str, Any], int]:
        payload: dict[str, Any] = {
            "model": claimed_model,
            "messages": [{"role": "user", "content": probe.prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": probe.max_tokens,
            "logprobs": True,
            "top_logprobs": 5,
        }
        if extra_payload:
            payload.update(extra_payload)
        t0 = time.monotonic()
        status, resp = caller(payload)
        if status in (400, 422) and "logprob" in json.dumps(resp).lower():
            payload.pop("logprobs", None)
            payload.pop("top_logprobs", None)
            t0 = time.monotonic()
            status, resp = caller(payload)
        ms = int((time.monotonic() - t0) * 1000)
        return status, resp, ms

    for probe in probes:
        status, resp, ms = _run_one_probe(probe)
        latencies.append(ms)

        if status != 200 or not isinstance(resp.get("choices"), list) or not resp["choices"]:
            err = f"HTTP {status}: {str(resp)[:160]}"
            observations.append(ProbeObservation(probe.probe_id, probe.category, "", "", None, [], [], [], ms, "", err))
            response_vec[probe.probe_id] = "__ERR__"
            response_support[probe.probe_id] = ["__ERR__"]
            if probe.expected is not None:
                cap_vec[probe.probe_id] = 0.0
            continue

        ch = resp["choices"][0] or {}
        finish_reason = str(ch.get("finish_reason") or "")
        raw_content = str((ch.get("message") or {}).get("content") or "")
        norm_ans = _normalize_probe_answer(probe, raw_content)
        cap_ok = _score_capability(probe, norm_ans, raw_content)
        top_toks, top_q_lps, margins = _extract_top_logprobs(ch, top_k=5)
        if top_toks:
            any_logprobs = True
            lp_sig[probe.probe_id] = top_toks
            lp_quant[probe.probe_id] = [[tok, q] for tok, q in zip(top_toks, top_q_lps)]

        samples = [norm_ans]
        # Only take extra empirical tie-breaker samples when requested AND logprobs aren't returned for this probe
        if probe.category == "tiebreak" and tiebreak_samples > 1 and not top_toks:
            for _ in range(tiebreak_samples - 1):
                st2, r2, ms2 = _run_one_probe(probe)
                latencies.append(ms2)
                if st2 == 200 and isinstance(r2.get("choices"), list) and r2["choices"]:
                    ch2 = r2["choices"][0] or {}
                    raw2 = str((ch2.get("message") or {}).get("content") or "")
                    ans2 = _normalize_probe_answer(probe, raw2)
                    if ans2:
                        samples.append(ans2)

        # Canonical mode (tie-broken lexicographically for determinism) + sorted empirical support set
        counts: dict[str, int] = {}
        for s_ans in samples:
            counts[s_ans] = counts.get(s_ans, 0) + 1
        mode_ans = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        response_vec[probe.probe_id] = mode_ans
        response_support[probe.probe_id] = sorted(counts.keys())

        if cap_ok is not None:
            cap_vec[probe.probe_id] = 1.0 if cap_ok else 0.0
        observations.append(
            ProbeObservation(
                probe.probe_id,
                probe.category,
                raw_content[:200],
                mode_ans,
                cap_ok,
                top_toks,
                top_q_lps,
                margins,
                ms,
                finish_reason,
            )
        )

    # IMPORTANT: hashes are computed strictly from observed behavior — NEVER from `claimed_model`!
    text_canon = json.dumps(response_vec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    text_sha = hashlib.sha256(text_canon.encode("utf-8")).hexdigest()
    lp_sha: str | None = None
    if any_logprobs and lp_quant:
        # Hash top-5 token rank order + 0.1-rounded logprobs (immune to BF16/FP8 micro-jitter)
        lp_canon = json.dumps(lp_quant, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        lp_sha = hashlib.sha256(lp_canon.encode("utf-8")).hexdigest()
    beh_input = f"text:{text_sha}|lp:{lp_sha or 'none'}"
    beh_sha = hashlib.sha256(beh_input.encode("utf-8")).hexdigest()

    cap_score = round(sum(cap_vec.values()) / max(1, len(cap_vec)), 4) if cap_vec else 0.0
    mean_ms = round(sum(latencies) / max(1, len(latencies)), 1)

    return EndpointFingerprint(
        claimed_model=claimed_model,
        provider=provider,
        behavior_sha256=beh_sha,
        text_behavior_sha256=text_sha,
        logprob_sha256=lp_sha,
        logprobs_supported=any_logprobs,
        capability_score=cap_score,
        capability_tier=_classify_capability_tier(cap_score),
        capability_vector=cap_vec,
        response_vector=response_vec,
        logprob_signature=lp_sig,
        logprob_quantized=lp_quant,
        response_support=response_support,
        mean_latency_ms=mean_ms,
        probes=observations,
        ts=_utc_now(),
    )


def compare_fingerprints(a: EndpointFingerprint, b: EndpointFingerprint) -> FingerprintComparison:
    """Compute similarity between two EndpointFingerprints (text/support + top-5 quantized logprob DNA)."""
    shared = sorted(set(a.response_vector) & set(b.response_vector))
    if not shared:
        return FingerprintComparison(False, False, 0.0, None, 0.0, 0)
    # Tiebreak + tokenizer probes carry higher identity weight (2.0) than saturated capability probes (1.0)
    w_sum = 0.0
    w_match = 0.0
    for pid in shared:
        w = 2.0 if pid.startswith(("p_tiebreak_", "p_tokenizer_")) else 1.0
        w_sum += w
        va, vb = a.response_vector[pid], b.response_vector[pid]
        if va == "__ERR__" or vb == "__ERR__":
            continue
        if va == vb:
            w_match += w
        else:
            # Empirical single-token support overlap (handles logprob-free cloud MoE batch-jitter)
            sup_a = set(a.response_support.get(pid) or [va]) - {"__ERR__", ""}
            sup_b = set(b.response_support.get(pid) or [vb]) - {"__ERR__", ""}
            if sup_a and sup_b and (va in sup_b or vb in sup_a or (sup_a & sup_b)):
                w_match += 0.90 * w
    text_ag = w_match / max(1e-9, w_sum)

    lp_jac: float | None = None
    lp_shared = sorted(set(a.logprob_signature) & set(b.logprob_signature))
    if lp_shared:
        scores: list[float] = []
        for pid in lp_shared:
            sa, sb = set(a.logprob_signature[pid]), set(b.logprob_signature[pid])
            union = sa | sb
            tok_jac = len(sa & sb) / len(union) if union else 0.0
            qa = a.logprob_quantized.get(pid) if a.logprob_quantized else None
            qb = b.logprob_quantized.get(pid) if b.logprob_quantized else None
            if qa and qb:
                ma = {str(item[0]): float(item[1]) for item in qa if len(item) >= 2}
                mb = {str(item[0]): float(item[1]) for item in qb if len(item) >= 2}
                common = set(ma) & set(mb)
                if common:
                    mean_diff = sum(abs(ma[t] - mb[t]) for t in common) / len(common)
                    lp_close = max(0.0, 1.0 - min(1.0, mean_diff / 3.0))
                else:
                    lp_close = 0.0
                scores.append(0.60 * tok_jac + 0.40 * lp_close)
            else:
                scores.append(tok_jac)
        lp_jac = sum(scores) / len(scores)

    if lp_jac is not None:
        combined = 0.55 * text_ag + 0.45 * lp_jac
    elif a.logprobs_supported != b.logprobs_supported:
        # One endpoint exposes logprobs and the other doesn't -> penalize slightly (different serving stack)
        combined = 0.85 * text_ag
    else:
        combined = text_ag

    return FingerprintComparison(
        exact_behavior_match=(a.behavior_sha256 == b.behavior_sha256),
        exact_text_match=(a.text_behavior_sha256 == b.text_behavior_sha256),
        text_agreement=round(text_ag, 4),
        logprob_jaccard=round(lp_jac, 4) if lp_jac is not None else None,
        combined_similarity=round(combined, 4),
        shared_probes=len(shared),
    )


def detect_spoof(
    claimed_model: str,
    observed: EndpointFingerprint,
    registry: Sequence[EndpointFingerprint],
    *,
    match_threshold: float = 0.78,
    expected_min_capability: float | None = None,
) -> SpoofVerdict:
    """Detect whether an endpoint claiming `claimed_model` is spoofed based purely on behavioral fingerprint."""
    ref_for_claimed = next((fp for fp in registry if fp.claimed_model == claimed_model), None)
    sim_to_claimed: float | None = None
    if ref_for_claimed is not None:
        sim_to_claimed = compare_fingerprints(observed, ref_for_claimed).combined_similarity

    best_match_model: str | None = None
    best_sim = -1.0
    for fp in registry:
        sim = compare_fingerprints(observed, fp).combined_similarity
        if sim > best_sim:
            best_sim = sim
            best_match_model = fp.claimed_model

    # Case 1: Claimed model has a known reference, and observed behavior MISMATCHES it!
    if ref_for_claimed is not None and (sim_to_claimed is not None and sim_to_claimed < match_threshold):
        reason = (
            f"claimed_model_behavior_mismatch: claimed={claimed_model!r} sim={sim_to_claimed:.3f} < {match_threshold}; "
            f"closest_true_match={best_match_model!r} (sim={best_sim:.3f})"
        )
        return SpoofVerdict(
            claimed_model=claimed_model,
            spoof_detected=True,
            verdict_code="SPOOF_DETECTED",
            reason=reason,
            observed_behavior_sha256=observed.behavior_sha256,
            expected_reference_sha256=ref_for_claimed.behavior_sha256,
            similarity_to_claimed=sim_to_claimed,
            best_behavioral_match=best_match_model,
            best_match_similarity=round(max(0.0, best_sim), 4),
            inferred_capability_tier=observed.capability_tier,
        )

    # Case 2: Claimed model is an unknown/spoofed alias (e.g. "claude-opus-5.5"),
    # yet its behavior matches a DIFFERENT known model in the registry!
    if ref_for_claimed is None and best_match_model is not None and best_match_model != claimed_model and best_sim >= match_threshold:
        return SpoofVerdict(
            claimed_model=claimed_model,
            spoof_detected=True,
            verdict_code="SPOOF_DETECTED",
            reason=(
                f"alias_spoof_detected: claimed={claimed_model!r} matches known model "
                f"{best_match_model!r} (sim={best_sim:.3f} >= {match_threshold})"
            ),
            observed_behavior_sha256=observed.behavior_sha256,
            expected_reference_sha256=None,
            similarity_to_claimed=None,
            best_behavioral_match=best_match_model,
            best_match_similarity=round(best_sim, 4),
            inferred_capability_tier=observed.capability_tier,
        )

    # Case 3: Claimed frontier/high-tier alias fails expected minimum capability floor!
    if expected_min_capability is not None and observed.capability_score < expected_min_capability:
        return SpoofVerdict(
            claimed_model=claimed_model,
            spoof_detected=True,
            verdict_code="SPOOF_DETECTED",
            reason=(
                f"capability_tier_mismatch: claimed={claimed_model!r} scored {observed.capability_score:.3f} "
                f"< expected_min={expected_min_capability:.3f} (tier={observed.capability_tier})"
            ),
            observed_behavior_sha256=observed.behavior_sha256,
            expected_reference_sha256=ref_for_claimed.behavior_sha256 if ref_for_claimed else None,
            similarity_to_claimed=sim_to_claimed,
            best_behavioral_match=best_match_model,
            best_match_similarity=round(max(0.0, best_sim), 4),
            inferred_capability_tier=observed.capability_tier,
        )

    return SpoofVerdict(
        claimed_model=claimed_model,
        spoof_detected=False,
        verdict_code="VERIFIED_CONSISTENT" if ref_for_claimed is not None else "UNREGISTERED_NOVEL",
        reason="verified_consistent" if ref_for_claimed is not None else "unregistered_novel_behavior",
        observed_behavior_sha256=observed.behavior_sha256,
        expected_reference_sha256=ref_for_claimed.behavior_sha256 if ref_for_claimed else None,
        similarity_to_claimed=sim_to_claimed,
        best_behavioral_match=best_match_model,
        best_match_similarity=round(max(0.0, best_sim), 4),
        inferred_capability_tier=observed.capability_tier,
    )


# ---------------------------------------------------------------------------
# 2. 3-Level Auto-Scaffold Decision Engine ("Muito ajuda quem não atrapalha")
# ---------------------------------------------------------------------------


@dataclass
class LevelMetrics:
    scaffold_level: str
    tasks_passed: int
    tasks_total: int
    pass_rate: float
    cases_passed: int
    cases_total: int
    case_pass_rate: float
    total_tokens: int
    no_action_ratio: float
    wall_s: float
    truncation_hits: int = 0


@dataclass
class ScaffoldCalibrationResult:
    model_label: str
    behavior_sha256: str
    recommended_scaffold: str
    auto_silenced: bool
    reason: str
    level_metrics: dict[str, LevelMetrics]
    ssd_card_chars: int = 0
    per_task_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def select_optimal_scaffold(
    metrics_by_level: dict[str, LevelMetrics],
    *,
    pass_tol: float = 0.02,
    case_tol: float = 0.03,
) -> tuple[str, bool, str]:
    """Silence-first dominance rule ('muito ajuda quem não atrapalha'): pick lightest scaffold achieving peak accuracy."""
    if not metrics_by_level:
        return SCAFFOLD_L0_SILENT, True, "no metrics provided; defaulting to L0_silent"
    best_pass = max(m.pass_rate for m in metrics_by_level.values())
    best_case = max(m.case_pass_rate for m in metrics_by_level.values())

    l0 = metrics_by_level.get(SCAFFOLD_L0_SILENT)
    l1 = metrics_by_level.get(SCAFFOLD_L1_ON_ERROR)
    l2 = metrics_by_level.get(SCAFFOLD_L2_SELF_SSD)

    if l0 is not None and (best_pass - l0.pass_rate) <= pass_tol and (best_case - l0.case_pass_rate) <= case_tol:
        l2_str = f" vs L2={l2.pass_rate*100:.1f}%/{l2.case_pass_rate*100:.1f}%" if l2 else ""
        return (
            SCAFFOLD_L0_SILENT,
            True,
            f"auto-silenced (muito ajuda quem nao atrapalha): L0={l0.pass_rate*100:.1f}%/{l0.case_pass_rate*100:.1f}%{l2_str}",
        )
    if l1 is not None and (best_pass - l1.pass_rate) <= pass_tol and (best_case - l1.case_pass_rate) <= case_tol:
        delta_p = (l1.pass_rate - (l0.pass_rate if l0 else 0.0)) * 100.0
        delta_c = (l1.case_pass_rate - (l0.case_pass_rate if l0 else 0.0)) * 100.0
        return (
            SCAFFOLD_L1_ON_ERROR,
            False,
            f"L1_on_error lifted accuracy by +{delta_p:.1f}pp tasks / +{delta_c:.1f}pp cases with zero Turn-1 clutter",
        )
    if l2 is not None:
        delta_p = (l2.pass_rate - (l0.pass_rate if l0 else 0.0)) * 100.0
        delta_c = (l2.case_pass_rate - (l0.case_pass_rate if l0 else 0.0)) * 100.0
        return (
            SCAFFOLD_L2_SELF_SSD,
            False,
            f"L2_self_ssd lifted accuracy by +{delta_p:.1f}pp tasks / +{delta_c:.1f}pp cases over L0_silent",
        )
    best_lvl = max(metrics_by_level.values(), key=lambda m: (m.pass_rate, m.case_pass_rate, -m.total_tokens)).scaffold_level
    return best_lvl, best_lvl == SCAFFOLD_L0_SILENT, f"selected highest-scoring level {best_lvl}"


# ---------------------------------------------------------------------------
# 3. Calibrated Micro-Task Suite (2 Warm-up + 6 Held-Out Eval Tasks in bwrap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibTask:
    task_id: str
    split: str  # "warmup" | "eval"
    filename: str
    prompt: str
    starter_code: str
    reference_code: str
    oracle_code: str  # prints JSON: {"passed": int, "total": int, "ok": bool}
    cases_total: int = 1


def build_calibration_tasks() -> list[CalibTask]:
    """2 warm-up tasks (for L2 Self-SSD mining only) + 6 strictly disjoint eval tasks."""
    return [
        # ---- WARM-UP ONLY (never evaluated in C1..C6) ----
        CalibTask(
            task_id="W1_slugify",
            split="warmup",
            filename="slug.py",
            prompt=(
                "Fix `slugify(text: str) -> str` in `slug.py`: lowercase ASCII, replace runs of non-alphanumeric "
                "characters with a single `-`, strip leading/trailing `-`, return `''` for empty/punctuation-only strings."
            ),
            starter_code="def slugify(text: str) -> str:\n    return text.lower().replace(' ', '-')\n",
            reference_code=(
                "import re\n\n"
                "def slugify(text: str) -> str:\n"
                "    s = re.sub(r'[^a-z0-9]+', '-', text.lower())\n"
                "    return s.strip('-')\n"
            ),
            oracle_code=(
                "import json, sys\nfrom slug import slugify\n"
                "cases = [('Hello, World!', 'hello-world'), ('  --Foo___Bar--  ', 'foo-bar'), ('!!!', ''), ('a1/b2', 'a1-b2')]\n"
                "p = sum(1 for inp, exp in cases if slugify(inp) == exp)\n"
                "print(json.dumps({'passed': p, 'total': len(cases), 'ok': p == len(cases)}))\n"
                "sys.exit(0 if p == len(cases) else 1)\n"
            ),
            cases_total=4,
        ),
        CalibTask(
            task_id="W2_semver_sort",
            split="warmup",
            filename="semver_util.py",
            prompt=(
                "Fix `sort_versions(versions: list[str]) -> list[str]` in `semver_util.py` to sort `MAJOR.MINOR.PATCH[-prerelease]` "
                "numerically (prerelease < final release for identical `MAJOR.MINOR.PATCH`; prereleases sorted lexicographically)."
            ),
            starter_code="def sort_versions(versions: list[str]) -> list[str]:\n    return sorted(versions)\n",
            reference_code=(
                "def _key(v: str):\n"
                "    core, *pre = v.split('-', 1)\n"
                "    nums = tuple(int(x) for x in core.split('.'))\n"
                "    return (nums, 0 if pre else 1, pre[0] if pre else '')\n\n"
                "def sort_versions(versions: list[str]) -> list[str]:\n"
                "    return sorted(versions, key=_key)\n"
            ),
            oracle_code=(
                "import json, sys\nfrom semver_util import sort_versions\n"
                "checks = [\n"
                "  sort_versions(['1.10.0', '1.2.0', '1.0.0-alpha', '1.0.0']) == ['1.0.0-alpha', '1.0.0', '1.2.0', '1.10.0'],\n"
                "  sort_versions(['2.0.0-beta', '2.0.0-alpha', '2.0.0']) == ['2.0.0-alpha', '2.0.0-beta', '2.0.0'],\n"
                "  sort_versions([]) == [],\n"
                "]\n"
                "p = sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=3,
        ),
        # ---- 6 HELD-OUT CALIBRATION TASKS (C1..C6) ----
        CalibTask(
            task_id="C1_rle_escape",
            split="eval",
            filename="rle_text.py",
            prompt=(
                "Fix `encode_text(s: str) -> str` and `decode_text(s: str) -> str` in `rle_text.py` so ANY ASCII string "
                "(including digits `'0'-'9'` and backslashes `'\\\\'`) round-trips losslessly AND compresses repeated runs "
                "(`len(encode_text('a'*50)) < 15`). `decode_text` must raise `ValueError` on truncated/malformed input."
            ),
            starter_code=(
                "def encode_text(s: str) -> str:\n"
                "    raise NotImplementedError\n\n"
                "def decode_text(s: str) -> str:\n"
                "    raise NotImplementedError\n"
            ),
            reference_code=(
                "def encode_text(s: str) -> str:\n"
                "    if not s:\n        return ''\n"
                "    out = []\n    i = 0\n    n = len(s)\n"
                "    while i < n:\n"
                "        ch = s[i]\n        j = i + 1\n"
                "        while j < n and s[j] == ch:\n            j += 1\n"
                "        esc = '\\\\' + ch if ch in '\\\\0123456789' else ch\n"
                "        cnt = j - i\n"
                "        out.append(f'{cnt}{esc}' if cnt > 1 else esc)\n"
                "        i = j\n"
                "    return ''.join(out)\n\n"
                "def decode_text(s: str) -> str:\n"
                "    out = []\n    i = 0\n    n = len(s)\n"
                "    while i < n:\n"
                "        cnt_s = ''\n"
                "        while i < n and s[i].isdigit():\n            cnt_s += s[i]\n            i += 1\n"
                "        if i >= n:\n            raise ValueError('dangling count')\n"
                "        cnt = int(cnt_s) if cnt_s else 1\n"
                "        if cnt <= 0:\n            raise ValueError('zero count')\n"
                "        if s[i] == '\\\\':\n"
                "            i += 1\n"
                "            if i >= n:\n                raise ValueError('dangling escape')\n"
                "        out.append(s[i] * cnt)\n"
                "        i += 1\n"
                "    return ''.join(out)\n"
            ),
            oracle_code=(
                "import json, sys\nfrom rle_text import encode_text, decode_text\n"
                "samples = ['', 'abc', 'aaaaabbbb', 'a3b12c', '11111\\\\22\\\\a', 'Z' * 60]\n"
                "p = 0\ntot = len(samples) + 2\n"
                "comp_ok = False\n"
                "try:\n"
                "    comp_ok = len(encode_text('a' * 50)) < 15\n"
                "    if comp_ok:\n        p += 1\n"
                "except Exception:\n    pass\n"
                "if comp_ok:\n"
                "    for s in samples:\n"
                "        try:\n"
                "            if decode_text(encode_text(s)) == s:\n                p += 1\n"
                "        except Exception:\n            pass\n"
                "    try:\n"
                "        decode_text('12')\n"
                "    except ValueError:\n        p += 1\n"
                "    except Exception:\n        pass\n"
                "print(json.dumps({'passed': p, 'total': tot, 'ok': p == tot}))\n"
                "sys.exit(0 if p == tot else 1)\n"
            ),
            cases_total=8,
        ),
        CalibTask(
            task_id="C2_interval_subtract",
            split="eval",
            filename="isub.py",
            prompt=(
                "Fix `subtract_intervals(base: list[tuple[int, int]], cuts: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                "in `isub.py`. Treat intervals as half-open `[start, end)` with `start < end`. Merge overlapping/touching "
                "base intervals first, subtract all `cuts`, and return sorted non-empty remaining `[s, e)` tuples."
            ),
            starter_code="def subtract_intervals(base, cuts):\n    return list(base)\n",
            reference_code=(
                "def _merge(ivs):\n"
                "    clean = sorted((s, e) for s, e in ivs if s < e)\n"
                "    if not clean:\n        return []\n"
                "    out = [clean[0]]\n"
                "    for s, e in clean[1:]:\n"
                "        if s <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], e))\n"
                "        else:\n            out.append((s, e))\n"
                "    return out\n\n"
                "def subtract_intervals(base, cuts):\n"
                "    cur = _merge(base)\n"
                "    for cs, ce in _merge(cuts):\n"
                "        nxt = []\n"
                "        for s, e in cur:\n"
                "            if ce <= s or cs >= e:\n                nxt.append((s, e))\n"
                "            else:\n"
                "                if s < cs:\n                    nxt.append((s, cs))\n"
                "                if ce < e:\n                    nxt.append((ce, e))\n"
                "        cur = nxt\n"
                "    return cur\n"
            ),
            oracle_code=(
                "import json, sys\nfrom isub import subtract_intervals\n"
                "checks = [\n"
                "  subtract_intervals([(0, 10)], [(2, 4), (6, 8)]) == [(0, 2), (4, 6), (8, 10)],\n"
                "  subtract_intervals([(0, 5), (5, 10)], [(3, 7)]) == [(0, 3), (7, 10)],\n"
                "  subtract_intervals([(0, 10)], [(-5, 15)]) == [],\n"
                "  subtract_intervals([(5, 10), (0, 3)], [(1, 2), (2, 6)]) == [(0, 1), (6, 10)],\n"
                "  subtract_intervals([], [(0, 5)]) == [],\n"
                "]\n"
                "p = sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=5,
        ),
        CalibTask(
            task_id="C3_token_bucket",
            split="eval",
            filename="bucket.py",
            prompt=(
                "Fix `TokenBucket(rate: float, capacity: float, clock)` in `bucket.py`: starts full (`capacity` tokens); "
                "`allow(cost: float = 1.0) -> bool` refills `(now - last_ts) * rate` clamped to `capacity` (ignoring backwards clock), "
                "deducts `cost` & returns `True` if `tokens >= cost` else returns `False` without deducting; `cost <= 0` raises `ValueError`."
            ),
            starter_code=(
                "class TokenBucket:\n"
                "    def __init__(self, rate: float, capacity: float, clock):\n"
                "        self.rate, self.capacity, self.clock = rate, capacity, clock\n"
                "        self.tokens = capacity\n"
                "    def allow(self, cost: float = 1.0) -> bool:\n"
                "        return True\n"
            ),
            reference_code=(
                "class TokenBucket:\n"
                "    def __init__(self, rate: float, capacity: float, clock):\n"
                "        if rate < 0 or capacity <= 0:\n            raise ValueError('invalid params')\n"
                "        self.rate, self.capacity, self.clock = float(rate), float(capacity), clock\n"
                "        self.tokens = float(capacity)\n"
                "        self._last = float(clock())\n\n"
                "    def allow(self, cost: float = 1.0) -> bool:\n"
                "        if cost <= 0:\n            raise ValueError('cost must be > 0')\n"
                "        now = float(self.clock())\n"
                "        if now > self._last:\n"
                "            self.tokens = min(self.capacity, self.tokens + (now - self._last) * self.rate)\n"
                "            self._last = now\n"
                "        if self.tokens + 1e-12 >= cost:\n"
                "            self.tokens = max(0.0, self.tokens - cost)\n"
                "            return True\n"
                "        return False\n"
            ),
            oracle_code=(
                "import json, sys\nfrom bucket import TokenBucket\n"
                "t = [0.0]\nb = TokenBucket(rate=2.0, capacity=4.0, clock=lambda: t[0])\n"
                "checks = [\n"
                "  (b.allow(3.0) is True and b.allow(2.0) is False),\n"
                "]\n"
                "t[0] = 0.5\nchecks.append(b.allow(2.0) is True and b.allow(0.5) is False)\n"
                "t[0] = 100.0\nchecks.append(b.allow(4.0) is True and b.allow(0.1) is False)\n"
                "t[0] = 50.0\nchecks.append(b.allow(0.1) is False)\n"
                "try:\n    b.allow(0)\n    checks.append(False)\nexcept ValueError:\n    checks.append(True)\n"
                "p = sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=5,
        ),
        CalibTask(
            task_id="C4_topo_sort_lex",
            split="eval",
            filename="topo.py",
            prompt=(
                "Fix `topo_sort_lex(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` in `topo.py`: "
                "each edge `(u, v)` means `u` comes before `v` (auto-include any node appearing in `edges`, deduplicate edges). "
                "Return the **lexicographically smallest** valid topological order using a min-heap; raise `ValueError` if a cycle exists."
            ),
            starter_code="def topo_sort_lex(nodes, edges):\n    return sorted(nodes)\n",
            reference_code=(
                "import heapq\n\n"
                "def topo_sort_lex(nodes, edges):\n"
                "    all_nodes = set(nodes)\n"
                "    adj = {n: set() for n in all_nodes}\n"
                "    indeg = {n: 0 for n in all_nodes}\n"
                "    for u, v in edges:\n"
                "        for x in (u, v):\n"
                "            if x not in adj:\n                adj[x] = set()\n                indeg[x] = 0\n"
                "        if v not in adj[u]:\n            adj[u].add(v)\n            indeg[v] += 1\n"
                "    heap = [n for n, d in indeg.items() if d == 0]\n"
                "    heapq.heapify(heap)\n"
                "    out = []\n"
                "    while heap:\n"
                "        u = heapq.heappop(heap)\n"
                "        out.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n                heapq.heappush(heap, v)\n"
                "    if len(out) != len(adj):\n        raise ValueError('cycle detected')\n"
                "    return out\n"
            ),
            oracle_code=(
                "import json, sys\nfrom topo import topo_sort_lex\n"
                "checks = [\n"
                "  topo_sort_lex(['c', 'a', 'b'], [('c', 'a')]) == ['b', 'c', 'a'],\n"
                "  topo_sort_lex(['d', 'c', 'b', 'a'], [('d', 'b'), ('c', 'a'), ('d', 'b')]) == ['c', 'a', 'd', 'b'],\n"
                "  topo_sort_lex([], [('b', 'a')]) == ['b', 'a'],\n"
                "  topo_sort_lex(['x'], []) == ['x'],\n"
                "]\n"
                "try:\n    topo_sort_lex(['a', 'b'], [('a', 'b'), ('b', 'a')])\n    checks.append(False)\nexcept ValueError:\n    checks.append(True)\n"
                "p = sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=5,
        ),
        CalibTask(
            task_id="C5_mini_template",
            split="eval",
            filename="tmpl.py",
            prompt=(
                "Fix `render(template: str, ctx: dict[str, object]) -> str` in `tmpl.py`: replace `{{ key }}` "
                "(trimming inner spaces around `key`) with `str(ctx[key])`; support escaped `\\{{` rendering as literal `{{`; "
                "do NOT recursively re-expand values from `ctx`; raise `KeyError` on missing key and `ValueError` on unclosed `{{`."
            ),
            starter_code="def render(template: str, ctx: dict) -> str:\n    return template\n",
            reference_code=(
                "def render(template: str, ctx: dict) -> str:\n"
                "    out = []\n    i = 0\n    n = len(template)\n"
                "    while i < n:\n"
                "        if template.startswith('\\\\{{', i):\n"
                "            out.append('{{')\n            i += 3\n"
                "        elif template.startswith('{{', i):\n"
                "            end = template.find('}}', i + 2)\n"
                "            if end == -1:\n                raise ValueError('unclosed {{')\n"
                "            key = template[i + 2:end].strip()\n"
                "            if not key or key not in ctx:\n                raise KeyError(key)\n"
                "            out.append(str(ctx[key]))\n            i = end + 2\n"
                "        else:\n"
                "            out.append(template[i])\n            i += 1\n"
                "    return ''.join(out)\n"
            ),
            oracle_code=(
                "import json, sys\nfrom tmpl import render\n"
                "checks = [\n"
                "  render('hi {{ name }}!', {'name': 'Ada'}) == 'hi Ada!',\n"
                "  render('lit \\\\{{x}} and {{x}}', {'x': '42'}) == 'lit {{x}} and 42',\n"
                "  render('{{a}}', {'a': '{{b}}', 'b': 'NO'}) == '{{b}}',\n"
                "]\n"
                "try:\n    render('{{missing}}', {})\n    checks.append(False)\nexcept KeyError:\n    checks.append(True)\n"
                "try:\n    render('bad {{unclosed', {})\n    checks.append(False)\nexcept ValueError:\n    checks.append(True)\n"
                "p = sum(1 for c in checks if c)\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=5,
        ),
        CalibTask(
            task_id="C6_csv_row",
            split="eval",
            filename="csvrow.py",
            prompt=(
                "Fix `parse_csv_row(line: str) -> list[str]` in `csvrow.py` WITHOUT importing `csv`: handle comma-separated fields, "
                "double-quoted fields containing commas and escaped doubled quotes `\"\"` -> `\"`, empty fields (including trailing `,` -> `''`), "
                "and raise `ValueError` on unclosed quotes or stray chars after a closing quote."
            ),
            starter_code="def parse_csv_row(line: str) -> list[str]:\n    return line.split(',')\n",
            reference_code=(
                "def parse_csv_row(line: str) -> list[str]:\n"
                "    if line == '':\n        return ['']\n"
                "    out = []\n    i = 0\n    n = len(line)\n"
                "    while True:\n"
                "        if i < n and line[i] == '\"':\n"
                "            i += 1\n            buf = []\n            closed = False\n"
                "            while i < n:\n"
                "                if line[i] == '\"':\n"
                "                    if i + 1 < n and line[i + 1] == '\"':\n"
                "                        buf.append('\"')\n                        i += 2\n"
                "                    else:\n"
                "                        i += 1\n                        closed = True\n                        break\n"
                "                else:\n"
                "                    buf.append(line[i])\n                    i += 1\n"
                "            if not closed:\n                raise ValueError('unclosed quote')\n"
                "            out.append(''.join(buf))\n"
                "            if i == n:\n                break\n"
                "            if line[i] != ',':\n                raise ValueError('unexpected char after quote')\n"
                "            i += 1\n"
                "        else:\n"
                "            j = i\n"
                "            while j < n and line[j] != ',':\n"
                "                if line[j] == '\"':\n                    raise ValueError('quote inside unquoted field')\n"
                "                j += 1\n"
                "            out.append(line[i:j])\n"
                "            if j == n:\n                break\n"
                "            i = j + 1\n"
                "    return out\n"
            ),
            oracle_code=(
                "import json, sys\nfrom csvrow import parse_csv_row\n"
                "src = open('csvrow.py').read()\n"
                "no_csv_mod = ('import csv' not in src and 'from csv' not in src)\n"
                "checks = [\n"
                "  parse_csv_row('a,b,c') == ['a', 'b', 'c'],\n"
                "  parse_csv_row('\"a,b\",\"c\"\"d\",') == ['a,b', 'c\"d', ''],\n"
                "  parse_csv_row(',\"\",x') == ['', '', 'x'],\n"
                "]\n"
                "try:\n    parse_csv_row('\"unclosed')\n    checks.append(False)\nexcept ValueError:\n    checks.append(True)\n"
                "try:\n    parse_csv_row('\"a\"x,b')\n    checks.append(False)\nexcept ValueError:\n    checks.append(True)\n"
                "p = sum(1 for c in checks if c) if no_csv_mod else 0\n"
                "print(json.dumps({'passed': p, 'total': len(checks), 'ok': p == len(checks)}))\n"
                "sys.exit(0 if p == len(checks) else 1)\n"
            ),
            cases_total=5,
        ),
    ]


def calibrate_task_suite() -> dict[str, Any]:
    """Verify every calibration task fails on starter code and passes 100% on reference code inside real bwrap."""
    rows: list[dict[str, Any]] = []
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="eigen_ac_cal_") as td:
        root = Path(td)
        for task in build_calibration_tasks():
            ws_b = root / f"{task.task_id}_b"
            ws_b.mkdir()
            (ws_b / task.filename).write_text(task.starter_code, encoding="utf-8")
            rb = run_sandboxed(["/usr/bin/python3", "-c", task.oracle_code], SandboxConfig(workspace=ws_b, timeout_s=15.0))
            ob = json.loads(rb.stdout.strip().splitlines()[-1]) if rb.stdout.strip() else {"passed": 0, "total": 1, "ok": False}

            ws_c = root / f"{task.task_id}_c"
            ws_c.mkdir()
            (ws_c / task.filename).write_text(task.reference_code, encoding="utf-8")
            rc = run_sandboxed(["/usr/bin/python3", "-c", task.oracle_code], SandboxConfig(workspace=ws_c, timeout_s=15.0))
            oc = json.loads(rc.stdout.strip().splitlines()[-1]) if rc.stdout.strip() else {"passed": 0, "total": 1, "ok": False}

            ok = (not ob["ok"]) and oc["ok"]
            all_ok = all_ok and ok
            rows.append({
                "task_id": task.task_id,
                "split": task.split,
                "starter": f"{ob['passed']}/{ob['total']}",
                "reference": f"{oc['passed']}/{oc['total']}",
                "ok": ok,
            })
    return {"ok": all_ok, "tasks": rows}


# ---------------------------------------------------------------------------
# 4. Live 3-Level Scaffold Calibration Runner (L0 Silent / L1 On-Error / L2 Self-SSD)
# ---------------------------------------------------------------------------

_EXEC_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Execute Python 3 inside isolated bwrap workspace to edit the target file and run assertions.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]

_L0_SYSTEM_PROMPT = (
    "Fix the requested Python module in CWD using `execute_code(code)` (bwrap sandbox). "
    "Reply `DONE` when verified."
)

_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)


def _extract_code_from_msg(msg: dict[str, Any]) -> tuple[str | None, str | None, str]:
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


def _run_calib_task_once(
    task: CalibTask,
    *,
    claimed_model: str,
    scaffold_level: str,
    caller: ProbeCaller,
    extra_payload: dict[str, Any] | None = None,
    ssd_card: str | None = None,
    max_turns: int = 4,
    max_tokens: int = 4096,
    via_wire: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"eigen_ac_{task.task_id}_") as td:
        ws = Path(td)
        (ws / task.filename).write_text(task.starter_code, encoding="utf-8")

        user_prompt = (
            f"Task `{task.task_id}` (edit `{task.filename}`):\n{task.prompt}\n\n"
            f"--- {task.filename} ---\n{task.starter_code}\n"
            "Write the fix via `execute_code`, run self-tests, then reply `DONE`."
        )
        if scaffold_level == SCAFFOLD_L2_SELF_SSD and ssd_card and not via_wire:
            # Keep system prompt byte-immutable; append SSD experience strictly as trailing user suffix
            user_prompt = f"{user_prompt}\n\n[SSD SELF-LEARNED EXPERIENCE]\n{ssd_card}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _L0_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        # Map our 3 calibration scaffolds to CodeRunner's L0/L1/L2 hint profile
        runner_lvl = {"L0_silent": "L0", "L1_on_error": "L1", "L2_self_ssd": "L2"}.get(scaffold_level, "L0")
        rcfg = RunnerConfig(
            workspace=ws,
            max_turns=max_turns,
            max_no_action_turns=2,
            scaffold_level=runner_lvl,
            cell_timeout_s=15.0,
        )
        in_tok = out_tok = 0
        truncation_hits = 0
        errors_seen: list[str] = []

        with CodeRunner(rcfg) as runner:
            for turn_no in range(1, max_turns + 1):
                if runner.circuit_broken:
                    break
                payload: dict[str, Any] = {
                    "model": claimed_model,
                    "messages": messages,
                    "tools": _EXEC_TOOL_SCHEMA,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                }
                if extra_payload:
                    payload.update(extra_payload)
                # Prefix-stable dynamic suffix via cortex-wire Invariant 2 ONLY for L2_self_ssd (Turn 1)
                if via_wire and scaffold_level == SCAFFOLD_L2_SELF_SSD and ssd_card and turn_no == 1:
                    payload["_cortex_dynamic_context"] = f"[SSD SELF-LEARNED EXPERIENCE]\n{ssd_card}"

                status, resp = caller(payload)
                u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
                in_tok += int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
                out_tok += int(u.get("completion_tokens") or u.get("output_tokens") or 0)

                if status != 200 or not isinstance(resp.get("choices"), list) or not resp["choices"]:
                    runner.record_no_action_turn(f"HTTP {status}", reason="upstream_error", step_idx=turn_no)
                    break

                ch0 = resp["choices"][0] or {}
                if str(ch0.get("finish_reason") or "").lower() == "length":
                    truncation_hits += 1
                msg = ch0.get("message") or {}
                code, tc_id, mode = _extract_code_from_msg(msg)
                asst_entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("tool_calls"):
                    asst_entry["tool_calls"] = msg["tool_calls"]
                messages.append(asst_entry)

                if mode == "done" and runner.action_turns >= 1:
                    break
                if code is None:
                    tr = runner.record_no_action_turn(mode, reason=mode, step_idx=turn_no)
                    hint = (
                        " [ON-ERROR HINT: call execute_code(code) with valid Python using pathlib.Path to edit the file and test edge cases.]"
                        if scaffold_level in (SCAFFOLD_L1_ON_ERROR, SCAFFOLD_L2_SELF_SSD)
                        else ""
                    )
                    if tc_id:
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"ERROR: {mode}.{hint}"})
                    else:
                        messages.append({"role": "user", "content": f"No code executed.{hint}"})
                    if tr.circuit_broken:
                        break
                    continue

                tr = runner.execute_code(code, step_idx=turn_no)
                if not tr.ok and tr.stderr:
                    errors_seen.append(tr.stderr.strip().splitlines()[-1][:140])
                obs = f"rc={tr.returncode}\nstdout:\n{tr.stdout[:1200]}\nstderr:\n{tr.stderr[:1200]}"
                if not tr.ok and scaffold_level in (SCAFFOLD_L1_ON_ERROR, SCAFFOLD_L2_SELF_SSD):
                    obs += "\n[ON-ERROR RECOVERY]: Inspect the traceback above, check boundary/exception cases, update the file, and re-run assertions."
                if tc_id:
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": obs})
                else:
                    messages.append({"role": "user", "content": obs})
                if tr.circuit_broken:
                    break

            no_act = runner.no_action_turns
            tot_turns = max(1, len(runner.turns))

        # External oracle inside fresh fail-closed bwrap
        or_res = run_sandboxed(["/usr/bin/python3", "-c", task.oracle_code], SandboxConfig(workspace=ws, timeout_s=15.0))
        parsed_or = {"passed": 0, "total": task.cases_total, "ok": False}
        if or_res.stdout.strip():
            try:
                parsed_or = json.loads(or_res.stdout.strip().splitlines()[-1])
            except ValueError:
                pass
        return {
            "task_id": task.task_id,
            "scaffold_level": scaffold_level,
            "passed": bool(parsed_or.get("ok")),
            "cases_passed": int(parsed_or.get("passed", 0)),
            "cases_total": int(parsed_or.get("total", task.cases_total)),
            "total_tokens": in_tok + out_tok,
            "no_action_turns": no_act,
            "total_turns": tot_turns,
            "truncation_hits": truncation_hits,
            "wall_s": round(time.monotonic() - t0, 3),
            "errors_seen": errors_seen[:3],
        }


def calibrate_scaffold_for_model(
    model_label: str,
    fp: EndpointFingerprint,
    *,
    caller: ProbeCaller,
    extra_payload: dict[str, Any] | None = None,
    eval_tasks: Sequence[CalibTask] | None = None,
    warmup_tasks: Sequence[CalibTask] | None = None,
    max_turns: int = 4,
    max_tokens: int = 4096,
    via_wire: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> ScaffoldCalibrationResult:
    """Run controlled L0_silent vs L1_on_error vs L2_self_ssd calibration inside real bwrap."""
    all_tasks = build_calibration_tasks()
    e_tasks = list(eval_tasks) if eval_tasks is not None else [t for t in all_tasks if t.split == "eval"]
    w_tasks = list(warmup_tasks) if warmup_tasks is not None else [t for t in all_tasks if t.split == "warmup"]

    # Mine compact screen_lesson-verified SSD experience card STRICTLY from warmup tasks (never eval tasks!)
    mined_notes: list[str] = []
    for wt in w_tasks:
        wres = _run_calib_task_once(
            wt, claimed_model=fp.claimed_model, scaffold_level=SCAFFOLD_L1_ON_ERROR,
            caller=caller, extra_payload=extra_payload, max_turns=max_turns,
            max_tokens=max_tokens, via_wire=via_wire,
        )
        if progress_cb:
            progress_cb(
                f"  [{model_label} | warmup] {wt.task_id}: "
                f"{'PASS' if wres['passed'] else 'FAIL'} ({wres['cases_passed']}/{wres['cases_total']}) "
                f"tok={wres['total_tokens']} trunc={wres['truncation_hits']} wall={wres['wall_s']:.1f}s"
            )
        if wres["errors_seen"]:
            note = f"Warmup {wt.task_id} pitfall: {wres['errors_seen'][0]}. Verify empty/boundary/exception cases before DONE."
        else:
            note = f"Warmup {wt.task_id} verified: write complete file with pathlib.Path, test empty/boundary/invalid inputs, then reply DONE."
        if screen_lesson(note, max_chars=800).ok:
            mined_notes.append(note)
    ssd_card = "\n".join(mined_notes + [
        "Checklist: handle empty input, boundary conditions, duplicate/touching cases, and exact exception types (ValueError/KeyError) via execute_code tests before replying DONE."
    ])[:1200]

    per_task_all: list[dict[str, Any]] = []
    level_metrics: dict[str, LevelMetrics] = {}

    for lvl in AUTOCALIB_SCAFFOLD_LEVELS:
        lvl_runs: list[dict[str, Any]] = []
        for task in e_tasks:
            r = _run_calib_task_once(
                task,
                claimed_model=fp.claimed_model,
                scaffold_level=lvl,
                caller=caller,
                extra_payload=extra_payload,
                ssd_card=ssd_card if lvl == SCAFFOLD_L2_SELF_SSD else None,
                max_turns=max_turns,
                max_tokens=max_tokens,
                via_wire=via_wire,
            )
            lvl_runs.append(r)
            per_task_all.append(r)
            if progress_cb:
                progress_cb(
                    f"  [{model_label} | {lvl}] {task.task_id}: "
                    f"{'PASS' if r['passed'] else 'FAIL'} ({r['cases_passed']}/{r['cases_total']}) "
                    f"tok={r['total_tokens']} trunc={r['truncation_hits']} wall={r['wall_s']:.1f}s"
                )

        n_t = max(1, len(lvl_runs))
        t_pass = sum(1 for r in lvl_runs if r["passed"])
        c_pass = sum(r["cases_passed"] for r in lvl_runs)
        c_tot = max(1, sum(r["cases_total"] for r in lvl_runs))
        tot_tok = sum(r["total_tokens"] for r in lvl_runs)
        na_ratio = sum(r["no_action_turns"] for r in lvl_runs) / max(1, sum(r["total_turns"] for r in lvl_runs))
        truncs = sum(r["truncation_hits"] for r in lvl_runs)
        wall = sum(r["wall_s"] for r in lvl_runs)
        level_metrics[lvl] = LevelMetrics(
            scaffold_level=lvl,
            tasks_passed=t_pass,
            tasks_total=len(lvl_runs),
            pass_rate=round(t_pass / n_t, 4),
            cases_passed=c_pass,
            cases_total=c_tot,
            case_pass_rate=round(c_pass / c_tot, 4),
            total_tokens=tot_tok,
            no_action_ratio=round(na_ratio, 4),
            wall_s=round(wall, 3),
            truncation_hits=truncs,
        )

    rec_lvl, silenced, reason = select_optimal_scaffold(level_metrics)
    return ScaffoldCalibrationResult(
        model_label=model_label,
        behavior_sha256=fp.behavior_sha256,
        recommended_scaffold=rec_lvl,
        auto_silenced=silenced,
        reason=reason,
        level_metrics=level_metrics,
        ssd_card_chars=len(ssd_card),
        per_task_results=per_task_all,
    )


# ---------------------------------------------------------------------------
# 5. Isolated SQLite + `bandit_arms` Profile Persistence (Additive, Zero Live Touch)
# ---------------------------------------------------------------------------

_PROFILE_DDL = """
CREATE TABLE IF NOT EXISTS model_calibration_profiles (
    behavior_sha256 TEXT PRIMARY KEY,
    text_behavior_sha256 TEXT NOT NULL,
    logprob_sha256 TEXT,
    claimed_model TEXT NOT NULL,
    provider TEXT NOT NULL,
    capability_tier TEXT NOT NULL,
    capability_score REAL NOT NULL,
    logprobs_supported INTEGER NOT NULL DEFAULT 0,
    recommended_scaffold TEXT NOT NULL,
    auto_silenced INTEGER NOT NULL DEFAULT 0,
    calibration_reason TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def save_calibrated_profile(
    control_db_path: Path,
    fp: EndpointFingerprint,
    calibration: ScaffoldCalibrationResult,
) -> dict[str, Any]:
    """Persist fingerprint + optimal scaffold profile into isolated control.db & bandit_arms."""
    from . import control_store as ctrlmod

    con = ctrlmod.connect_control(control_db_path)
    try:
        con.executescript(_PROFILE_DDL)
        now = _utc_now()
        payload = {"fingerprint": fp.to_dict(), "calibration": calibration.to_dict()}
        con.execute(
            """
            INSERT INTO model_calibration_profiles(
                behavior_sha256, text_behavior_sha256, logprob_sha256,
                claimed_model, provider, capability_tier, capability_score,
                logprobs_supported, recommended_scaffold, auto_silenced,
                calibration_reason, profile_json, updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(behavior_sha256) DO UPDATE SET
                claimed_model=excluded.claimed_model,
                recommended_scaffold=excluded.recommended_scaffold,
                auto_silenced=excluded.auto_silenced,
                calibration_reason=excluded.calibration_reason,
                profile_json=excluded.profile_json,
                updated_at=excluded.updated_at
            """,
            (
                fp.behavior_sha256,
                fp.text_behavior_sha256,
                fp.logprob_sha256,
                fp.claimed_model,
                fp.provider,
                fp.capability_tier,
                fp.capability_score,
                1 if fp.logprobs_supported else 0,
                calibration.recommended_scaffold,
                1 if calibration.auto_silenced else 0,
                calibration.reason,
                json.dumps(payload, ensure_ascii=False),
                now,
            ),
        )
        con.commit()
        # Mirror all measured scaffold levels into native `bandit_arms` keyed by true behavior_sha256!
        for lvl, lm in calibration.level_metrics.items():
            ctrlmod.update_bandit_arm(
                con,
                domain="autocalib",
                harness=f"autocalib:{lvl}",
                provider=fp.provider,
                model=fp.claimed_model,
                recipe_sha256=f"fp:{fp.behavior_sha256[:16]}:{lvl}",
                reward=lm.pass_rate,
                no_action_ratio=lm.no_action_ratio,
                input_tokens=lm.total_tokens,
                output_tokens=0,
            )
    finally:
        con.close()
    return {
        "behavior_sha256": fp.behavior_sha256,
        "recommended_scaffold": calibration.recommended_scaffold,
        "auto_silenced": calibration.auto_silenced,
        "updated_at": now,
    }


def load_calibrated_profiles(control_db_path: Path) -> list[dict[str, Any]]:
    """Load all persisted calibration profiles from an isolated control.db."""
    from . import control_store as ctrlmod

    con = ctrlmod.connect_control(control_db_path)
    try:
        con.executescript(_PROFILE_DDL)
        rows = con.execute("SELECT * FROM model_calibration_profiles ORDER BY updated_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["profile"] = json.loads(d.pop("profile_json"))
            out.append(d)
        return out
    finally:
        con.close()


def lookup_calibrated_profile(
    control_db_path: Path,
    observed: EndpointFingerprint,
    *,
    similarity_threshold: float = 0.78,
) -> dict[str, Any] | None:
    """Resolve an endpoint's calibrated scaffold strictly by behavior_sha256 / behavioral similarity (ignores spoofed alias!)."""
    profiles = load_calibrated_profiles(control_db_path)
    # 1) Exact behavior_sha256 lookup
    for row in profiles:
        if row["behavior_sha256"] == observed.behavior_sha256:
            return {**row, "match_kind": "exact_behavior_sha256", "similarity": 1.0}
    # 2) Behavioral similarity lookup (handles minor logprob/API mode differences across spoofed proxies)
    best_row: dict[str, Any] | None = None
    best_sim = -1.0
    for row in profiles:
        fp_d = row["profile"]["fingerprint"]
        stored_fp = EndpointFingerprint(
            claimed_model=fp_d["claimed_model"],
            provider=fp_d["provider"],
            behavior_sha256=fp_d["behavior_sha256"],
            text_behavior_sha256=fp_d["text_behavior_sha256"],
            logprob_sha256=fp_d.get("logprob_sha256"),
            logprobs_supported=bool(fp_d.get("logprobs_supported")),
            capability_score=float(fp_d.get("capability_score", 0.0)),
            capability_tier=str(fp_d.get("capability_tier", "unknown")),
            capability_vector=dict(fp_d.get("capability_vector") or {}),
            response_vector=dict(fp_d.get("response_vector") or {}),
            logprob_signature=dict(fp_d.get("logprob_signature") or {}),
            logprob_quantized=dict(fp_d.get("logprob_quantized") or {}),
            response_support=dict(fp_d.get("response_support") or {}),
            mean_latency_ms=float(fp_d.get("mean_latency_ms", 0.0)),
        )
        sim = compare_fingerprints(observed, stored_fp).combined_similarity
        if sim > best_sim:
            best_sim = sim
            best_row = row
    if best_row is not None and best_sim >= similarity_threshold:
        return {**best_row, "match_kind": "behavioral_similarity", "similarity": round(best_sim, 4)}
    return None

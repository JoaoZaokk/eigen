"""Unit + real-bwrap + isolated-SQLite tests for cortex.eigen.autocalib."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from eigen.autocalib import (
    AUTOCALIB_SCAFFOLD_LEVELS,
    FINGERPRINT_PROBES,
    LevelMetrics,
    SCAFFOLD_L0_SILENT,
    SCAFFOLD_L1_ON_ERROR,
    SCAFFOLD_L2_SELF_SSD,
    build_calibration_tasks,
    calibrate_scaffold_for_model,
    calibrate_task_suite,
    compare_fingerprints,
    detect_spoof,
    fingerprint_endpoint,
    load_calibrated_profiles,
    lookup_calibrated_profile,
    save_calibrated_profile,
    select_optimal_scaffold,
)


def _mock_probe_caller(
    answers: dict[str, str],
    *,
    logprobs_map: dict[str, list[tuple[str, float]]] | None = None,
    reject_logprobs_400: bool = False,
) -> Any:
    """Deterministic fake OpenAI chat-completions caller keyed by probe prompt."""
    prompt_to_pid = {p.prompt: p.probe_id for p in FINGERPRINT_PROBES}

    def call(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if reject_logprobs_400 and payload.get("logprobs"):
            return 400, {"error": {"message": "logprobs parameter is not supported by this upstream"}}
        prompt = payload["messages"][-1]["content"]
        pid = prompt_to_pid[prompt]
        ans = answers[pid]
        choice: dict[str, Any] = {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": ans},
        }
        if logprobs_map is not None and payload.get("logprobs") and pid in logprobs_map:
            tops = [{"token": tok, "logprob": lp} for tok, lp in logprobs_map[pid]]
            choice["logprobs"] = {
                "content": [
                    {
                        "token": tops[0]["token"],
                        "logprob": tops[0]["logprob"],
                        "top_logprobs": tops,
                    }
                ]
            }
        return 200, {
            "id": "mock-fp",
            "model": payload["model"],  # echoes whatever alias was sent (just like a spoofer!)
            "choices": [choice],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

    return call


_QWEN_ANSWERS = {
    "p_tiebreak_noun": "river",
    "p_tiebreak_int": "742",
    "p_tiebreak_color": "cerulean",
    "p_tiebreak_city": "lisbon",
    "p_tokenizer_banana": "banana",
    "p_cap_strict_json": '{"a":7,"b":[1,2,3]}',
    "p_cap_python_trace": "[9, 1]",
    "p_cap_rust_borrow": "NO",
    "p_cap_edge_math": "-89",
}

_QWEN_LP = {
    "p_tokenizer_banana": [
        ("banana", -0.02),
        (" banana", -4.11),
        ("ban", -6.24),
        ("香蕉", -8.52),
        ("Ban", -9.03),
    ],
    "p_tiebreak_noun": [
        ("river", -0.81),
        ("table", -1.23),
        ("apple", -1.49),
        ("house", -1.91),
        ("tree", -2.12),
    ],
}

_QWEN_LP_FP8_JITTER = {
    # Tiny BF16/FP8 micro-jitter (<=0.02) must round to identical 0.1 buckets!
    "p_tokenizer_banana": [
        ("banana", -0.04),
        (" banana", -4.13),
        ("ban", -6.21),
        ("香蕉", -8.54),
        ("Ban", -9.01),
    ],
    "p_tiebreak_noun": [
        ("river", -0.83),
        ("table", -1.21),
        ("apple", -1.47),
        ("house", -1.93),
        ("tree", -2.14),
    ],
}

_EMBER_ANSWERS = {
    "p_tiebreak_noun": "mountain",
    "p_tiebreak_int": "389",
    "p_tiebreak_color": "chartreuse",
    "p_tiebreak_city": "kyoto",
    "p_tokenizer_banana": "banana",
    "p_cap_strict_json": '{"a":7,"b":[1,2,3]}',
    "p_cap_python_trace": "[9, 1]",
    "p_cap_rust_borrow": "NO",
    "p_cap_edge_math": "-89",
}

_WEAK_ANSWERS = {
    "p_tiebreak_noun": "dog",
    "p_tiebreak_int": "123",
    "p_tiebreak_color": "teal",
    "p_tiebreak_city": "paris",
    "p_tokenizer_banana": "banana",
    "p_cap_strict_json": "```json\n{\"a\": 7, \"b\": [1, 2, 3]}\n```",  # violates no-fence rule!
    "p_cap_python_trace": "[1, 9]",  # wrong reversal
    "p_cap_rust_borrow": "YES",  # wrong borrow-check
    "p_cap_edge_math": "-91",  # wrong math
}


def test_calibrate_task_suite_real_bwrap() -> None:
    """All 2 warmup + 6 eval tasks must fail on starter code and pass 100% on reference inside real bwrap."""
    res = calibrate_task_suite()
    assert res["ok"] is True
    assert len(res["tasks"]) == 8
    eval_tasks = [t for t in res["tasks"] if t["split"] == "eval"]
    warmup_tasks = [t for t in res["tasks"] if t["split"] == "warmup"]
    assert len(warmup_tasks) == 2
    assert len(eval_tasks) == 6
    assert all(t["ok"] for t in res["tasks"])


def test_fingerprint_independent_of_claimed_alias_and_jitter_immune() -> None:
    """behavior_sha256 ignores claimed_model and quantizes logprobs to 0.1 against FP8/BF16 micro-jitter."""
    fp_real = fingerprint_endpoint(
        "qwen4-35b-a3b",
        provider="lan3090",
        caller=_mock_probe_caller(_QWEN_ANSWERS, logprobs_map=_QWEN_LP),
    )
    fp_spoof_opus = fingerprint_endpoint(
        "claude-opus-5.5",
        provider="shady-reseller",
        caller=_mock_probe_caller(_QWEN_ANSWERS, logprobs_map=_QWEN_LP_FP8_JITTER),
    )
    assert fp_real.logprobs_supported is True
    assert fp_real.behavior_sha256 == fp_spoof_opus.behavior_sha256
    assert fp_real.text_behavior_sha256 == fp_spoof_opus.text_behavior_sha256
    assert fp_real.logprob_sha256 == fp_spoof_opus.logprob_sha256
    assert fp_real.capability_score == 1.0
    assert fp_real.capability_tier == "strong"

    cmp = compare_fingerprints(fp_real, fp_spoof_opus)
    assert cmp.exact_behavior_match is True
    assert cmp.combined_similarity == 1.0


def test_fingerprint_logprob_400_fallback() -> None:
    """Endpoints rejecting `logprobs` with HTTP 400 cleanly fall back to logprob-free text DNA."""
    fp = fingerprint_endpoint(
        "meta/muse-ember-1.1:free",
        provider="openrouter",
        caller=_mock_probe_caller(_EMBER_ANSWERS, reject_logprobs_400=True),
    )
    assert fp.logprobs_supported is False
    assert fp.logprob_sha256 is None
    assert fp.capability_score == 1.0
    assert fp.response_vector["p_tiebreak_noun"] == "mountain"
    assert fp.response_vector["p_tiebreak_int"] == "389"


def test_detect_spoof_all_cases() -> None:
    """detect_spoof catches alias spoofing ('claude-opus-5.5'->qwen4), backend swap, and capability-tier fraud."""
    fp_qwen = fingerprint_endpoint(
        "qwen4-35b-a3b",
        provider="lan3090",
        caller=_mock_probe_caller(_QWEN_ANSWERS, logprobs_map=_QWEN_LP),
    )
    fp_ember = fingerprint_endpoint(
        "meta/muse-ember-1.1:free",
        provider="openrouter",
        caller=_mock_probe_caller(_EMBER_ANSWERS),
    )
    registry = [fp_qwen, fp_ember]

    # Case 2: Unknown spoofed alias "claude-opus-5.5" actually backed by qwen4!
    fp_spoof_alias = fingerprint_endpoint(
        "claude-opus-5.5",
        provider="reseller",
        caller=_mock_probe_caller(_QWEN_ANSWERS, logprobs_map=_QWEN_LP),
    )
    v_alias = detect_spoof("claude-opus-5.5", fp_spoof_alias, registry)
    assert v_alias.spoof_detected is True
    assert v_alias.verdict_code == "SPOOF_DETECTED"
    assert v_alias.best_behavioral_match == "qwen4-35b-a3b"
    assert v_alias.best_match_similarity == 1.0
    assert "alias_spoof_detected" in v_alias.reason

    # Case 1: Registered "meta/muse-ember-1.1:free" silently downgraded to qwen4!
    fp_swapped = fingerprint_endpoint(
        "meta/muse-ember-1.1:free",
        provider="openrouter",
        caller=_mock_probe_caller(_QWEN_ANSWERS, logprobs_map=_QWEN_LP),
    )
    v_swap = detect_spoof("meta/muse-ember-1.1:free", fp_swapped, registry)
    assert v_swap.spoof_detected is True
    assert v_swap.verdict_code == "SPOOF_DETECTED"
    assert v_swap.best_behavioral_match == "qwen4-35b-a3b"
    assert "claimed_model_behavior_mismatch" in v_swap.reason

    # Case 3: Novel unknown model claiming frontier status fails expected_min_capability!
    fp_weak = fingerprint_endpoint(
        "ultra-gpt-9-turbo",
        provider="reseller",
        caller=_mock_probe_caller(_WEAK_ANSWERS),
    )
    assert fp_weak.capability_tier == "weak"
    v_cap = detect_spoof("ultra-gpt-9-turbo", fp_weak, registry, expected_min_capability=0.85)
    assert v_cap.spoof_detected is True
    assert v_cap.verdict_code == "SPOOF_DETECTED"
    assert "capability_tier_mismatch" in v_cap.reason

    # Genuine consistent registered model -> PASS
    v_ok = detect_spoof("meta/muse-ember-1.1:free", fp_ember, registry)
    assert v_ok.spoof_detected is False
    assert v_ok.verdict_code == "VERIFIED_CONSISTENT"

    # Genuine novel unregistered model (without violated min-capability floor) -> PASS
    v_novel = detect_spoof("brand-new-model", fp_weak, registry)
    assert v_novel.spoof_detected is False
    assert v_novel.verdict_code == "UNREGISTERED_NOVEL"


def test_logprob_free_cloud_moe_multisample_support_avoids_false_positive() -> None:
    """Empirical multi-sample tiebreak support absorbs cloud-MoE T=0 batch jitter without letting spoofs pass."""
    prompt_to_pid = {p.prompt: p.probe_id for p in FINGERPRINT_PROBES}
    jitter_calls: dict[str, int] = {}

    def jittery_ember_caller(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pid = prompt_to_pid[payload["messages"][-1]["content"]]
        idx = jitter_calls.get(pid, 0)
        jitter_calls[pid] = idx + 1
        # Simulate cloud-MoE batch jitter flipping between top-2 tied tokens on noun & int
        if pid == "p_tiebreak_noun":
            ans = "apple" if idx % 2 == 0 else "cat"
        elif pid == "p_tiebreak_int":
            ans = "729" if idx % 2 == 0 else "847"
        else:
            ans = _EMBER_ANSWERS[pid]
        return 200, {
            "model": payload["model"],
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": ans}}],
        }

    # Register with tiebreak_samples=3 -> captures empirical support {"apple","cat"} and {"729","847"}
    fp_ref = fingerprint_endpoint(
        "meta/muse-ember-1.1:free", provider="openrouter", caller=jittery_ember_caller, tiebreak_samples=3
    )
    assert fp_ref.response_support["p_tiebreak_noun"] == ["apple", "cat"]
    assert fp_ref.response_support["p_tiebreak_int"] == ["729", "847"]

    # Genuine single-shot retest hitting the alternate MoE batch branch -> VERIFIED_CONSISTENT!
    alt_ember = {**_EMBER_ANSWERS, "p_tiebreak_noun": "cat", "p_tiebreak_int": "847"}
    fp_retest = fingerprint_endpoint(
        "meta/muse-ember-1.1:free", provider="openrouter", caller=_mock_probe_caller(alt_ember), tiebreak_samples=1
    )
    v_genuine = detect_spoof("meta/muse-ember-1.1:free", fp_retest, [fp_ref])
    assert v_genuine.spoof_detected is False
    assert v_genuine.verdict_code == "VERIFIED_CONSISTENT"
    assert v_genuine.similarity_to_claimed is not None and v_genuine.similarity_to_claimed >= 0.90

    # Swapped impostor (qwen4) STILL caught as SPOOF_DETECTED!
    fp_impostor = fingerprint_endpoint(
        "meta/muse-ember-1.1:free",
        provider="openrouter",
        caller=_mock_probe_caller(_QWEN_ANSWERS, logprobs_map=_QWEN_LP),
    )
    v_spoof = detect_spoof("meta/muse-ember-1.1:free", fp_impostor, [fp_ref])
    assert v_spoof.spoof_detected is True
    assert v_spoof.verdict_code == "SPOOF_DETECTED"


def test_select_optimal_scaffold_silence_first_rule() -> None:
    """'Muito ajuda quem nao atrapalha': L0_silent wins whenever L0 >= L1/L2 (within tolerance)."""
    def _lm(lvl: str, pr: float, cr: float, tok: int = 1000) -> LevelMetrics:
        return LevelMetrics(lvl, int(pr * 6), 6, pr, int(cr * 30), 30, cr, tok, 0.0, 5.0)

    # Strong model: L0 ties L2 -> auto-silenced to L0_silent!
    rec, sil, reason = select_optimal_scaffold({
        SCAFFOLD_L0_SILENT: _lm(SCAFFOLD_L0_SILENT, 1.0, 1.0, 2000),
        SCAFFOLD_L1_ON_ERROR: _lm(SCAFFOLD_L1_ON_ERROR, 1.0, 1.0, 2100),
        SCAFFOLD_L2_SELF_SSD: _lm(SCAFFOLD_L2_SELF_SSD, 1.0, 1.0, 3200),
    })
    assert rec == SCAFFOLD_L0_SILENT
    assert sil is True
    assert "auto-silenced" in reason

    # Strong model where L2 actually HURTS accuracy -> auto-silenced to L0_silent!
    rec2, sil2, _ = select_optimal_scaffold({
        SCAFFOLD_L0_SILENT: _lm(SCAFFOLD_L0_SILENT, 1.0, 1.0),
        SCAFFOLD_L1_ON_ERROR: _lm(SCAFFOLD_L1_ON_ERROR, 0.8333, 0.90),
        SCAFFOLD_L2_SELF_SSD: _lm(SCAFFOLD_L2_SELF_SSD, 0.6667, 0.80),
    })
    assert rec2 == SCAFFOLD_L0_SILENT
    assert sil2 is True

    # Mid model where L1_on_error lifts accuracy and matches L2 -> picks L1_on_error (zero Turn-1 clutter)
    rec3, sil3, _ = select_optimal_scaffold({
        SCAFFOLD_L0_SILENT: _lm(SCAFFOLD_L0_SILENT, 0.50, 0.60),
        SCAFFOLD_L1_ON_ERROR: _lm(SCAFFOLD_L1_ON_ERROR, 0.8333, 0.90),
        SCAFFOLD_L2_SELF_SSD: _lm(SCAFFOLD_L2_SELF_SSD, 0.8333, 0.90),
    })
    assert rec3 == SCAFFOLD_L1_ON_ERROR
    assert sil3 is False

    # Weak model where L2_self_ssd strictly lifts accuracy over both L0 and L1 -> picks L2_self_ssd
    rec4, sil4, _ = select_optimal_scaffold({
        SCAFFOLD_L0_SILENT: _lm(SCAFFOLD_L0_SILENT, 0.3333, 0.50),
        SCAFFOLD_L1_ON_ERROR: _lm(SCAFFOLD_L1_ON_ERROR, 0.50, 0.65),
        SCAFFOLD_L2_SELF_SSD: _lm(SCAFFOLD_L2_SELF_SSD, 0.8333, 0.92),
    })
    assert rec4 == SCAFFOLD_L2_SELF_SSD
    assert sil4 is False


def test_end_to_end_bwrap_calibration_and_isolated_db_anti_spoof_lookup(tmp_path: Path) -> None:
    """Runs real bwrap 3-level calibration for strong (auto-silenced) & weak (L2-helped) mocks + isolated SQLite lookup."""
    all_tasks = build_calibration_tasks()
    tasks_by_id = {t.task_id: t for t in all_tasks}
    eval_subset = [tasks_by_id["C1_rle_escape"], tasks_by_id["C2_interval_subtract"]]
    warmup_subset = [tasks_by_id["W1_slugify"]]

    def _make_coding_caller(*, needs_ssd: bool) -> Any:
        def call(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            msgs = payload["messages"]
            # Already executed once -> reply DONE
            if any(m.get("role") == "tool" for m in msgs):
                return 200, {
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "DONE"}}],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 5},
                }
            user_txt = msgs[1]["content"]
            has_ssd = "[SSD SELF-LEARNED EXPERIENCE]" in user_txt or "_cortex_dynamic_context" in payload
            task = next(t for t in all_tasks if f"`{t.task_id}`" in user_txt)
            # Strong model writes reference code on all levels; weak model only writes reference when SSD is present!
            code_to_write = task.reference_code if (not needs_ssd or has_ssd or task.split == "warmup") else task.starter_code
            py_cell = f"from pathlib import Path\nPath({task.filename!r}).write_text({code_to_write!r}, encoding='utf-8')\nprint('wrote')\n"
            return 200, {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "execute_code", "arguments": json.dumps({"code": py_cell})},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 60},
            }

        return call

    # 1) Strong model -> auto-silenced to L0_silent inside real bwrap
    fp_strong = fingerprint_endpoint("qwen4-35b-a3b", provider="lan3090", caller=_mock_probe_caller(_QWEN_ANSWERS, logprobs_map=_QWEN_LP))
    cal_strong = calibrate_scaffold_for_model(
        "qwen4-35b-a3b", fp_strong, caller=_make_coding_caller(needs_ssd=False),
        eval_tasks=eval_subset, warmup_tasks=warmup_subset, max_turns=3,
    )
    assert cal_strong.recommended_scaffold == SCAFFOLD_L0_SILENT
    assert cal_strong.auto_silenced is True
    assert cal_strong.level_metrics[SCAFFOLD_L0_SILENT].pass_rate == 1.0
    assert cal_strong.level_metrics[SCAFFOLD_L2_SELF_SSD].pass_rate == 1.0

    # 2) Weak model -> rescued by L2_self_ssd inside real bwrap
    fp_weak = fingerprint_endpoint("tiny-1.7b", provider="local", caller=_mock_probe_caller(_WEAK_ANSWERS))
    cal_weak = calibrate_scaffold_for_model(
        "tiny-1.7b", fp_weak, caller=_make_coding_caller(needs_ssd=True),
        eval_tasks=eval_subset, warmup_tasks=warmup_subset, max_turns=3,
    )
    assert cal_weak.recommended_scaffold == SCAFFOLD_L2_SELF_SSD
    assert cal_weak.auto_silenced is False
    assert cal_weak.level_metrics[SCAFFOLD_L0_SILENT].pass_rate == 0.0
    assert cal_weak.level_metrics[SCAFFOLD_L2_SELF_SSD].pass_rate == 1.0

    # 3) Persist BOTH profiles into an isolated tmp_path/control.db (never touches live data!)
    db_path = tmp_path / "control.db"
    save_calibrated_profile(db_path, fp_strong, cal_strong)
    save_calibrated_profile(db_path, fp_weak, cal_weak)

    profiles = load_calibrated_profiles(db_path)
    assert len(profiles) == 2

    # Verify native bandit_arms table received all 3 arms * 2 models = 6 rows
    con = sqlite3.connect(db_path)
    try:
        arm_count = con.execute("SELECT COUNT(*) FROM bandit_arms WHERE domain='autocalib'").fetchone()[0]
    finally:
        con.close()
    assert arm_count == 2 * len(AUTOCALIB_SCAFFOLD_LEVELS)

    # 4) Anti-spoofing DB lookup: spoofed "claude-opus-5.5" routed to qwen4 resolves to qwen4's L0_silent profile!
    fp_spoof = fingerprint_endpoint(
        "claude-opus-5.5", provider="reseller", caller=_mock_probe_caller(_QWEN_ANSWERS, logprobs_map=_QWEN_LP_FP8_JITTER)
    )
    resolved = lookup_calibrated_profile(db_path, fp_spoof)
    assert resolved is not None
    assert resolved["match_kind"] == "exact_behavior_sha256"
    assert resolved["claimed_model"] == "qwen4-35b-a3b"
    assert resolved["recommended_scaffold"] == SCAFFOLD_L0_SILENT
    assert resolved["auto_silenced"] == 1

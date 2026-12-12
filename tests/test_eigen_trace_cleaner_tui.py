"""Isolated tests for `cortex.eigen.trace_cleaner` and `cortex.eigen.tui` + CLI integration.

All filesystem, git worktree, and SQLite tests run strictly inside `tmp_path` — zero
touches to live `cortex/data/` or GPUs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eigen.autocalib import (
    EndpointFingerprint,
    LevelMetrics,
    SCAFFOLD_L0_SILENT,
    SCAFFOLD_L1_ON_ERROR,
    SCAFFOLD_L2_SELF_SSD,
    ScaffoldCalibrationResult,
    SpoofVerdict,
    save_calibrated_profile,
)
from eigen.trace_cleaner import (
    TraceCleanConfig,
    clean_trace_events,
    clean_trace_file,
    collapse_dead_end_loops,
    compact_tool_output,
    scaffold_strip,
    secret_scrub,
    trim_circular_thinking,
)
from eigen.tui import (
    BADGE_SPOOF,
    BADGE_UNVERIFIED,
    BADGE_VERIFIED,
    EigenTUI,
    ObjetivoStepView,
    RICH_AVAILABLE,
    TUIState,
    run_tui,
)
from eigen.verify import tree_fingerprint

REPO_ROOT = Path(__file__).resolve().parent.parent


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "test@eigen.local"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Eigen Test"], cwd=str(repo), check=True)
    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "notes.txt").write_text("baseline notes\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=str(repo), check=True)


def _sample_objetivo_plan_dict() -> dict:
    return {
        "objetivo_id": "obj-177c-demo",
        "objetivo_tag": "<OBJETIVO> 3 </OBJETIVO>",
        "n_subchains": 3,
        "description": "Sanitize traces and verify interactive TUI",
        "subchains": [
            {
                "step_idx": 1,
                "domain": "python",
                "prompt": "Build deterministic trace_cleaner pipeline",
                "scope_paths": ["cortex/eigen/trace_cleaner.py"],
                "oracle_cmd": "pytest tests/test_eigen_trace_cleaner_tui.py",
                "budget_tokens": 8000,
                "max_no_action_turns": 2,
                "scaffold_level": "L1",
            },
            {
                "step_idx": 2,
                "domain": "tui",
                "prompt": "Build Rich/ANSI interactive TUI with slash commands",
                "scope_paths": ["cortex/eigen/tui.py"],
                "oracle_cmd": "pytest tests/test_eigen_trace_cleaner_tui.py",
                "budget_tokens": 8000,
                "max_no_action_turns": 2,
                "scaffold_level": "L0",
            },
            {
                "step_idx": 3,
                "domain": "cli",
                "prompt": "Wire trace-clean and tui CLI commands",
                "scope_paths": ["cortex/eigen/cli.py"],
                "oracle_cmd": "python -m cortex.eigen --help",
                "budget_tokens": 4000,
                "max_no_action_turns": 2,
                "scaffold_level": "L0",
            },
        ],
    }


# ===========================================================================
# Part C1 — Trace Cleaner (`cortex.eigen.trace_cleaner`)
# ===========================================================================


def test_scaffold_strip_removes_harness_blocks_preserves_signal() -> None:
    raw = (
        "<system-reminder>Do not forget internal harness rules.</system-reminder>\n"
        "<cortex-briefing>Session 99 summary</cortex-briefing>\n"
        "<ssd-card>Cached pattern: run pytest -q</ssd-card>\n"
        "<hook-output>hook ok</hook-output>\n"
        "<!-- EIGEN-RECIPE-START -->\ncompiled recipe\n<!-- EIGEN-RECIPE-END -->\n"
        "<!-- CORTEX-V5-START -->\nrule block\n<!-- CORTEX-V5-END -->\n"
        "# EIGEN-RECIPE-START\n# shell comment\n# EIGEN-RECIPE-END\n"
        "=== SSD EXPERIENCE CARD v2 ===\nlesson 1\n=== END SSD EXPERIENCE CARD ===\n"
        "[CORTEX MEMÓRIA]\n- item A\n- item B\n\n"
        "[CORTEX GUARD] warn: check diff\n\n"
        "Actual user instruction: fix parser boundary bug in parse_item()."
    )
    cleaned, count = scaffold_strip(raw)
    assert count >= 10
    assert "Actual user instruction: fix parser boundary bug in parse_item()." in cleaned
    for forbidden in (
        "system-reminder",
        "cortex-briefing",
        "ssd-card",
        "hook-output",
        "EIGEN-RECIPE-START",
        "CORTEX-V5-START",
        "SSD EXPERIENCE CARD",
        "CORTEX MEMÓRIA",
        "CORTEX GUARD",
    ):
        assert forbidden not in cleaned


def test_collapse_dead_end_loops_rollback_retry_repair_and_oscillation() -> None:
    events = [
        # 1) Explicitly rolled-back dead-end span (should be dropped)
        {"event_type": "tool-call", "tool_name": "edit", "tool_input": {"path": "x.py"}, "rolled_back": True},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "pytest"}, "exit_code": 1, "rolled_back": True},
        {"event_type": "worktree-rollback", "summary": "reverted dead end"},
        # 2) Repeated failing tool call (4x) followed by successful fix
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "pytest -q"}, "exit_code": 1, "tool_output": "AssertionError: 1 != 2"},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "pytest -q"}, "exit_code": 1, "tool_output": "AssertionError: 1 != 2"},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "pytest -q"}, "exit_code": 1, "tool_output": "AssertionError: 1 != 2"},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "pytest -q"}, "exit_code": 1, "tool_output": "AssertionError: 1 != 2"},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "pytest -q"}, "exit_code": 0, "tool_output": "1 passed"},
        # 3) No-action wait-tax burst (4x)
        {"event_type": "llm-call", "turn_kind": "no_action", "response_text": "Thinking..."},
        {"event_type": "llm-call", "turn_kind": "no_action", "response_text": "Still thinking..."},
        {"event_type": "llm-call", "turn_kind": "no_action", "response_text": "Waiting..."},
        {"event_type": "llm-call", "turn_kind": "no_action", "response_text": "Let me check..."},
        # 4) 2-step oscillating failing cycle A, B, A, B, A, B
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "lint"}, "exit_code": 1},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "typecheck"}, "exit_code": 1},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "lint"}, "exit_code": 1},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "typecheck"}, "exit_code": 1},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "lint"}, "exit_code": 1},
        {"event_type": "tool-call", "tool_name": "bash", "tool_input": {"cmd": "typecheck"}, "exit_code": 1},
    ]

    kept, stats = collapse_dead_end_loops(events, preserve_error_fix_pairs=True, max_consecutive_repeats=1)
    assert stats.reverted_spans_collapsed == 1
    assert stats.preserved_error_fix_pairs == 1
    assert stats.collapsed_loops == 4  # rollback span + retry burst + noop burst + 2-step oscillating cycle
    assert stats.collapsed_events == len(events) - len(kept)
    assert stats.collapsed_events == 3 + 3 + 3 + 4  # 3 rolled-back + 3 retries + 3 noops + 4 oscillating
    assert len(kept) == 5  # 1 preserved error + 1 fix + 1 retained noop + 1 final oscillating pair (A, B)

    # Verify the preserved (error -> fix) pair stays adjacent with metadata
    bash_events = [e for e in kept if e.get("tool_input", {}).get("cmd") == "pytest -q"]
    assert len(bash_events) == 2
    assert bash_events[0]["exit_code"] == 1
    assert bash_events[0]["_collapsed_prior_retries"] == 3
    assert bash_events[1]["exit_code"] == 0

    # With preserve_error_fix_pairs=False, no repair pair is annotated
    kept_no_pair, stats_no_pair = collapse_dead_end_loops(events, preserve_error_fix_pairs=False)
    assert stats_no_pair.preserved_error_fix_pairs == 0
    assert len(kept_no_pair) <= len(kept)


def test_secret_scrub_zero_leaks_for_keys_pii_and_paths() -> None:
    fake_pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA1234567890\n-----END RSA PRIVATE KEY-----"
    fake_ctx = "ctx_" + "deadbeef_abcdefghijklmnopqrstuvwxyz1234"
    fake_ant = "sk-ant-" + "api03-FakeSecretValue1234567890ABCDEF"
    fake_or = "sk-or-" + "v1-1234567890abcdef1234567890abcdef"
    fake_ghp = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    fake_aws = "AKIAIOSFODNN7EXAMPLE"
    fake_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0MTIzNDUifQ.signatureTokenValue999"
    fake_bearer = "super_secret_bearer_token_999999"
    fake_xapi = "my_secret_header_value_999999"
    fake_url_pass = "TopSecretPass99"
    fake_email = "alice.dev@company.example.com"
    fake_cpf = "123.456.789-01"
    fake_cnpj = "12.345.678/0001-99"
    fake_phone = "+55 (11) 99876-5432"
    fake_ws = "/srv/private_workspace/myrepo"
    fake_home_posix = "/home/alice_dev"
    fake_home_win = r"C:\Users\AliceDev"

    raw = "\n".join(
        [
            fake_pem,
            f"ctx={fake_ctx}",
            f"ant={fake_ant}",
            f"or={fake_or}",
            f"gh={fake_ghp}",
            f"aws={fake_aws}",
            f"jwt={fake_jwt}",
            f"Authorization: Bearer {fake_bearer}",
            f"x-api-key: {fake_xapi}",
            f"url=https://admin:{fake_url_pass}@internal.example.local/api",
            f"email={fake_email} cpf={fake_cpf} cnpj={fake_cnpj} tel={fake_phone}",
            f"path1={fake_ws}/cortex/main.py",
            f"path2={fake_home_posix}/.ssh/id_ed25519",
            f"path3={fake_home_win}\\Documents\\notes.txt",
        ]
    )

    scrubbed, counts = secret_scrub(raw, workspace_roots=(fake_ws,))
    assert counts["secrets"] >= 10
    assert counts["pii"] >= 4
    assert counts["paths"] >= 3

    for leaked in (
        "MIIEpAIBAAKCAQEA1234567890",
        fake_ctx,
        fake_ant,
        fake_or,
        fake_ghp,
        fake_aws,
        fake_jwt,
        fake_bearer,
        fake_xapi,
        fake_url_pass,
        fake_email,
        fake_cpf,
        fake_cnpj,
        fake_phone,
        fake_ws,
        "alice_dev",
        "AliceDev",
    ):
        assert leaked not in scrubbed, f"Secret/PII/path leaked: {leaked!r}"

    for marker in (
        "<REDACTED_PRIVATE_KEY>",
        "<REDACTED_SECRET>",
        "<REDACTED_JWT>",
        "<REDACTED_EMAIL>",
        "<REDACTED_CPF>",
        "<REDACTED_CNPJ>",
        "<REDACTED_PHONE>",
        "<WORKSPACE>",
        "<HOME>",
    ):
        assert marker in scrubbed


def test_compact_tool_output_string_dict_and_json_string() -> None:
    lines = [f"line-{i:04d}: log payload {'x' * 40}" for i in range(250)]
    giant = "\n".join(lines)

    # 1) Plain giant string
    comp_s, did_comp, saved_b = compact_tool_output(
        giant, max_chars=1200, head_chars=300, tail_chars=300, exit_code=2
    )
    assert did_comp is True
    assert saved_b > 5000
    assert "line-0000:" in comp_s
    assert "line-0249:" in comp_s
    assert "exit_code=2" in comp_s
    assert "250 lines" in comp_s
    assert "bytes" in comp_s

    # 2) Structured dict with stdout + stderr + returncode
    payload_dict = {"stdout": giant, "stderr": giant, "returncode": 1}
    comp_d, did_comp_d, saved_d = compact_tool_output(
        payload_dict, max_chars=1200, head_chars=250, tail_chars=250
    )
    assert did_comp_d is True
    assert saved_d > 10000
    assert isinstance(comp_d, dict)
    assert comp_d["returncode"] == 1
    assert "line-0000:" in comp_d["stdout"]
    assert "line-0249:" in comp_d["stdout"]
    assert "exit_code=1" in comp_d["stderr"]

    # 3) Serialized JSON string containing stdout
    json_str = json.dumps({"stdout": giant, "stderr": "ok", "exit_code": 137})
    comp_js, did_comp_js, saved_js = compact_tool_output(
        json_str, max_chars=1200, head_chars=250, tail_chars=250
    )
    assert did_comp_js is True
    assert saved_js > 5000
    parsed = json.loads(comp_js)
    assert parsed["exit_code"] == 137
    assert "exit_code=137" in parsed["stdout"]

    # 4) Small output stays untouched
    small_out, did_small, saved_small = compact_tool_output("short output", max_chars=100)
    assert did_small is False
    assert saved_small == 0
    assert small_out == "short output"


def test_trim_circular_thinking_trims_loops_and_keeps_decisions() -> None:
    loop_clause = (
        "Wait let me check if the parser index is off by one when reading empty tokens from the buffer."
    )
    repeated_decision = "Therefore I should inspect the parser buffer boundary again right now."
    parts = (
        [loop_clause] * 8
        + ["Root cause: the parser stops one element too early when trailing newline is missing."]
        + [
            f"Wait let me check if the parser index is off by one when reading empty tokens variant {i}."
            for i in range(6)
        ]
        + [repeated_decision] * 5
        + ["Fix: update parse_stream() to flush pending token at EOF and verify with pytest."]
    )
    thinking = "\n".join(parts)

    trimmed, dropped = trim_circular_thinking(thinking, ngram_size=5, max_ngram_repeats=2, max_chars=4000)
    assert dropped >= 10
    assert len(trimmed) < len(thinking)
    assert "Root cause: the parser stops one element too early" in trimmed
    assert "Fix: update parse_stream() to flush pending token at EOF" in trimmed
    # Verbatim repeated decision kept once, duplicates trimmed
    assert trimmed.count(repeated_decision) == 1
    assert "trimmed" in trimmed


def test_clean_trace_events_and_file_roundtrip_deterministic(tmp_path: Path) -> None:
    giant_log = "\n".join(f"trace-line-{i}: {'A' * 50}" for i in range(200))
    circular_think = "\n".join(
        ["Wait maybe the cache key is wrong because the hash ignores prefix normalization."] * 8
        + ["Root cause: cache key skipped prefix canonicalization."]
        + ["Fix: call canonicalize_prefix() before hashing."]
    )
    ws = str(tmp_path / "secret_proj")
    events = [
        {
            "event_id": "e1",
            "event_type": "user-prompt",
            "role": "user",
            "prompt_text": (
                "<system-reminder>Internal prompt</system-reminder>\n"
                f"Fix auth bug in {ws}/auth.py using key sk-ant-" + "api03-FakeSecretValue1234567890ABCDEF "
                "reported by bob@example.org"
            ),
        },
        {
            "event_id": "e2",
            "event_type": "llm-call",
            "role": "assistant",
            "reasoning_content": circular_think,
            "response_text": "Running tests now.",
        },
        {
            "event_id": "e3",
            "event_type": "tool-call",
            "tool_name": "bash",
            "tool_input": {"cmd": "pytest"},
            "exit_code": 1,
            "tool_output": giant_log,
        },
        {
            "event_id": "e4",
            "event_type": "tool-call",
            "tool_name": "bash",
            "tool_input": {"cmd": "pytest"},
            "exit_code": 1,
            "tool_output": giant_log,
        },
        {
            "event_id": "e5",
            "event_type": "tool-call",
            "tool_name": "bash",
            "tool_input": {"cmd": "pytest"},
            "exit_code": 0,
            "tool_output": "12 passed",
        },
    ]

    cfg = TraceCleanConfig(workspace_roots=(ws,))
    r1 = clean_trace_events(events, config=cfg)
    r2 = clean_trace_events(events, config=cfg)

    # Strictly deterministic
    assert json.dumps(r1.events, sort_keys=True) == json.dumps(r2.events, sort_keys=True)
    assert r1.stats.to_dict() == r2.stats.to_dict()

    st = r1.stats
    assert st.input_events == 5
    assert st.output_events == 4
    assert st.orig_bytes > st.cleaned_bytes
    assert st.orig_tokens_est > st.cleaned_tokens_est
    assert st.bytes_saved > 0
    assert st.tokens_saved_est > 0
    assert st.scaffold_blocks_stripped >= 1
    assert st.collapsed_loops == 1
    assert st.preserved_error_fix_pairs == 1
    assert st.scrubbed_secrets >= 1
    assert st.scrubbed_pii >= 1
    assert st.scrubbed_paths >= 1
    assert st.compacted_tool_outputs >= 1
    assert st.trimmed_thinking_segments >= 5

    serialized = json.dumps(r1.events)
    assert "sk-ant-" + "api03-FakeSecretValue1234567890ABCDEF" not in serialized
    assert "bob@example.org" not in serialized
    assert "secret_proj" not in serialized
    assert "system-reminder" not in serialized
    assert "Root cause: cache key skipped prefix canonicalization." in serialized

    # File round-trips: .jsonl -> .jsonl and .json -> .jsonl and .jsonl -> .json
    in_jsonl = tmp_path / "raw.jsonl"
    out_jsonl = tmp_path / "clean.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    fres = clean_trace_file(in_jsonl, out_jsonl, config=cfg)
    assert fres.stats.output_events == 4
    written_lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(written_lines) == 4

    in_json = tmp_path / "raw.json"
    out_json = tmp_path / "clean.json"
    in_json.write_text(json.dumps({"events": events}), encoding="utf-8")
    fres2 = clean_trace_file(in_json, out_json, config=cfg)
    assert fres2.stats.output_events == 4
    parsed_out_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(parsed_out_json, list) and len(parsed_out_json) == 4


def test_cli_trace_clean_subprocess(tmp_path: Path) -> None:
    in_file = tmp_path / "in.jsonl"
    out_file = tmp_path / "out.jsonl"
    raw_events = [
        {
            "event_type": "user-prompt",
            "prompt_text": "<system-reminder>hidden</system-reminder>Fix ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
        }
    ]
    in_file.write_text("\n".join(json.dumps(e) for e in raw_events) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "eigen", "trace-clean", str(in_file), str(out_file)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["stats"]["scaffold_blocks_stripped"] >= 1
    assert report["stats"]["scrubbed_secrets"] >= 1
    cleaned_disk = out_file.read_text(encoding="utf-8")
    assert "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" not in cleaned_disk
    assert "<REDACTED_SECRET>" in cleaned_disk
    assert "system-reminder" not in cleaned_disk


# ===========================================================================
# Part C2 — Interactive Rich/ANSI TUI (`cortex.eigen.tui`)
# ===========================================================================


def test_tui_render_both_rich_and_ansi_fallback_widgets(tmp_path: Path) -> None:
    plan_dict = _sample_objetivo_plan_dict()
    state = TUIState(
        workspace=tmp_path,
        model="muse-ember-1.1-free",
        provider="meta",
        scaffold_level=SCAFFOLD_L1_ON_ERROR,
        workflow_mode="verify",
        p_error=0.62,
        p_loop=0.31,
        input_tokens=10000,
        cache_read_tokens=7500,
        output_tokens=1200,
        reasoning_tokens=400,
        cost_usd=0.0123,
    )
    tui = EigenTUI(state, use_rich=True)
    tui.load_objetivo_plan(plan_dict)
    tui.state.steps[0].status = "passed"
    tui.state.steps[1].status = "running"
    tui.apply_spoof_verdict(
        SpoofVerdict(
            claimed_model="muse-ember-1.1-free",
            spoof_detected=False,
            verdict_code="VERIFIED_CONSISTENT",
            reason="verified_consistent",
            observed_behavior_sha256="abcdef1234567890" * 4,
            expected_reference_sha256="abcdef1234567890" * 4,
            similarity_to_claimed=0.99,
            best_behavioral_match="muse-ember-1.1-free",
            best_match_similarity=0.99,
            inferred_capability_tier="frontier",
        )
    )
    tui.record_event({"event_type": "user-prompt", "prompt_text": "Verify trace_cleaner"})

    # 1) Rich rendering (when Rich is installed in .venv)
    if RICH_AVAILABLE:
        rich_frame = tui.render_to_str(width=110)
        for token in (
            "obj-177c-demo",
            "muse-ember-1.1-free",
            BADGE_VERIFIED,
            SCAFFOLD_L1_ON_ERROR,
            "62.0%",
            "31.0%",
            "75.0%",
            "Verify trace_cleaner",
        ):
            assert token in rich_frame

    # 2) ANSI fallback rendering (color=True and color=False)
    tui_ansi = EigenTUI(tui.state, use_rich=False, ansi_color=True)
    ansi_frame = tui_ansi.render_to_str(width=110)
    assert "\x1b[" in ansi_frame
    for token in (
        "obj-177c-demo",
        "muse-ember-1.1-free",
        BADGE_VERIFIED,
        SCAFFOLD_L1_ON_ERROR,
        "62.0%",
        "31.0%",
        "75.0%",
        "Verify trace_cleaner",
    ):
        assert token in ansi_frame

    tui_plain = EigenTUI(tui.state, use_rich=False, ansi_color=False)
    plain_frame = tui_plain.render_to_str(width=110)
    assert "\x1b[" not in plain_frame
    assert BADGE_VERIFIED in plain_frame

    # 3) Flip verdict to SPOOF and verify SPOOF badge renders in both modes
    tui.apply_spoof_verdict(
        SpoofVerdict(
            claimed_model="muse-ember-1.1-free",
            spoof_detected=True,
            verdict_code="SPOOF_DETECTED",
            reason="alias_spoof_detected",
            observed_behavior_sha256="9999999999999999" * 4,
            expected_reference_sha256="abcdef1234567890" * 4,
            similarity_to_claimed=0.22,
            best_behavioral_match="weak-proxy-model",
            best_match_similarity=0.95,
            inferred_capability_tier="weak",
        )
    )
    assert tui.state.spoof_badge == BADGE_SPOOF
    assert BADGE_SPOOF in tui.render_to_str(width=110)
    assert BADGE_SPOOF in tui_plain.render_to_str(width=110)


def test_tui_autocalib_control_db_lookup_and_model_switch(tmp_path: Path) -> None:
    db_path = tmp_path / "isolated_control.db"
    fp = EndpointFingerprint(
        claimed_model="qwen3-coder-30b",
        provider="local-llama",
        behavior_sha256="1122334455667788" * 4,
        text_behavior_sha256="8877665544332211" * 4,
        logprob_sha256=None,
        logprobs_supported=False,
        capability_score=0.92,
        capability_tier="strong",
        capability_vector={"p1": 1.0},
        response_vector={"p1": "ok"},
        logprob_signature={},
        mean_latency_ms=42.0,
    )
    cal = ScaffoldCalibrationResult(
        model_label="qwen3-coder-30b",
        behavior_sha256=fp.behavior_sha256,
        recommended_scaffold=SCAFFOLD_L2_SELF_SSD,
        auto_silenced=False,
        reason="L2_self_ssd beat L0 by +0.25",
        level_metrics={
            SCAFFOLD_L0_SILENT: LevelMetrics(
                scaffold_level=SCAFFOLD_L0_SILENT,
                tasks_passed=2,
                tasks_total=4,
                pass_rate=0.5,
                cases_passed=5,
                cases_total=10,
                case_pass_rate=0.5,
                total_tokens=2000,
                no_action_ratio=0.1,
                wall_s=3.0,
                truncation_hits=0,
            ),
            SCAFFOLD_L2_SELF_SSD: LevelMetrics(
                scaffold_level=SCAFFOLD_L2_SELF_SSD,
                tasks_passed=3,
                tasks_total=4,
                pass_rate=0.75,
                cases_passed=8,
                cases_total=10,
                case_pass_rate=0.8,
                total_tokens=2400,
                no_action_ratio=0.05,
                wall_s=3.5,
                truncation_hits=0,
            ),
        },
        ssd_card_chars=320,
    )
    save_calibrated_profile(db_path, fp, cal)

    tui = EigenTUI(TUIState(workspace=tmp_path, control_db_path=db_path), use_rich=False)
    # 1) Switch to calibrated model stored in isolated control.db -> VERIFIED + L2_self_ssd
    res_cal = tui.handle_command("/model qwen3-coder-30b")
    assert res_cal.ok is True
    assert tui.state.spoof_badge == BADGE_VERIFIED
    assert tui.state.scaffold_level == SCAFFOLD_L2_SELF_SSD
    assert tui.state.behavior_sha256 == fp.behavior_sha256
    assert res_cal.data["source"] == "control_db:VERIFIED"

    # 2) Register spoofed verdict and switch -> SPOOF
    tui.apply_spoof_verdict(
        SpoofVerdict(
            claimed_model="fake-opus-9.9",
            spoof_detected=True,
            verdict_code="SPOOF_DETECTED",
            reason="alias_spoof_detected",
            observed_behavior_sha256="deadbeef" * 8,
            expected_reference_sha256=None,
            similarity_to_claimed=None,
            best_behavioral_match="qwen3-coder-30b",
            best_match_similarity=0.96,
            inferred_capability_tier="strong",
        )
    )
    res_spoof = tui.handle_command("/model fake-opus-9.9")
    assert res_spoof.ok is True
    assert tui.state.spoof_badge == BADGE_SPOOF

    # 3) Switch to uncalibrated model -> UNVERIFIED
    res_unk = tui.handle_command("/model brand-new-unseen")
    assert res_unk.ok is True
    assert tui.state.spoof_badge == BADGE_UNVERIFIED


def test_tui_all_slash_commands_compact_mode_clean_trace_history_status_help_quit(tmp_path: Path) -> None:
    tui = EigenTUI(TUIState(workspace=tmp_path), use_rich=False, ansi_color=False)

    # /help
    r_help = tui.handle_command("/help")
    assert r_help.ok is True
    for cmd in ("/compact", "/rewind", "/mode", "/model", "/clean-trace", "/history", "/status", "/quit"):
        assert cmd in r_help.output

    # /mode (scaffold aliases + workflow modes + invalid)
    for alias, expected_scaffold in (
        ("L0", SCAFFOLD_L0_SILENT),
        ("L1", SCAFFOLD_L1_ON_ERROR),
        ("L2", SCAFFOLD_L2_SELF_SSD),
        ("L0_silent", SCAFFOLD_L0_SILENT),
    ):
        rm = tui.handle_command(f"/mode {alias}")
        assert rm.ok is True
        assert tui.state.scaffold_level == expected_scaffold

    for wf in ("plan", "build", "verify"):
        rm = tui.handle_command(f"/mode {wf}")
        assert rm.ok is True
        assert tui.state.workflow_mode == wf

    rm_bad = tui.handle_command("/mode bogus")
    assert rm_bad.ok is False

    # Plain user turn + noisy events -> /compact
    r_user = tui.handle_command("Investigate auth failure")
    assert r_user.ok is True
    tui.record_event(
        {
            "event_type": "user-prompt",
            "prompt_text": "<system-reminder>noise</system-reminder>token=sk-ant-" + "api03-FakeSecretValue1234567890ABCDEF",
        }
    )
    for _ in range(3):
        tui.record_event(
            {
                "event_type": "tool-call",
                "tool_name": "bash",
                "tool_input": {"cmd": "pytest"},
                "exit_code": 1,
                "tool_output": "x" * 4000,
            }
        )
    tui.record_event(
        {
            "event_type": "tool-call",
            "tool_name": "bash",
            "tool_input": {"cmd": "pytest"},
            "exit_code": 0,
            "tool_output": "ok",
        }
    )
    r_comp = tui.handle_command("/compact")
    assert r_comp.ok is True
    assert r_comp.data["collapsed_loops"] >= 1
    assert r_comp.data["collapsed_events"] >= 2
    assert r_comp.data["scrubbed_secrets"] >= 1
    assert r_comp.data["scaffold_blocks_stripped"] >= 1
    assert "sk-ant-" + "api03-FakeSecretValue1234567890ABCDEF" not in json.dumps(tui.state.events)

    # /clean-trace <in> <out>
    in_trace = tmp_path / "dirty.jsonl"
    out_trace = tmp_path / "sanitized.jsonl"
    in_trace.write_text(
        json.dumps({"event_type": "user-prompt", "prompt_text": "email=dev@corp.example.com"}) + "\n",
        encoding="utf-8",
    )
    r_ct = tui.handle_command(f"/clean-trace {in_trace} {out_trace}")
    assert r_ct.ok is True
    assert out_trace.is_file()
    assert "dev@corp.example.com" not in out_trace.read_text(encoding="utf-8")
    assert "<REDACTED_EMAIL>" in out_trace.read_text(encoding="utf-8")

    # /history, /status, unknown, /quit
    r_hist = tui.handle_command("/history 5")
    assert r_hist.ok is True
    assert "Snapshots (" in r_hist.output
    assert r_hist.data["snapshot_count"] >= 3

    r_stat = tui.handle_command("/status")
    assert r_stat.ok is True
    assert "Model:" in r_stat.output
    assert "Cassandra:" in r_stat.output

    r_unk = tui.handle_command("/does-not-exist")
    assert r_unk.ok is False

    r_quit = tui.handle_command("/quit")
    assert r_quit.ok is True
    assert r_quit.should_quit is True
    assert tui.state.should_quit is True


def test_tui_rewind_real_git_worktree_restores_files_and_fingerprint(tmp_path: Path) -> None:
    repo = tmp_path / "wt_repo"
    _init_git_repo(repo)
    fp0 = tree_fingerprint(repo)

    tui = EigenTUI(TUIState(workspace=repo), use_rich=False, ansi_color=False)
    assert len(tui.state.snapshots) == 1
    assert tui.state.snapshots[0].worktree.fingerprint == fp0

    # Mutate tracked file, add untracked file, stage a brand-new file, and record a user turn
    tui.handle_command("Apply risky refactor")
    (repo / "app.py").write_text("def add(a, b):\n    return a - b  # broken\n", encoding="utf-8")
    (repo / "untracked_junk.py").write_text("junk = True\n", encoding="utf-8")
    (repo / "staged_new.py").write_text("staged = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "staged_new.py"], cwd=str(repo), check=True)
    fp1 = tree_fingerprint(repo)
    assert fp1 != fp0

    # Explicit /rewind 1 restores everything cleanly and matches baseline tree_fingerprint!
    r_rw = tui.handle_command("/rewind 1")
    assert r_rw.ok is True
    assert r_rw.data["worktree_restored"] is True
    assert r_rw.data["worktree_fingerprint"] == fp0
    assert tree_fingerprint(repo) == fp0
    assert (repo / "app.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"
    assert not (repo / "untracked_junk.py").exists()
    assert not (repo / "staged_new.py").exists()
    assert len(tui.state.events) == 0

    # Also test default /rewind (no arg) when ONLY files changed after snapshot (events unchanged!)
    (repo / "notes.txt").write_text("dirty change without new event\n", encoding="utf-8")
    assert tree_fingerprint(repo) != fp0
    r_rw2 = tui.handle_command("/rewind")
    assert r_rw2.ok is True
    assert r_rw2.data["worktree_restored"] is True
    assert tree_fingerprint(repo) == fp0
    assert (repo / "notes.txt").read_text(encoding="utf-8") == "baseline notes\n"


def test_cli_tui_headless_rich_no_rich_and_stdlib_fallback(tmp_path: Path) -> None:
    plan_file = tmp_path / "plan.txt"
    plan_dict = _sample_objetivo_plan_dict()
    plan_dict.pop("objetivo_tag", None)
    plan_file.write_text(
        "<OBJETIVO> 3 </OBJETIVO>\n" + json.dumps(plan_dict, indent=2),
        encoding="utf-8",
    )

    # 1) Rich `--once` render via CLI
    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "eigen",
            "tui",
            "--workspace",
            str(tmp_path),
            "--plan",
            str(plan_file),
            "--mode",
            "L1",
            "--once",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert "obj-177c-demo" in p1.stdout
    assert SCAFFOLD_L1_ON_ERROR in p1.stdout

    # 2) Headless scripted commands in `--no-rich --no-color` fallback mode
    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "eigen",
            "tui",
            "--workspace",
            str(tmp_path),
            "--no-rich",
            "--no-color",
            "--command",
            "/mode L2",
            "--command",
            "/status",
            "--command",
            "/quit",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    assert "\x1b[" not in p2.stdout
    assert SCAFFOLD_L2_SELF_SSD in p2.stdout
    assert "Bye." in p2.stdout

    # 3) Missing --plan file returns exit code 1 cleanly
    p_missing = subprocess.run(
        [
            sys.executable,
            "-m",
            "eigen",
            "tui",
            "--plan",
            str(tmp_path / "does_not_exist.json"),
            "--once",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_missing.returncode == 1

    # 4) Verify true stdlib fallback when running under system Python without `rich`
    sys_py = Path("/usr/bin/python3")
    if sys_py.is_file():
        probe = subprocess.run(
            [
                str(sys_py),
                "-c",
                "from eigen.tui import RICH_AVAILABLE, run_tui; "
                "from pathlib import Path; "
                "import io; buf = io.StringIO(); "
                "run_tui(workspace=Path('.'), once=True, output_stream=buf); "
                "print('RICH=' + str(RICH_AVAILABLE)); "
                "assert 'EIGEN TUI' in buf.getvalue() or 'Cassandra' in buf.getvalue()",
            ],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode == 0, probe.stderr

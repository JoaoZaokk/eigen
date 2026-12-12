"""Real integration tests for eigen Layer 3 (kernel.py, splitter.py, Harness², lifecycle & CLI)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from eigen import control_store as ctrlmod
from eigen import (
    BUCKET_CLEAN_ORACLE,
    BUCKET_ORGANIC_RECOVERED,
    BUCKET_QUARANTINE_FORENSIC,
    BUCKET_SCAFFOLD_STRIP_PAIRS,
    ControlPolicy,
    EmpiricalLifecycle,
    LIFECYCLE_ADOPTED,
    LIFECYCLE_ON_TRIAL,
    LIFECYCLE_RETIRED,
    ProbeSpec,
    RECIPE_API_VERSION,
    Recipe,
    SkillSpec,
    WorkerOutcome,
    compute_within_harness_reward,
    parse_objetivo_plan,
    propose_probe_compose,
    recipe_sha256,
    run_objetivo,
    split_from_control_db,
    split_traces,
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)


def _make_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "calc.py").write_text("def mul(a: int, b: int) -> int:\n    return 0\n", encoding="utf-8")
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "tests" / "test_calc.py").write_text(
        "from calc import mul\n\n"
        "def test_mul() -> None:\n"
        "    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "eigen-l3@local")
    _git(repo, "config", "user.name", "eigen-l3")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "initial")
    return repo


# ---------------------------------------------------------------------------
# 1. <OBJETIVO> N </OBJETIVO> parser, worktree checkpoint/rollback, control.db
# ---------------------------------------------------------------------------


def test_parse_objetivo_plan_strict_validation() -> None:
    tagged = """<OBJETIVO> 2 </OBJETIVO>
```json
{
  "objetivo_id": "obj-strict",
  "n_subchains": 2,
  "subchains": [
    {"step_idx": 1, "domain": "coding", "scope_paths": ["calc.py"], "oracle_cmd": ["true"], "budget_tokens": 20000, "scaffold_level": "L2"},
    {"step_idx": 2, "domain": "coding", "scope_paths": ["calc.py"], "oracle_cmd": ["true"], "budget_tokens": 20000, "scaffold_level": "L1_minimal"}
  ]
}
```
"""
    plan = parse_objetivo_plan(tagged)
    assert plan.objetivo_id == "obj-strict"
    assert plan.n_subchains == 2
    assert [s.scaffold_level for s in plan.subchains] == ["L2", "L1"]

    # Tag count mismatch MUST raise ValueError
    with pytest.raises(ValueError, match="does not match n_subchains"):
        parse_objetivo_plan(tagged.replace("<OBJETIVO> 2 </OBJETIVO>", "<OBJETIVO> 3 </OBJETIVO>"))


def test_objetivo_two_step_worktree_checkpoint_rollback_and_control_db(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path / "repo")
    cdb = tmp_path / "control.db"
    split_dir = tmp_path / "splits"

    # Seed two bandit arms in isolated tmp_path/control.db so select_bandit_arm picks deterministically.
    con = ctrlmod.connect_control(cdb)
    try:
        ctrlmod.update_bandit_arm(
            con, domain="coding", harness="bwrap-local", provider="meta", model="muse-ember-1.1",
            recipe_sha256="r" * 64, reward=0.95, input_tokens=2000, output_tokens=500, no_action_turns=0, total_turns=4,
        )
        ctrlmod.update_bandit_arm(
            con, domain="coding", harness="bwrap-local", provider="local", model="weak-arm",
            recipe_sha256="w" * 64, reward=0.05, input_tokens=15000, output_tokens=5000, no_action_turns=3, total_turns=4,
        )
    finally:
        con.close()

    plan_text = """<OBJETIVO> 2 </OBJETIVO>
{
  "objetivo_id": "obj-worktree-2step",
  "n_subchains": 2,
  "subchains": [
    {
      "step_idx": 1,
      "domain": "coding",
      "scope_paths": ["calc.py"],
      "oracle_cmd": ["/usr/bin/python3", "-c", "import tests.test_calc as t; t.test_mul()"],
      "budget_tokens": 10000,
      "max_no_action_turns": 2,
      "scaffold_level": "L2",
      "rollback_on_fail": true
    },
    {
      "step_idx": 2,
      "domain": "coding",
      "scope_paths": ["calc.py"],
      "oracle_cmd": ["/usr/bin/python3", "-c", "import tests.test_calc as t; t.test_mul(); from calc import mul; assert mul(-2, 5) == -10"],
      "budget_tokens": 10000,
      "max_no_action_turns": 2,
      "scaffold_level": "L1",
      "rollback_on_fail": true
    }
  ]
}
"""
    plan = parse_objetivo_plan(plan_text)
    initial_head = _git(repo, "rev-parse", "HEAD").stdout.strip()

    def worker(sc, wt_dir: Path, arm: dict) -> WorkerOutcome:
        if sc.step_idx == 1:
            # Step 1 fixes mul cleanly
            (wt_dir / "calc.py").write_text("def mul(a: int, b: int) -> int:\n    return a * b\n", encoding="utf-8")
            return WorkerOutcome(
                input_tokens=1500,
                output_tokens=300,
                no_action_turns=0,
                total_turns=2,
                events=[{
                    "event_id": "ev_s1_1",
                    "event_type": "execute-code",
                    "tool_name": "execute_code",
                    "tool_input": {"code": "fix_mul()"},
                    "tool_output": {"ok": True, "returncode": 0},
                    "is_error": False,
                    "turn_kind": "action",
                    "prompt_text": "<system-reminder>harness noise</system-reminder>Fix mul",
                }],
            )
        # Step 2 intentionally corrupts calc.py so oracle fails and triggers worktree rollback!
        (wt_dir / "calc.py").write_text("def mul(a: int, b: int) -> int:\n    return 999999\n", encoding="utf-8")
        return WorkerOutcome(
            input_tokens=4000,
            output_tokens=1000,
            no_action_turns=1,
            total_turns=2,
            events=[{
                "event_id": "ev_s2_1",
                "event_type": "execute-code",
                "tool_name": "execute_code",
                "tool_input": {"code": "break_mul()"},
                "tool_output": {"ok": False, "returncode": 1, "stderr": "AssertionError"},
                "is_error": True,
                "turn_kind": "action",
            }],
        )

    rep = run_objetivo(
        plan,
        repo,
        control_db_path=cdb,
        worker_fn=worker,
        split_out_dir=split_dir,
        bandit_strategy="ucb",
        bandit_seed=7,
    )

    assert rep.passed is False
    assert rep.completed_steps == 1
    assert len(rep.steps) == 2
    assert rep.steps[0].passed is True and rep.steps[0].rolled_back is False
    assert rep.steps[0].committed_sha is not None and rep.steps[0].committed_sha != initial_head
    assert rep.steps[1].passed is False and rep.steps[1].rolled_back is True and rep.steps[1].committed_sha is None

    # Main repo MUST have Step 1's verified commit and ZERO contamination from failed Step 2!
    assert (repo / "calc.py").read_text(encoding="utf-8") == "def mul(a: int, b: int) -> int:\n    return a * b\n"
    assert _git(repo, "status", "--porcelain").stdout.strip() == ""
    # All temporary worktrees must be pruned cleanly
    wt_lines = [ln for ln in _git(repo, "worktree", "list", "--porcelain").stdout.splitlines() if ln.startswith("worktree ")]
    assert len(wt_lines) == 1

    # Verify reward math
    expected_r1 = 1.0 - 0.10 * math.log1p(1800 / 10000) - 0.25 * 0.0
    assert abs(rep.steps[0].raw_reward - expected_r1) < 1e-5

    # Verify control.db recorded both objetivo_runs + updated bandit_arms
    con = ctrlmod.connect_control(cdb)
    try:
        runs = ctrlmod.list_objetivo_runs(con, objetivo_id="obj-worktree-2step")
        assert len(runs) == 2
        by_step = {r["step_idx"]: r for r in runs}
        assert by_step[1]["oracle_verdict"] == "pass" and len(by_step[1]["git_diff_sha256"]) == 64
        assert by_step[2]["oracle_verdict"] == "fail"
        arms = ctrlmod.list_bandit_arms(con, domain="coding", harness="bwrap-local")
        assert sum(a["n_runs"] for a in arms) == 4  # 2 seeded + 2 executed
    finally:
        con.close()

    # Verify splitter routed Step 1 -> clean_oracle (with <system-reminder> stripped!) and Step 2 -> quarantine_forensic
    assert rep.split_report is not None
    assert rep.split_report["counts"][BUCKET_CLEAN_ORACLE] == 1
    assert rep.split_report["counts"][BUCKET_QUARANTINE_FORENSIC] == 1
    clean_rows = [json.loads(l) for l in (split_dir / "clean_oracle.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "<system-reminder>" not in json.dumps(clean_rows)


# ---------------------------------------------------------------------------
# 2. All 4 splitter buckets + ZERO quarantine-to-clean leakage
# ---------------------------------------------------------------------------


def test_four_bucket_trace_splitter_and_zero_quarantine_leakage(tmp_path: Path) -> None:
    runs = [
        # 1. Clean L3 passing run (also forms scaffold strip pair with #2 and #3!)
        {"run_id": "r_clean_l3", "objetivo_id": "obj-strip", "step_idx": 1, "scaffold_level": "L3_full", "oracle_verdict": "pass", "no_action_turns": 0, "total_turns": 4},
        # 2. Clean L1 passing run
        {"run_id": "r_clean_l1", "objetivo_id": "obj-strip", "step_idx": 1, "scaffold_level": "L1_minimal", "oracle_verdict": "pass", "no_action_turns": 0, "total_turns": 3},
        # 3. Clean L0 passing run
        {"run_id": "r_clean_l0", "objetivo_id": "obj-strip", "step_idx": 1, "scaffold_level": "L0_bare", "oracle_verdict": "pass", "no_action_turns": 0, "total_turns": 2},
        # 4. Organic recovered run (pass + tool error -> error_output -> repair_turn)
        {"run_id": "r_recov", "objetivo_id": "obj-rec", "step_idx": 1, "scaffold_level": "L2_hooks_only", "oracle_verdict": "pass", "no_action_turns": 0, "total_turns": 3},
        # 5-10. Six quarantine cases that MUST NEVER leak into clean_oracle!
        {"run_id": "r_q_fail", "objetivo_id": "obj-q", "step_idx": 1, "scaffold_level": "L2", "oracle_verdict": "fail", "no_action_turns": 0, "total_turns": 2},
        {"run_id": "r_q_redacted", "objetivo_id": "obj-strip", "step_idx": 1, "scaffold_level": "L2_hooks_only", "oracle_verdict": "pass", "no_action_turns": 0, "total_turns": 2},
        {"run_id": "r_q_refusal", "objetivo_id": "obj-q", "step_idx": 2, "scaffold_level": "L2", "oracle_verdict": "pass", "no_action_turns": 0, "total_turns": 2},
        {"run_id": "r_q_wait", "objetivo_id": "obj-q", "step_idx": 3, "scaffold_level": "L2", "oracle_verdict": "pass", "no_action_turns": 2, "total_turns": 4},
        {"run_id": "r_q_bad_tc", "objetivo_id": "obj-q", "step_idx": 4, "scaffold_level": "L2", "oracle_verdict": "pass", "no_action_turns": 0, "total_turns": 2},
        {"run_id": "r_q_unverified_err", "objetivo_id": "obj-q", "step_idx": 5, "scaffold_level": "L2", "oracle_verdict": "pass", "no_action_turns": 0, "total_turns": 2},
    ]

    clean_ev = lambda eid: [{
        "event_id": eid,
        "event_type": "execute-code",
        "tool_name": "execute_code",
        "tool_input": {"code": "x = 1"},
        "tool_output": {"ok": True},
        "is_error": False,
        "turn_kind": "action",
        "prompt_text": "<system-reminder>strip me</system-reminder>Implement feature",
    }]

    events_by_run = {
        "r_clean_l3": clean_ev("e1"),
        "r_clean_l1": clean_ev("e2"),
        "r_clean_l0": clean_ev("e3"),
        "r_recov": [
            {"event_id": "er1", "event_type": "execute-code", "tool_name": "execute_code", "tool_input": {"code": "1/0"}, "tool_output": {"ok": False, "stderr": "ZeroDivisionError"}, "is_error": True, "turn_kind": "action"},
            {"event_id": "er2", "event_type": "execute-code", "tool_name": "execute_code", "tool_input": {"code": "1/1"}, "tool_output": {"ok": True, "stdout": "1.0"}, "is_error": False, "turn_kind": "action"},
        ],
        "r_q_fail": clean_ev("ef"),
        "r_q_redacted": [{**clean_ev("erd")[0], "raw_payload": {"redacted_thinking": True}}],
        "r_q_refusal": [{**clean_ev("eref")[0], "assistant_text": "I cannot assist with that request."}],
        "r_q_wait": clean_ev("ew"),
        "r_q_bad_tc": [{"event_id": "ebad", "event_type": "execute-code", "tool_name": "execute_code", "tool_input": "not-a-json-dict", "is_error": False, "turn_kind": "action"}],
        "r_q_unverified_err": [
            {"event_id": "eu1", "event_type": "execute-code", "tool_name": "execute_code", "tool_input": {"code": "fail()"}, "tool_output": {"ok": False, "stderr": "boom"}, "is_error": True, "turn_kind": "action"},
        ],
    }

    rep = split_traces(runs, events_by_run, tmp_path / "buckets")
    assert rep.counts[BUCKET_CLEAN_ORACLE] == 3
    assert rep.counts[BUCKET_ORGANIC_RECOVERED] == 1
    assert rep.counts[BUCKET_SCAFFOLD_STRIP_PAIRS] == 2  # L3_full -> L1_minimal, L1_minimal -> L0_bare
    assert rep.counts[BUCKET_QUARANTINE_FORENSIC] == 6

    def load_bucket(name: str) -> list[dict]:
        return [json.loads(l) for l in Path(rep.bucket_files[name]).read_text(encoding="utf-8").splitlines() if l.strip()]

    clean_ids = {r["run_id"] for r in load_bucket(BUCKET_CLEAN_ORACLE)}
    recov_rows = load_bucket(BUCKET_ORGANIC_RECOVERED)
    recov_ids = {r["run_id"] for r in recov_rows}
    quar_ids = {r["run_id"] for r in load_bucket(BUCKET_QUARANTINE_FORENSIC)}
    strip_rows = load_bucket(BUCKET_SCAFFOLD_STRIP_PAIRS)

    # Disjointness & ZERO quarantine leakage into clean/recovered/strip_pairs!
    assert clean_ids.isdisjoint(quar_ids)
    assert recov_ids.isdisjoint(quar_ids)
    assert clean_ids.isdisjoint(recov_ids)
    assert all(r["source_run_id"] not in quar_ids and r["target_run_id"] not in quar_ids for r in strip_rows)
    assert [(r["from_scaffold"], r["to_scaffold"]) for r in strip_rows] == [
        ("L3_full", "L1_minimal"),
        ("L1_minimal", "L0_bare"),
    ]
    assert len(recov_rows[0]["tool_repair_pairs"]) == 1
    assert recov_rows[0]["tool_repair_pairs"][0]["error_output"]["stderr"] == "ZeroDivisionError"
    assert "<system-reminder>" not in json.dumps(load_bucket(BUCKET_CLEAN_ORACLE))


# ---------------------------------------------------------------------------
# 3. Bounded Harness² Propose–Probe–Compose Gate (Anti-Overfit arXiv:2609.01437)
# ---------------------------------------------------------------------------


def test_harness_square_rejects_overfit_and_accepts_generalizing_candidate(tmp_path: Path) -> None:
    base = Recipe(
        api_version=RECIPE_API_VERSION,
        id="base-rec",
        semver="1.0.0",
        domain="coding",
        instructions="Baseline concise instructions.",
        control_policy=ControlPolicy(max_turns=20, max_no_action_turns=3, scaffold_level="L2"),
        skills=[SkillSpec("s1", "Base skill", "Keep tests passing.", contract_test=["/usr/bin/python3", "-c", "assert True"])],
    )
    overfit_cand = Recipe(
        api_version=RECIPE_API_VERSION,
        id="base-rec",
        semver="1.0.1",
        domain="coding",
        instructions="Special-case only task X.",
        control_policy=ControlPolicy(max_turns=20, max_no_action_turns=2, scaffold_level="L2"),
        skills=[SkillSpec("s1", "Overfit skill", "Hardcode fix for task X.", contract_test=["/usr/bin/python3", "-c", "assert 1 == 1"])],
    )
    good_cand = Recipe(
        api_version=RECIPE_API_VERSION,
        id="base-rec",
        semver="1.0.2",
        domain="coding",
        instructions="General fix validated on held-out oracles.",
        control_policy=ControlPolicy(max_turns=20, max_no_action_turns=2, scaffold_level="L1"),
        skills=[SkillSpec("s1", "General skill", "Run deterministic checks inside bwrap.", contract_test=["/usr/bin/python3", "-c", "assert 2 * 3 == 6"])],
    )

    # 1) Missing falsification_condition rejected
    r_nofc = propose_probe_compose(
        base, overfit_cand,
        falsification_condition="short",
        failed_probe=lambda _: True,
        heldout_probes=[ProbeSpec("h1", lambda _: True)],
        workspace=tmp_path,
    )
    assert r_nofc.accepted is False and r_nofc.rejection_reason == "missing_falsification_condition"

    # 2) Overfit candidate passes failed_probe yet FAILS heldout_2 -> MUST be rejected!
    r_overfit = propose_probe_compose(
        base, overfit_cand,
        falsification_condition="Falsified if any held-out coding oracle regresses below 100% pass.",
        failed_probe=ProbeSpec("failed_task_x", lambda r: "task X" in r.instructions),
        heldout_probes=[
            ProbeSpec("heldout_1", lambda _: True),
            ProbeSpec("heldout_2", lambda r: "task X" not in r.instructions),
        ],
        workspace=tmp_path,
    )
    assert r_overfit.accepted is False
    assert r_overfit.failed_probe_passed is True
    assert r_overfit.heldout_results == {"heldout_1": True, "heldout_2": False}
    assert "heldout_regression_overfit:heldout_2" == r_overfit.rejection_reason

    # 3) Generalizing candidate passes failed_probe AND all held-out oracles -> ACCEPTED + registered!
    cdb = tmp_path / "h2_control.db"
    con = ctrlmod.connect_control(cdb)
    lc = EmpiricalLifecycle(history_path=tmp_path / "lifecycle.jsonl")
    try:
        r_ok = propose_probe_compose(
            base, good_cand,
            falsification_condition="Falsified if held-out coding oracles regress or contract_test fails.",
            failed_probe=ProbeSpec("failed_task_x", lambda r: r.control_policy.max_no_action_turns <= 2),
            heldout_probes=[
                ProbeSpec("heldout_1", lambda r: r.control_policy.scaffold_level == "L1"),
                ProbeSpec("heldout_2", lambda r: "General fix" in r.instructions),
            ],
            workspace=tmp_path,
            control_con=con,
            lifecycle=lc,
        )
        assert r_ok.accepted is True
        assert good_cand.parent_sha256 == recipe_sha256(base)
        stored = ctrlmod.get_recipe(con, r_ok.candidate_sha256)
        assert stored is not None and stored["contract_tests_passed"] == 1
        assert lc.get(r_ok.candidate_sha256).status == LIFECYCLE_ON_TRIAL
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 4. Empirical Lifecycle (on-trial -> adopted at K=3 / retired at 2 regressions)
# ---------------------------------------------------------------------------


def test_empirical_lifecycle_promotion_retirement_and_append_only_history(tmp_path: Path) -> None:
    hist_file = tmp_path / "lifecycle.jsonl"
    lc = EmpiricalLifecycle(adopt_clean_runs=3, retire_regressions=2, history_path=hist_file)

    # Candidate A: on-trial -> 2 clean runs (still on-trial) -> 3rd clean run -> adopted!
    st_a = lc.register("recipe_A")
    assert st_a.status == LIFECYCLE_ON_TRIAL
    assert lc.record_outcome("recipe_A", clean_pass=True, run_id="r1").status == LIFECYCLE_ON_TRIAL
    assert lc.record_outcome("recipe_A", clean_pass=True, run_id="r2").status == LIFECYCLE_ON_TRIAL
    assert lc.record_outcome("recipe_A", clean_pass=True, run_id="r3").status == LIFECYCLE_ADOPTED

    # Candidate B: 1 regression (still on-trial) -> 2nd regression -> retired!
    lc.register("recipe_B")
    assert lc.record_outcome("recipe_B", clean_pass=False, run_id="b1", reason="oracle_fail").status == LIFECYCLE_ON_TRIAL
    assert lc.record_outcome("recipe_B", clean_pass=False, run_id="b2", reason="oracle_fail").status == LIFECYCLE_RETIRED

    # Reload from append-only JSONL history: state & full history preserved verbatim (never deleted!)
    lc_reloaded = EmpiricalLifecycle(adopt_clean_runs=3, retire_regressions=2, history_path=hist_file)
    assert len(lc_reloaded.history) == 7  # 2 registers + 5 outcomes
    assert lc_reloaded.get("recipe_A").status == LIFECYCLE_ADOPTED
    assert lc_reloaded.get("recipe_A").clean_runs == 3
    assert lc_reloaded.get("recipe_B").status == LIFECYCLE_RETIRED
    assert lc_reloaded.get("recipe_B").regressions == 2


# ---------------------------------------------------------------------------
# 5. CLI end-to-end: objetivo + split-traces
# ---------------------------------------------------------------------------


def test_layer3_cli_objetivo_and_split_traces(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path / "cli_repo")
    cdb = tmp_path / "cli_control.db"
    split_out = tmp_path / "cli_splits"
    plan_file = tmp_path / "plan.txt"
    plan_payload = {
        "objetivo_id": "obj-cli-1",
        "n_subchains": 1,
        "subchains": [
            {
                "step_idx": 1,
                "domain": "coding",
                "scope_paths": ["calc.py"],
                "oracle_cmd": ["/usr/bin/python3", "-c", "import tests.test_calc as t; t.test_mul()"],
                "budget_tokens": 10000,
                "scaffold_level": "L2",
                "code_cells": [
                    "from pathlib import Path\n"
                    "Path('calc.py').write_text('def mul(a: int, b: int) -> int:\\n    return a * b\\n')\n"
                ],
            }
        ],
    }
    plan_file.write_text("<OBJETIVO> 1 </OBJETIVO>\n" + json.dumps(plan_payload, indent=2), encoding="utf-8")

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "eigen", *args], capture_output=True, text=True, check=False)

    r_obj = run_cli("objetivo", str(plan_file), "--repo", str(repo), "--control-db", str(cdb))
    assert r_obj.returncode == 0, r_obj.stdout + r_obj.stderr
    obj_out = json.loads(r_obj.stdout)
    assert obj_out["passed"] is True and obj_out["completed_steps"] == 1

    r_sp = run_cli("split-traces", "--control-db", str(cdb), "--out-dir", str(split_out), "--objetivo-id", "obj-cli-1")
    assert r_sp.returncode == 0, r_sp.stdout + r_sp.stderr
    sp_out = json.loads(r_sp.stdout)
    assert sp_out["counts"][BUCKET_CLEAN_ORACLE] == 1
    assert sp_out["counts"][BUCKET_QUARANTINE_FORENSIC] == 0
    assert (split_out / "clean_oracle.jsonl").is_file()


def test_split_from_control_db_blocks_envelope_wrapped_redacted_refusal_and_wait_leakage(tmp_path: Path) -> None:
    """Regression test for #64: control.db raw_zlib envelope unwrapping + cross-layer muxd/wire schemas."""
    cdb = tmp_path / "leak_control.db"
    out_dir = tmp_path / "leak_splits"
    con = ctrlmod.connect_control(cdb)
    try:
        # 1) muxd `live-redacted-thinking` + raw_payload redacted_thinking flags
        ctrlmod.record_objetivo_run(
            con, run_id="run_muxd_redacted", objetivo_id="obj-leak", step_idx=1,
            oracle_verdict="pass", scaffold_level="L2", no_action_turns=0, total_turns=2,
        )
        ctrlmod.record_trace_event(
            con, session_id="run_muxd_redacted", event_type="live-redacted-thinking",
            objetivo_id="obj-leak", step_idx=1, schema_version=2, turn_kind="thinking",
            raw_payload={"redacted_thinking": True, "redacted_thinking_count": 1},
        )

        # 2) wire.py `llm-call` with `opaque_response` carrying `anthropic:redacted_thinking`
        ctrlmod.record_objetivo_run(
            con, run_id="run_wire_redacted", objetivo_id="obj-leak", step_idx=2,
            oracle_verdict="pass", scaffold_level="L2", no_action_turns=0, total_turns=2,
        )
        ctrlmod.record_trace_event(
            con, session_id="run_wire_redacted", event_type="llm-call",
            objetivo_id="obj-leak", step_idx=2, schema_version=2, turn_kind="action",
            raw_payload={
                "opaque_response": [
                    {"kind": "anthropic:redacted_thinking", "provider": "anthropic", "sha256": "a" * 64, "byte_len": 128}
                ]
            },
        )

        # 3) Refusal nested inside raw_zlib envelope (`stop_reason == "refusal"`)
        ctrlmod.record_objetivo_run(
            con, run_id="run_refusal_env", objetivo_id="obj-leak", step_idx=3,
            oracle_verdict="pass", scaffold_level="L2", no_action_turns=0, total_turns=2,
        )
        ctrlmod.record_trace_event(
            con, session_id="run_refusal_env", event_type="llm-call",
            objetivo_id="obj-leak", step_idx=3, schema_version=2, turn_kind="action",
            raw_payload={"stop_reason": "refusal"},
        )

        # 4) Understated run-level `no_action_turns=0` while trace_events has a `no_action` turn (0.5 > 0.15)
        ctrlmod.record_objetivo_run(
            con, run_id="run_understated_wait", objetivo_id="obj-leak", step_idx=4,
            oracle_verdict="pass", scaffold_level="L2", no_action_turns=0, total_turns=2,
        )
        ctrlmod.record_trace_event(
            con, session_id="run_understated_wait", event_type="execute-code",
            objetivo_id="obj-leak", step_idx=4, schema_version=2, turn_kind="no_action",
            raw_payload={"noop_reason": "constant_print_only"},
        )
    finally:
        con.close()

    rep = split_from_control_db(cdb, out_dir, objetivo_id="obj-leak")
    assert rep.counts[BUCKET_CLEAN_ORACLE] == 0
    assert rep.counts[BUCKET_ORGANIC_RECOVERED] == 0
    assert rep.counts[BUCKET_SCAFFOLD_STRIP_PAIRS] == 0
    assert rep.counts[BUCKET_QUARANTINE_FORENSIC] == 4
    assert "redacted_thinking_count=1" in rep.quarantine_reasons["run_muxd_redacted"]
    assert "redacted_thinking_count=1" in rep.quarantine_reasons["run_wire_redacted"]
    assert "model_refusal" in rep.quarantine_reasons["run_refusal_env"]
    assert any("no_action_ratio_exceeded" in r for r in rep.quarantine_reasons["run_understated_wait"])


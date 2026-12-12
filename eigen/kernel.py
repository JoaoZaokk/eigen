"""Layer 3 <OBJETIVO> N </OBJETIVO> kernel, git worktree rollback, Harness² gate & empirical lifecycle."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .recipe import Recipe, VALID_SCAFFOLD_LEVELS, recipe_sha256, validate_recipe
from .runner import CodeRunner, RunnerConfig
from .sandbox import SandboxConfig
from .splitter import SplitReport, split_traces
from .verify import (
    DEFAULT_BOOKKEEPING_EXCLUDES,
    TaskPack,
    VerifyReport,
    _git_status_entries,
    checkpoint_guard,
    screen_lesson,
    verify_pack,
)

_OBJETIVO_TAG_RE = re.compile(r"<OBJETIVO>\s*(\d+)\s*</OBJETIVO>", re.I)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)

LIFECYCLE_ON_TRIAL = "on-trial"
LIFECYCLE_ADOPTED = "adopted"
LIFECYCLE_RETIRED = "retired"
DEFAULT_ADOPT_CLEAN_RUNS = 3
DEFAULT_RETIRE_REGRESSIONS = 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_short_scaffold(level: str | None) -> str:
    raw = (level or "L2").strip().upper()
    if raw.startswith("L3"):
        return "L3"
    if raw.startswith("L2"):
        return "L2"
    if raw.startswith("L1"):
        return "L1"
    if raw.startswith("L0"):
        return "L0"
    return raw


# ---------------------------------------------------------------------------
# 1. Strict <OBJETIVO> N </OBJETIVO> Master Plan IR
# ---------------------------------------------------------------------------


@dataclass
class SubchainSpec:
    step_idx: int
    domain: str
    scope_paths: list[str]
    oracle_cmd: str | list[str]
    budget_tokens: int = 50_000
    max_no_action_turns: int = 3
    scaffold_level: str = "L2"
    rollback_on_fail: bool = True
    consumes: list[str] = field(default_factory=list)
    code_cells: list[str] = field(default_factory=list)
    prompt: str = ""
    kind: str = "task"
    falsification_condition: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SubchainSpec":
        oc = data.get("oracle_cmd")
        oracle_cmd: str | list[str] = [str(x) for x in oc] if isinstance(oc, list) else str(oc or "")
        return cls(
            step_idx=int(data["step_idx"]),
            domain=str(data.get("domain") or "general"),
            scope_paths=[str(p) for p in (data.get("scope_paths") or [])],
            oracle_cmd=oracle_cmd,
            budget_tokens=int(data.get("budget_tokens", 50_000)),
            max_no_action_turns=int(data.get("max_no_action_turns", 3)),
            scaffold_level=_normalize_short_scaffold(data.get("scaffold_level", "L2")),
            rollback_on_fail=bool(data.get("rollback_on_fail", True)),
            consumes=[str(c) for c in (data.get("consumes") or [])],
            code_cells=[str(c) for c in (data.get("code_cells") or [])],
            prompt=str(data.get("prompt") or ""),
            kind=str(data.get("kind") or "task"),
            falsification_condition=data.get("falsification_condition"),
        )


@dataclass
class ObjetivoPlan:
    objetivo_id: str
    n_subchains: int
    subchains: list[SubchainSpec]
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_objetivo_plan(source: str | Path | dict[str, Any]) -> ObjetivoPlan:
    """Strictly parse `<OBJETIVO> N </OBJETIVO>` text/JSON into a validated ObjetivoPlan."""
    tag_n: int | None = None
    data: dict[str, Any]

    if isinstance(source, dict):
        data = source
    else:
        raw = source.read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
        m_tag = _OBJETIVO_TAG_RE.search(raw)
        if m_tag:
            tag_n = int(m_tag.group(1))
            rest = raw[m_tag.end() :].strip()
        else:
            rest = raw.strip()
        m_fence = _FENCED_JSON_RE.search(rest)
        json_str = m_fence.group(1) if m_fence else rest
        try:
            parsed = json.loads(json_str)
        except ValueError as exc:
            raise ValueError(f"Invalid <OBJETIVO> JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("<OBJETIVO> plan must be a JSON object.")
        data = parsed

    if tag_n is None and isinstance(data.get("objetivo_tag"), str):
        m_tag = _OBJETIVO_TAG_RE.search(data["objetivo_tag"])
        if m_tag:
            tag_n = int(m_tag.group(1))

    obj_id = str(data.get("objetivo_id") or "").strip()
    if not obj_id:
        raise ValueError("objetivo_id is required in <OBJETIVO> plan.")
    if "n_subchains" not in data:
        raise ValueError("n_subchains is required in <OBJETIVO> plan.")
    n_sub = int(data["n_subchains"])
    if n_sub < 1:
        raise ValueError(f"n_subchains must be >= 1, got {n_sub}")
    if tag_n is not None and tag_n != n_sub:
        raise ValueError(f"<OBJETIVO> {tag_n} </OBJETIVO> tag does not match n_subchains={n_sub}")

    raw_subs = data.get("subchains")
    if not isinstance(raw_subs, list) or len(raw_subs) != n_sub:
        raise ValueError(
            f"subchains length ({len(raw_subs) if isinstance(raw_subs, list) else 0}) "
            f"must strictly equal n_subchains={n_sub}"
        )

    subs: list[SubchainSpec] = []
    seen_steps: set[int] = set()
    for item in raw_subs:
        if not isinstance(item, dict):
            raise ValueError("Each subchain entry must be a JSON object.")
        sc = SubchainSpec.from_dict(item)
        if sc.step_idx < 1 or sc.step_idx in seen_steps:
            raise ValueError(f"subchain step_idx must be unique and >= 1, got {sc.step_idx}")
        seen_steps.add(sc.step_idx)
        if not sc.scope_paths:
            raise ValueError(f"subchain step {sc.step_idx} requires non-empty scope_paths")
        if (isinstance(sc.oracle_cmd, str) and not sc.oracle_cmd.strip()) or (
            isinstance(sc.oracle_cmd, list) and not sc.oracle_cmd
        ):
            raise ValueError(f"subchain step {sc.step_idx} requires non-empty oracle_cmd")
        if sc.budget_tokens <= 0:
            raise ValueError(f"subchain step {sc.step_idx} budget_tokens must be > 0")
        if sc.max_no_action_turns < 1:
            raise ValueError(f"subchain step {sc.step_idx} max_no_action_turns must be >= 1")
        if sc.scaffold_level not in VALID_SCAFFOLD_LEVELS:
            raise ValueError(f"subchain step {sc.step_idx} invalid scaffold_level={sc.scaffold_level!r}")
        subs.append(sc)
    subs.sort(key=lambda s: s.step_idx)
    return ObjetivoPlan(
        objetivo_id=obj_id,
        n_subchains=n_sub,
        subchains=subs,
        description=str(data.get("description") or ""),
    )


# ---------------------------------------------------------------------------
# 2. Within-Harness Reward & Worktree Subchain Execution
# ---------------------------------------------------------------------------


def compute_within_harness_reward(
    passed: bool,
    total_tokens: int,
    budget_tokens: int,
    no_action_ratio: float,
    *,
    lambda_tok: float = 0.10,
    lambda_wait: float = 0.25,
) -> float:
    """R = I[pass] - lambda_tok * log(1 + tok / budget) - lambda_wait * no_action_ratio."""
    tok_pen = float(lambda_tok) * math.log1p(max(0, int(total_tokens)) / float(max(1, int(budget_tokens))))
    wait_pen = float(lambda_wait) * max(0.0, min(1.0, float(no_action_ratio)))
    return (1.0 if passed else 0.0) - tok_pen - wait_pen


@dataclass
class WorkerOutcome:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    no_action_turns: int = 0
    total_turns: int = 1
    cost_usd: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)


WorkerCallback = Callable[[SubchainSpec, Path, dict[str, Any]], WorkerOutcome | None]


@dataclass
class SubchainExecutionResult:
    run_id: str
    step_idx: int
    domain: str
    passed: bool
    oracle_verdict: str
    rolled_back: bool
    committed_sha: str | None
    git_diff_sha256: str
    raw_reward: float
    selected_arm: dict[str, Any]
    verify_report: dict[str, Any]
    exit_code: int
    wall_ms: int
    trace_class: str


@dataclass
class ObjetivoRunResult:
    objetivo_id: str
    passed: bool
    completed_steps: int
    total_steps: int
    steps: list[SubchainExecutionResult] = field(default_factory=list)
    split_report: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git(repo: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=check,
    )


def _compute_diff_sha256(wt_dir: Path) -> str:
    h = hashlib.sha256()
    diff_p = _git(wt_dir, "diff", "HEAD")
    h.update(diff_p.stdout.encode("utf-8", errors="replace"))
    untracked = _git(wt_dir, "ls-files", "--others", "--exclude-standard")
    for rel in sorted(untracked.stdout.splitlines()):
        p = wt_dir / rel
        if p.is_file():
            h.update(f"\nUNTRACKED:{rel}\n".encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def _default_code_worker(
    subchain: SubchainSpec,
    wt_dir: Path,
    arm: dict[str, Any],
    *,
    run_id: str,
    objetivo_id: str,
    post_url: str | None = None,
) -> WorkerOutcome:
    if not subchain.code_cells:
        return WorkerOutcome(total_turns=1, no_action_turns=0, events=[])
    rcfg = RunnerConfig(
        workspace=wt_dir,
        max_no_action_turns=subchain.max_no_action_turns,
        scaffold_level=subchain.scaffold_level,
        session_id=run_id,
        objetivo_id=objetivo_id,
        recipe_sha256=str(arm.get("recipe_sha256") or "") or None,
        harness=str(arm.get("harness") or "bwrap-local"),
        provider=str(arm.get("provider") or "") or None,
        post_url=post_url,
    )
    with CodeRunner(rcfg) as runner:
        summary = runner.run_cells(subchain.code_cells)
    return WorkerOutcome(
        no_action_turns=summary.no_action_turns,
        total_turns=max(1, summary.turns_executed),
        events=[t.trace_event for t in summary.turns if t.trace_event],
    )


def _ensure_git_identity(wt_dir: Path) -> None:
    if not _git(wt_dir, "config", "user.email").stdout.strip():
        _git(wt_dir, "config", "user.email", "eigen@local")
    if not _git(wt_dir, "config", "user.name").stdout.strip():
        _git(wt_dir, "config", "user.name", "eigen")


def run_objetivo(
    plan: ObjetivoPlan,
    repo_root: Path,
    *,
    control_db_path: Path,
    worker_fn: WorkerCallback | None = None,
    split_out_dir: Path | None = None,
    default_harness: str = "bwrap-local",
    default_provider: str = "local",
    default_model: str = "default",
    default_recipe_sha256: str = "",
    bandit_strategy: str = "thompson",
    bandit_seed: int | None = None,
    stop_on_fail: bool = True,
    post_url: str | None = None,
    lambda_tok: float = 0.10,
    lambda_wait: float = 0.25,
    lifecycle: "EmpiricalLifecycle | None" = None,
) -> ObjetivoRunResult:
    """Execute `<OBJETIVO> N </OBJETIVO>` subchains in isolated git worktrees with rollback, bandit & splitter."""
    from . import control_store as ctrlmod

    repo = repo_root.resolve()
    con = ctrlmod.connect_control(control_db_path)
    step_results: list[SubchainExecutionResult] = []
    recorded_runs: list[dict[str, Any]] = []
    events_by_run: dict[str, list[dict[str, Any]]] = {}

    try:
        for sc in plan.subchains:
            t0 = time.monotonic()
            run_id = f"run_{plan.objetivo_id}_s{sc.step_idx}_{uuid.uuid4().hex[:8]}"

            arm = ctrlmod.select_bandit_arm(
                con,
                domain=sc.domain,
                harness=default_harness,
                strategy=bandit_strategy,
                seed=bandit_seed,
            ) or {
                "arm_key": ctrlmod.bandit_arm_key(
                    domain=sc.domain,
                    harness=default_harness,
                    provider=default_provider,
                    model=default_model,
                    recipe_sha256=default_recipe_sha256,
                ),
                "domain": sc.domain,
                "harness": default_harness,
                "provider": default_provider,
                "model": default_model,
                "recipe_sha256": default_recipe_sha256,
            }

            wt_parent = Path(tempfile.mkdtemp(prefix=f"eigen_wt_{plan.objetivo_id}_s{sc.step_idx}_"))
            wt_dir = wt_parent / "worktree"
            rolled_back = False
            committed_sha: str | None = None
            diff_sha = ""
            vrep: VerifyReport | None = None
            outcome = WorkerOutcome()

            try:
                add_proc = _git(repo, "worktree", "add", "--detach", str(wt_dir), "HEAD")
                if add_proc.returncode != 0:
                    raise RuntimeError(f"git worktree add failed: {add_proc.stderr.strip()}")

                if worker_fn is not None:
                    res_w = worker_fn(sc, wt_dir, arm)
                    if res_w is not None:
                        outcome = res_w
                else:
                    outcome = _default_code_worker(
                        sc, wt_dir, arm, run_id=run_id, objetivo_id=plan.objetivo_id, post_url=post_url
                    )

                pack = TaskPack(
                    task_id=f"{plan.objetivo_id}:step-{sc.step_idx}",
                    files=list(sc.scope_paths),
                    scope_paths=list(sc.scope_paths),
                    consumes=list(sc.consumes),
                    checks=[sc.oracle_cmd],
                    max_files=max(3, len(sc.scope_paths)),
                    kind=sc.kind,
                    falsification_condition=sc.falsification_condition,
                    objetivo_id=plan.objetivo_id,
                    step_idx=sc.step_idx,
                    recipe_sha256=str(arm.get("recipe_sha256") or "") or None,
                    scaffold_level=sc.scaffold_level,
                    session_id=run_id,
                    provider=str(arm.get("provider") or "") or None,
                    harness=str(arm.get("harness") or default_harness),
                )
                vrep = verify_pack(
                    pack,
                    wt_dir,
                    sandbox_config=SandboxConfig(workspace=wt_dir, timeout_s=30.0),
                    post_url=post_url,
                )
                cg = checkpoint_guard(vrep.fingerprint, wt_dir)
                passed = bool(vrep.passed and cg.ok)
                diff_sha = _compute_diff_sha256(wt_dir)

                if passed:
                    dirty_paths = [rel for _, rel in _git_status_entries(wt_dir, DEFAULT_BOOKKEEPING_EXCLUDES)]
                    if dirty_paths:
                        _ensure_git_identity(wt_dir)
                        _git(wt_dir, "add", "--", *dirty_paths, check=True)
                        _git(wt_dir, "commit", "-q", "-m", f"eigen({plan.objetivo_id}): step {sc.step_idx}", check=True)
                        committed_sha = _git(wt_dir, "rev-parse", "HEAD", check=True).stdout.strip()
                else:
                    rolled_back = bool(sc.rollback_on_fail)
            finally:
                _git(repo, "worktree", "remove", "--force", str(wt_dir))
                _git(repo, "worktree", "prune")
                shutil.rmtree(wt_parent, ignore_errors=True)

            # Fast-forward main repo ONLY after worktree passed verification & was cleanly removed.
            if committed_sha is not None:
                ff = _git(repo, "merge", "--ff-only", committed_sha)
                if ff.returncode != 0:
                    raise RuntimeError(f"Failed to fast-forward verified commit {committed_sha}: {ff.stderr}")

            assert vrep is not None
            wall_ms = int((time.monotonic() - t0) * 1000)
            tot_tokens = outcome.input_tokens + outcome.output_tokens
            tot_turns = max(1, outcome.total_turns)
            nar = max(0.0, min(1.0, outcome.no_action_turns / float(tot_turns)))
            raw_reward = compute_within_harness_reward(
                passed, tot_tokens, sc.budget_tokens, nar, lambda_tok=lambda_tok, lambda_wait=lambda_wait
            )
            clamped_reward = max(0.0, min(1.0, raw_reward))
            exit_code = (
                vrep.check_results[-1].returncode
                if vrep.check_results
                else (0 if passed else 1)
            )
            oracle_cmd_str = sc.oracle_cmd if isinstance(sc.oracle_cmd, str) else " ".join(sc.oracle_cmd)
            trace_class = str(vrep.trace_event.get("trace_class") or ("oracle_pass" if passed else "oracle_fail"))

            run_row = ctrlmod.record_objetivo_run(
                con,
                run_id=run_id,
                objetivo_id=plan.objetivo_id,
                step_idx=sc.step_idx,
                recipe_sha256=str(arm.get("recipe_sha256") or "") or None,
                harness=str(arm.get("harness") or default_harness),
                provider=str(arm.get("provider") or default_provider),
                model=str(arm.get("model") or default_model),
                scaffold_level=sc.scaffold_level,
                oracle_cmd=oracle_cmd_str,
                oracle_verdict="pass" if passed else "fail",
                exit_code=exit_code,
                input_tokens=outcome.input_tokens,
                output_tokens=outcome.output_tokens,
                cache_read_tokens=outcome.cache_read_tokens,
                no_action_turns=outcome.no_action_turns,
                total_turns=tot_turns,
                wall_ms=wall_ms,
                cost_usd=outcome.cost_usd,
                trace_class=trace_class,
                git_diff_sha256=diff_sha,
            )
            ctrlmod.update_bandit_arm(
                con,
                domain=sc.domain,
                harness=str(arm.get("harness") or default_harness),
                provider=str(arm.get("provider") or default_provider),
                model=str(arm.get("model") or default_model),
                recipe_sha256=str(arm.get("recipe_sha256") or ""),
                reward=clamped_reward,
                input_tokens=outcome.input_tokens,
                output_tokens=outcome.output_tokens,
                cache_read_tokens=outcome.cache_read_tokens,
                no_action_turns=outcome.no_action_turns,
                total_turns=tot_turns,
            )

            all_evs = list(outcome.events)
            if vrep.trace_event:
                all_evs.append(vrep.trace_event)
            events_by_run[run_id] = all_evs
            recorded_runs.append(run_row)

            # Persist trace events to control.db as well for downstream split_from_control_db.
            for ev in all_evs:
                ctrlmod.record_trace_event(
                    con,
                    session_id=run_id,
                    event_type=str(ev.get("event_type") or "execute-code"),
                    event_id=str(ev.get("event_id") or "") or None,
                    ts=str(ev.get("ts") or "") or None,
                    silo=str(ev.get("silo") or "default"),
                    node_id=str(ev.get("node_id") or "local"),
                    harness=str(ev.get("harness") or default_harness),
                    cwd=str(repo),
                    tool_name=ev.get("tool_name"),
                    tool_input=ev.get("tool_input"),
                    tool_output=ev.get("tool_output"),
                    is_error=bool(ev.get("is_error", False)),
                    raw_payload=ev.get("raw_payload"),
                    schema_version=2,
                    provider=ev.get("provider"),
                    objetivo_id=plan.objetivo_id,
                    step_idx=sc.step_idx,
                    recipe_sha256=str(arm.get("recipe_sha256") or "") or None,
                    scaffold_level=sc.scaffold_level,
                    turn_kind=ev.get("turn_kind"),
                    latency_ms=ev.get("latency_ms"),
                    trace_class=ev.get("trace_class"),
                )

            if lifecycle is not None and arm.get("recipe_sha256"):
                lifecycle.record_outcome(
                    str(arm["recipe_sha256"]),
                    clean_pass=passed,
                    run_id=run_id,
                    reason=vrep.attribution_reason if not passed else "oracle_pass",
                )

            step_results.append(
                SubchainExecutionResult(
                    run_id=run_id,
                    step_idx=sc.step_idx,
                    domain=sc.domain,
                    passed=passed,
                    oracle_verdict="pass" if passed else "fail",
                    rolled_back=rolled_back,
                    committed_sha=committed_sha,
                    git_diff_sha256=diff_sha,
                    raw_reward=round(raw_reward, 6),
                    selected_arm=arm,
                    verify_report=vrep.to_dict(),
                    exit_code=exit_code,
                    wall_ms=wall_ms,
                    trace_class=trace_class,
                )
            )
            if not passed and stop_on_fail:
                break
    finally:
        con.close()

    split_rep: SplitReport | None = None
    if split_out_dir is not None:
        split_rep = split_traces(recorded_runs, events_by_run, split_out_dir)

    overall_pass = len(step_results) == plan.n_subchains and all(s.passed for s in step_results)
    return ObjetivoRunResult(
        objetivo_id=plan.objetivo_id,
        passed=overall_pass,
        completed_steps=sum(1 for s in step_results if s.passed),
        total_steps=plan.n_subchains,
        steps=step_results,
        split_report=split_rep.to_dict() if split_rep else None,
    )


# ---------------------------------------------------------------------------
# 3. Bounded Harness² Propose–Probe–Compose Gate (Anti-Overfit arXiv:2609.01437)
# ---------------------------------------------------------------------------


@dataclass
class ProbeSpec:
    name: str
    probe_fn: Callable[[Recipe], bool]


@dataclass
class HarnessSquareResult:
    accepted: bool
    base_sha256: str
    candidate_sha256: str
    falsification_condition: str
    failed_probe_passed: bool
    heldout_results: dict[str, bool] = field(default_factory=dict)
    rejection_reason: str = ""
    validation_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def propose_probe_compose(
    base_recipe: Recipe,
    candidate_recipe: Recipe,
    *,
    falsification_condition: str,
    failed_probe: ProbeSpec | Callable[[Recipe], bool],
    heldout_probes: Sequence[ProbeSpec | Callable[[Recipe], bool]],
    workspace: Path | None = None,
    run_contract_tests: bool = True,
    control_con: sqlite3.Connection | None = None,
    lifecycle: "EmpiricalLifecycle | None" = None,
) -> HarnessSquareResult:
    """Bounded Harness² gate: falsification_condition + validate_recipe + target probe + held-out oracles."""
    base_sha = recipe_sha256(base_recipe)
    cand_sha = recipe_sha256(candidate_recipe)
    fc = (falsification_condition or "").strip()

    if cand_sha == base_sha:
        return HarnessSquareResult(False, base_sha, cand_sha, fc, False, rejection_reason="no_op_recipe_diff")
    if len(fc) < 10:
        return HarnessSquareResult(False, base_sha, cand_sha, fc, False, rejection_reason="missing_falsification_condition")
    fc_scr = screen_lesson(fc)
    if not fc_scr.ok:
        return HarnessSquareResult(
            False, base_sha, cand_sha, fc, False,
            rejection_reason=f"falsification_condition_screen_failed:{','.join(fc_scr.reasons)}",
        )
    if not heldout_probes:
        return HarnessSquareResult(False, base_sha, cand_sha, fc, False, rejection_reason="missing_heldout_oracles")

    val = validate_recipe(candidate_recipe, workspace=workspace, run_contract_tests=run_contract_tests)
    if not val.ok:
        return HarnessSquareResult(
            False, base_sha, cand_sha, fc, False,
            rejection_reason="candidate_recipe_validation_failed",
            validation_errors=val.errors,
        )

    f_fn = failed_probe.probe_fn if isinstance(failed_probe, ProbeSpec) else failed_probe
    if not bool(f_fn(candidate_recipe)):
        return HarnessSquareResult(False, base_sha, cand_sha, fc, False, rejection_reason="failed_target_probe")

    heldout_res: dict[str, bool] = {}
    failed_heldout: list[str] = []
    for idx, hp in enumerate(heldout_probes):
        name = hp.name if isinstance(hp, ProbeSpec) else f"heldout_{idx}"
        fn = hp.probe_fn if isinstance(hp, ProbeSpec) else hp
        ok_h = bool(fn(candidate_recipe))
        heldout_res[name] = ok_h
        if not ok_h:
            failed_heldout.append(name)

    if failed_heldout:
        return HarnessSquareResult(
            accepted=False,
            base_sha256=base_sha,
            candidate_sha256=cand_sha,
            falsification_condition=fc,
            failed_probe_passed=True,
            heldout_results=heldout_res,
            rejection_reason=f"heldout_regression_overfit:{','.join(failed_heldout)}",
        )

    # Compose: link lineage and register on-trial / control.db recipe.
    candidate_recipe.parent_sha256 = base_sha
    composed_sha = recipe_sha256(candidate_recipe)
    if control_con is not None:
        from . import control_store as ctrlmod

        ctrlmod.register_recipe(
            control_con,
            id=candidate_recipe.id,
            semver=candidate_recipe.semver,
            domain=candidate_recipe.domain,
            parent_sha256=base_sha,
            yaml_text=json.dumps(candidate_recipe.to_canonical_dict(), sort_keys=True),
            contract_tests_passed=True,
            recipe_sha256=composed_sha,
        )
    if lifecycle is not None:
        lifecycle.register(
            composed_sha,
            kind="recipe",
            metadata={"parent_sha256": base_sha, "falsification_condition": fc, "id": candidate_recipe.id},
        )

    return HarnessSquareResult(
        accepted=True,
        base_sha256=base_sha,
        candidate_sha256=composed_sha,
        falsification_condition=fc,
        failed_probe_passed=True,
        heldout_results=heldout_res,
    )


# ---------------------------------------------------------------------------
# 4. Empirical Lifecycle (on-trial -> adopted at K=3 / retired at 2 regressions)
# ---------------------------------------------------------------------------


@dataclass
class LifecycleState:
    entity_id: str
    kind: str = "recipe"
    status: str = LIFECYCLE_ON_TRIAL
    clean_runs: int = 0
    consecutive_clean: int = 0
    regressions: int = 0
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EmpiricalLifecycle:
    """Append-only empirical lifecycle tracker: on-trial -> adopted (K=3) / retired (2 regressions)."""

    def __init__(
        self,
        *,
        adopt_clean_runs: int = DEFAULT_ADOPT_CLEAN_RUNS,
        retire_regressions: int = DEFAULT_RETIRE_REGRESSIONS,
        history_path: Path | None = None,
    ) -> None:
        if adopt_clean_runs < 1 or retire_regressions < 1:
            raise ValueError("adopt_clean_runs and retire_regressions must be >= 1")
        self.adopt_clean_runs = adopt_clean_runs
        self.retire_regressions = retire_regressions
        self.history_path = history_path
        self._states: dict[str, LifecycleState] = {}
        self.history: list[dict[str, Any]] = []
        if history_path is not None and history_path.is_file():
            self._replay_history(history_path)

    def _append_event(self, ev: dict[str, Any]) -> None:
        self.history.append(ev)
        if self.history_path is not None:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, sort_keys=True, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def _apply_event(self, ev: dict[str, Any]) -> LifecycleState:
        eid = str(ev["entity_id"])
        ts = str(ev.get("ts") or _utc_now())
        kind = str(ev.get("kind") or "recipe")
        st = self._states.get(eid)
        if st is None:
            st = LifecycleState(entity_id=eid, kind=kind, status=LIFECYCLE_ON_TRIAL, created_at=ts, updated_at=ts)
            self._states[eid] = st
        ev_type = ev.get("event")
        if ev_type == "register":
            if isinstance(ev.get("metadata"), dict):
                st.metadata.update(ev["metadata"])
            st.updated_at = ts
        elif ev_type == "outcome":
            if ev.get("clean_pass"):
                st.clean_runs += 1
                st.consecutive_clean += 1
                if st.status == LIFECYCLE_ON_TRIAL and st.clean_runs >= self.adopt_clean_runs:
                    st.status = LIFECYCLE_ADOPTED
            else:
                st.regressions += 1
                st.consecutive_clean = 0
                if st.regressions >= self.retire_regressions:
                    st.status = LIFECYCLE_RETIRED
            st.updated_at = ts
        return st

    def _replay_history(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            self.history.append(ev)
            self._apply_event(ev)

    def register(self, entity_id: str, *, kind: str = "recipe", metadata: dict[str, Any] | None = None) -> LifecycleState:
        ev = {
            "ts": _utc_now(),
            "event": "register",
            "entity_id": entity_id,
            "kind": kind,
            "metadata": dict(metadata or {}),
        }
        st = self._apply_event(ev)
        ev["status_after"] = st.status
        self._append_event(ev)
        return st

    def record_outcome(
        self,
        entity_id: str,
        *,
        clean_pass: bool,
        run_id: str = "",
        reason: str = "",
        kind: str = "recipe",
    ) -> LifecycleState:
        prev_status = self._states[entity_id].status if entity_id in self._states else LIFECYCLE_ON_TRIAL
        ev = {
            "ts": _utc_now(),
            "event": "outcome",
            "entity_id": entity_id,
            "kind": self._states[entity_id].kind if entity_id in self._states else kind,
            "clean_pass": bool(clean_pass),
            "run_id": run_id,
            "reason": reason,
            "status_before": prev_status,
        }
        st = self._apply_event(ev)
        ev["status_after"] = st.status
        self._append_event(ev)
        return st

    def get(self, entity_id: str) -> LifecycleState | None:
        return self._states.get(entity_id)

    def all_states(self) -> dict[str, LifecycleState]:
        return dict(self._states)

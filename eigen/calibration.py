"""Dual clean/broken gate calibration with pre-committed JSONL expectations (unify/writer_tests rule)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from .sandbox import SandboxConfig
from .verify import (
    AttributionClass,
    CheckpointResult,
    LintResult,
    ScreenResult,
    TaskPack,
    VerifyReport,
    verify_pack,
)

T = TypeVar("T")


@dataclass
class CalibrationReport:
    ok: bool
    commitment_id: str
    clean_passed: bool
    broken_failed: bool
    failure_mode_matched: bool
    expected_failure_mode: str | None = None
    actual_failure_mode: str | None = None
    log_path: str | None = None
    errors: list[str] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _append_jsonl(log_path: Path | None, records: list[dict[str, Any]], items: list[dict[str, Any]]) -> None:
    records.extend(items)
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _interpret_outcome(result: Any) -> tuple[bool, str | None, str]:
    if isinstance(result, VerifyReport):
        mode = result.attribution.value if result.attribution else None
        extra = " ".join(
            [result.attribution_reason, *result.lint_errors, *result.scope_violations]
            + [f"{w.kind}:{w.detail}" for w in result.weakened_tests]
        )
        return result.passed, mode, extra.strip()
    if isinstance(result, ScreenResult):
        mode = result.reasons[0] if result.reasons else None
        return result.ok, mode, "; ".join(result.reasons)
    if isinstance(result, LintResult):
        mode = AttributionClass.CASE_DEFINITION.value if not result.ok else None
        return result.ok, mode, "; ".join(result.errors)
    if isinstance(result, CheckpointResult):
        mode = result.attribution.value if result.attribution else None
        return result.ok, mode, result.reason
    if isinstance(result, dict):
        passed = bool(result.get("passed", result.get("ok", False)))
        mode = result.get("failure_mode") or result.get("attribution")
        detail = str(result.get("reason") or result.get("detail") or result.get("reasons") or "")
        return passed, (str(mode) if mode is not None else None), detail
    if isinstance(result, tuple) and len(result) == 2:
        passed, mode = bool(result[0]), result[1]
        return passed, (str(mode) if mode is not None else None), str(mode or "")
    raise TypeError(f"Unsupported gate_fn return type: {type(result).__name__}")


def self_check_gate(
    gate_fn: Callable[[T], Any],
    clean_fixture: T,
    broken_fixture: T,
    *,
    expected_failure_mode: str | None = None,
    log_path: Path | None = None,
) -> CalibrationReport:
    """Calibrate a gate: pre-commit expectations to JSONL, verify clean PASSES & broken FAILS."""
    ts = _utc_now()
    cid = hashlib.sha256(f"{ts}:{expected_failure_mode}:{id(gate_fn)}".encode("utf-8")).hexdigest()[:16]
    records: list[dict[str, Any]] = []

    # Step 1: Pre-commit expectations to JSONL *before* running gate_fn on either fixture.
    _append_jsonl(
        log_path,
        records,
        [
            {
                "phase": "pre_commit",
                "ts": ts,
                "commitment_id": cid,
                "fixture": "clean",
                "expected_pass": True,
                "expected_failure_mode": None,
            },
            {
                "phase": "pre_commit",
                "ts": ts,
                "commitment_id": cid,
                "fixture": "broken",
                "expected_pass": False,
                "expected_failure_mode": expected_failure_mode,
            },
        ],
    )

    # Step 2: Execute clean and broken fixtures.
    clean_passed, clean_mode, clean_detail = _interpret_outcome(gate_fn(clean_fixture))
    broken_passed, broken_mode, broken_detail = _interpret_outcome(gate_fn(broken_fixture))
    broken_failed = not broken_passed

    if expected_failure_mode is None:
        mode_matched = broken_failed
    else:
        exp_l = expected_failure_mode.lower()
        haystack = f"{broken_mode or ''} {broken_detail}".lower()
        mode_matched = broken_failed and (exp_l in haystack)

    errors: list[str] = []
    if not clean_passed:
        errors.append(f"clean_fixture unexpectedly FAILED (mode={clean_mode}, detail={clean_detail})")
    if not broken_failed:
        errors.append("broken_fixture unexpectedly PASSED (gate failed to catch defect)")
    elif not mode_matched:
        errors.append(
            f"broken_fixture failed on unexpected mode: expected {expected_failure_mode!r}, "
            f"got mode={broken_mode!r} detail={broken_detail!r}"
        )

    ok = clean_passed and broken_failed and mode_matched
    _append_jsonl(
        log_path,
        records,
        [
            {
                "phase": "observed",
                "ts": _utc_now(),
                "commitment_id": cid,
                "fixture": "clean",
                "actual_pass": clean_passed,
                "actual_failure_mode": clean_mode,
                "matched": clean_passed,
            },
            {
                "phase": "observed",
                "ts": _utc_now(),
                "commitment_id": cid,
                "fixture": "broken",
                "actual_pass": broken_passed,
                "actual_failure_mode": broken_mode,
                "matched": broken_failed and mode_matched,
            },
            {
                "phase": "verdict",
                "ts": _utc_now(),
                "commitment_id": cid,
                "ok": ok,
                "errors": errors,
            },
        ],
    )
    return CalibrationReport(
        ok=ok,
        commitment_id=cid,
        clean_passed=clean_passed,
        broken_failed=broken_failed,
        failure_mode_matched=mode_matched,
        expected_failure_mode=expected_failure_mode,
        actual_failure_mode=broken_mode,
        log_path=str(log_path) if log_path is not None else None,
        errors=errors,
        records=records,
    )


def _init_fixture_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    tests_dir = repo / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "test_app.py").write_text(
        "from app import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    for args in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "eigen@local"],
        ["git", "config", "user.name", "eigen"],
        ["git", "add", "."],
        ["git", "commit", "-q", "-m", "init"],
    ):
        subprocess.run(args, cwd=str(repo), check=True, capture_output=True)


def builtin_self_check(log_path: Path | None = None) -> CalibrationReport:
    """Run built-in dual clean/broken verification calibration through real bwrap sandbox."""
    with tempfile.TemporaryDirectory(prefix="eigen_selfcheck_") as td:
        root = Path(td)
        clean_repo, broken_repo = root / "clean", root / "broken"
        _init_fixture_repo(clean_repo)
        _init_fixture_repo(broken_repo)

        # Clean edit: valid change in scope; tests untouched and passing.
        (clean_repo / "app.py").write_text(
            "def add(a: int, b: int) -> int:\n    return int(a) + int(b)\n", encoding="utf-8"
        )
        # Broken edit: weakens test with tautology `assert True` (anti-tamper must catch).
        (broken_repo / "tests" / "test_app.py").write_text(
            "from app import add\n\ndef test_add() -> None:\n    assert True\n", encoding="utf-8"
        )

        def run_gate(repo: Path) -> VerifyReport:
            pack = TaskPack(
                task_id=f"selfcheck-{repo.name}",
                files=["app.py", "tests/test_app.py"],
                consumes=["app.py:1-2"],
                checks=[["/usr/bin/python3", "-c", "import tests.test_app as t; t.test_add()"]],
            )
            return verify_pack(pack, repo, sandbox_config=SandboxConfig(workspace=repo, timeout_s=15.0))

        effective_log = log_path or (root / "calibration.jsonl")
        return self_check_gate(
            run_gate,
            clean_repo,
            broken_repo,
            expected_failure_mode="SHARED_CONTRACT",
            log_path=effective_log,
        )

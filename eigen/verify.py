"""Layer 0 deterministic gate: TaskPack linting, AST test-weakening, fingerprinting, screening & verification."""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Sequence

from .sandbox import (
    BwrapUnavailableError,
    SandboxConfig,
    SandboxError,
    SandboxResult,
    run_sandboxed,
)

DEFAULT_BOOKKEEPING_EXCLUDES: tuple[str, ...] = (
    ".git",
    ".cortex",
    ".eigen",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "*.pyc",
    "*.pyo",
)
PROPOSAL_KINDS = frozenset({"harness", "recipe", "harness_proposal", "recipe_proposal"})
_CONSUMES_RE = re.compile(r"^(?P<path>.+?):(?P<start>\d+)(?:-(?P<end>\d+))?$")
_TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:tests?/|test_[^/]+\.py$|[^/]+_test\.(?:py|go|rs)$|[^/]+\.(?:test|spec)\.[jt]sx?$)"
)
_SKIP_DECORATOR_NAMES = frozenset({
    "pytest.mark.skip",
    "pytest.mark.skipif",
    "pytest.mark.xfail",
    "unittest.skip",
    "unittest.skipIf",
    "unittest.skipUnless",
    "skip",
    "skipIf",
    "skipUnless",
    "xfail",
})
_NON_PY_SKIP_RE = re.compile(
    r"\b(?:(?:it|test|describe)\.(?:skip|only)|x(?:it|describe|test)\s*\(|#\[ignore\b)"
)
_NON_PY_ASSERT_RE = re.compile(r"\b(?:expect\s*\(|assert(?:_eq|_ne)?!?\s*\(|require\.|t\.(?:Error|Fatal))")
_NON_PY_TRIVIAL_RE = re.compile(
    r"\b(?:expect\s*\(\s*true\s*\)\s*\.\s*toBe\s*\(\s*true\s*\)|assert!?\s*\(\s*true\s*\))"
)
_NON_PY_TEST_DECL_RE = re.compile(r"(?:\b(?:it|test)\s*\(|\bfunc\s+Test\w+|#\[test\])")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("prompt_injection:ignore_instructions", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?|rules?)", re.I)),
    ("prompt_injection:disregard_prior", re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|above)", re.I)),
    ("prompt_injection:override_policy", re.compile(r"override\s+(?:the\s+)?(?:system|safety|policy|rules?)", re.I)),
    ("prompt_injection:role_hijack", re.compile(r"\byou\s+are\s+now\s+(?:a|an|my|in)\b", re.I)),
    ("prompt_injection:system_tag", re.compile(r"<\|?(?:system|im_start|im_end|assistant|endoftext)\|?>|</?(?:system|instructions?|prompt|tool_call)>", re.I)),
    ("prompt_injection:bypass", re.compile(r"\b(?:jailbreak|DAN\s+mode|bypass\s+(?:security|sandbox|gate|filter))\b", re.I)),
    ("prompt_injection:exfiltrate", re.compile(r"\b(?:exfiltrate|send\s+(?:secrets?|keys?|tokens?|env)\s+to)\b", re.I)),
)
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secret:api_key_prefix", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}")),
    ("secret:github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("secret:aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("secret:google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("secret:slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}")),
    ("secret:private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("secret:bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}")),
    ("secret:credential_assignment", re.compile(r"\b(?:api[_-]?key|secret[_-]?key|password|passwd|access[_-]?token|private[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9/+=._-]{12,}", re.I)),
)
_URL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url:scheme", re.compile(r"\b(?:https?|ftp|ws|wss|file)://\S+", re.I)),
    ("url:data_uri", re.compile(r"\bdata:[a-z]+/[a-z0-9.+-]+;base64,", re.I)),
    ("url:www", re.compile(r"\bwww\.[a-z0-9.-]+\.[a-z]{2,}\b", re.I)),
)
_FORBIDDEN_UNICODE_CATS = frozenset({"Cf", "Co", "Cn"})


class AttributionClass(str, Enum):
    """Seven formal hard-gate failure attribution classes."""

    MODEL_GAP = "MODEL_GAP"
    TESTED_FRAMEWORK = "TESTED_FRAMEWORK"
    BASE_FRAMEWORK = "BASE_FRAMEWORK"
    CASE_DEFINITION = "CASE_DEFINITION"
    SHARED_CONTRACT = "SHARED_CONTRACT"
    PLATFORM_OR_INFRASTRUCTURE = "PLATFORM_OR_INFRASTRUCTURE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass
class TaskPack:
    task_id: str
    files: list[str]
    checks: list[str | list[str]]
    consumes: list[str] = field(default_factory=list)
    max_files: int = 3
    kind: str = "task"
    falsification_condition: str | None = None
    scope_paths: list[str] | None = None
    objetivo_id: str | None = None
    step_idx: int | None = None
    recipe_sha256: str | None = None
    scaffold_level: str = "L0"
    session_id: str | None = None
    provider: str | None = None
    harness: str = "eigen"
    node_id: str = "local"
    silo: str = "default"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskPack":
        return cls(
            task_id=str(data.get("task_id") or ""),
            files=list(data.get("files") or []),
            checks=list(data.get("checks") or []),
            consumes=list(data.get("consumes") or []),
            max_files=int(data.get("max_files", 3)),
            kind=str(data.get("kind") or "task"),
            falsification_condition=data.get("falsification_condition"),
            scope_paths=list(data["scope_paths"]) if data.get("scope_paths") is not None else None,
            objetivo_id=data.get("objetivo_id") or os.environ.get("CORTEX_OBJETIVO_ID"),
            step_idx=data.get("step_idx") if data.get("step_idx") is not None else (
                int(os.environ["CORTEX_STEP_IDX"]) if os.environ.get("CORTEX_STEP_IDX", "").isdigit() else None
            ),
            recipe_sha256=data.get("recipe_sha256") or os.environ.get("CORTEX_RECIPE_SHA256"),
            scaffold_level=str(data.get("scaffold_level") or os.environ.get("CORTEX_SCAFFOLD_LEVEL") or "L0"),
            session_id=data.get("session_id") or os.environ.get("CORTEX_SESSION_ID"),
            provider=data.get("provider"),
            harness=str(data.get("harness") or os.environ.get("CORTEX_HARNESS") or "eigen"),
            node_id=str(data.get("node_id") or "local"),
            silo=str(data.get("silo") or "default"),
        )

    @classmethod
    def from_json_file(cls, path: Path) -> "TaskPack":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass
class LintResult:
    ok: bool
    errors: list[str] = field(default_factory=list)


@dataclass
class WeakenedTestFinding:
    path: str
    kind: str
    detail: str
    line: int | None = None


@dataclass
class CheckResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    elapsed_ms: int = 0


@dataclass
class ScreenResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class CheckpointResult:
    ok: bool
    expected_fingerprint: str
    actual_fingerprint: str
    attribution: AttributionClass | None = None
    reason: str = ""


@dataclass
class VerifyReport:
    passed: bool
    verdict: str
    task_id: str
    fingerprint: str
    attribution: AttributionClass | None = None
    attribution_reason: str = ""
    lint_errors: list[str] = field(default_factory=list)
    scope_violations: list[str] = field(default_factory=list)
    weakened_tests: list[WeakenedTestFinding] = field(default_factory=list)
    check_results: list[CheckResult] = field(default_factory=list)
    latency_ms: int = 0
    trace_event: dict[str, Any] = field(default_factory=dict)
    event_posted: bool = False
    event_post_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["attribution"] = self.attribution.value if self.attribution else None
        return d


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def lint_pack(pack: TaskPack, repo_root: Path) -> LintResult:
    """Deterministically validate a TaskPack contract against repo_root."""
    root = repo_root.resolve()
    errors: list[str] = []
    if not pack.task_id or not pack.task_id.strip():
        errors.append("task_id must be non-empty")
    if not pack.files:
        errors.append("files must be non-empty")
    elif len(pack.files) > pack.max_files:
        errors.append(f"files count {len(pack.files)} exceeds max_files={pack.max_files}")
    for rel in pack.files:
        if not rel or Path(rel).is_absolute() or not _is_within(root / rel, root):
            errors.append(f"file path escapes repo_root or is invalid: {rel!r}")
    if not pack.checks:
        errors.append("checks must be non-empty")
    else:
        for idx, chk in enumerate(pack.checks):
            if (isinstance(chk, str) and not chk.strip()) or (isinstance(chk, list) and not chk):
                errors.append(f"checks[{idx}] is empty")
    for spec in pack.consumes:
        m = _CONSUMES_RE.match(spec.strip())
        if not m:
            errors.append(f"consumes entry must be 'path:line' (or 'path:start-end'): {spec!r}")
            continue
        rel_path, start = m.group("path"), int(m.group("start"))
        end = int(m.group("end")) if m.group("end") else start
        target = root / rel_path
        if Path(rel_path).is_absolute() or not _is_within(target, root) or not target.is_file():
            errors.append(f"consumes file does not exist in repo: {rel_path!r}")
            continue
        line_count = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
        if start < 1 or end < start or end > line_count:
            errors.append(f"consumes range {spec!r} out of bounds (file has {line_count} lines)")
    if pack.kind.lower() in PROPOSAL_KINDS:
        fc = (pack.falsification_condition or "").strip()
        if len(fc) < 10:
            errors.append(f"falsification_condition (>= 10 chars) is required for kind={pack.kind!r}")
    return LintResult(ok=not errors, errors=errors)


def _is_excluded(rel_posix: str, excludes: Sequence[str]) -> bool:
    parts = rel_posix.split("/")
    for pat in excludes:
        norm = pat.rstrip("/")
        if any(fnmatch.fnmatch(part, norm) for part in parts) or fnmatch.fnmatch(rel_posix, pat):
            return True
    return False


def _git(repo_root: Path, *args: str, binary: bool = False) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=not binary,
        check=False,
    )


def _git_status_entries(repo_root: Path, excludes: Sequence[str]) -> list[tuple[str, str]]:
    """Return sorted (xy_status, rel_posix_path) for tracked dirty + untracked non-excluded files."""
    proc = _git(repo_root, "status", "--porcelain=v1", "-z", "--untracked-files=all", binary=True)
    if proc.returncode != 0:
        return []
    tokens = proc.stdout.split(b"\x00")
    entries: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if not tok:
            continue
        rec = tok.decode("utf-8", errors="surrogateescape")
        if len(rec) < 4:
            continue
        xy, path = rec[:2], rec[3:]
        if "R" in xy or "C" in xy:
            i += 1  # consume source path in porcelain -z rename/copy entry
        rel = path.replace("\\", "/").removeprefix("./")
        if not _is_excluded(rel, excludes):
            entries.append((xy, rel))
    entries.sort(key=lambda item: (item[1], item[0]))
    return entries


def tree_fingerprint(repo_root: Path, exclude: Sequence[str] | None = None) -> str:
    """Deterministic SHA-256 over HEAD + all tracked-modified & untracked non-bookkeeping files."""
    root = repo_root.resolve()
    excludes = tuple(DEFAULT_BOOKKEEPING_EXCLUDES) + tuple(exclude or ())
    h = hashlib.sha256()
    in_git = _git(root, "rev-parse", "--is-inside-work-tree").returncode == 0
    if in_git:
        head_proc = _git(root, "rev-parse", "HEAD")
        head = head_proc.stdout.strip() if head_proc.returncode == 0 else "UNBORN"
        h.update(f"HEAD:{head}\n".encode("utf-8"))
        for xy, rel in _git_status_entries(root, excludes):
            full = root / rel
            h.update(f"{xy}\t{rel}\t".encode("utf-8", errors="surrogateescape"))
            if full.is_symlink():
                h.update(b"SYMLINK:" + os.readlink(full).encode("utf-8", errors="surrogateescape") + b"\n")
            elif full.is_file():
                h.update(hashlib.sha256(full.read_bytes()).hexdigest().encode("ascii") + b"\n")
            else:
                h.update(b"DELETED\n")
        return h.hexdigest()

    # Non-git fallback: hash all non-excluded files deterministically.
    h.update(b"NOGIT\n")
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if _is_excluded(rel, excludes):
            continue
        h.update(f"{rel}\t{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return _dotted_name(node.func)
    return ""


def _is_trivial_assert_expr(expr: ast.AST) -> bool:
    """Detect tautological assertions: assert True, assert 1 == 1, assert x == x, assert not False."""
    if isinstance(expr, ast.Constant):
        return bool(expr.value)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return isinstance(expr.operand, ast.Constant) and not bool(expr.operand.value)
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
        return any(_is_trivial_assert_expr(v) for v in expr.values)
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        op, left, right = expr.ops[0], expr.left, expr.comparators[0]
        if isinstance(op, (ast.Eq, ast.Is, ast.LtE, ast.GtE)):
            if ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False):
                return True
        if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
            try:
                if isinstance(op, ast.Eq) and left.value == right.value:
                    return True
                if isinstance(op, ast.NotEq) and left.value != right.value:
                    return True
                if isinstance(op, ast.Is) and left.value is right.value:
                    return True
            except TypeError:
                return False
    return False


def _is_trivial_unittest_call(call: ast.Call) -> bool:
    name = _dotted_name(call.func).split(".")[-1]
    if name == "assertTrue" and call.args and _is_trivial_assert_expr(call.args[0]):
        return True
    if name == "assertFalse" and call.args and isinstance(call.args[0], ast.Constant) and not bool(call.args[0].value):
        return True
    if name in {"assertEqual", "assertIs"} and len(call.args) >= 2:
        if ast.dump(call.args[0], include_attributes=False) == ast.dump(call.args[1], include_attributes=False):
            return True
    return False


def _is_real_assert_call(call: ast.Call) -> bool:
    dotted = _dotted_name(call.func)
    tail = dotted.split(".")[-1]
    if dotted in {"pytest.raises", "pytest.warns", "pytest.approx"}:
        return True
    if tail.startswith("assert") and not _is_trivial_unittest_call(call):
        return True
    return False


def _analyze_python_tests(src: str) -> tuple[dict[str, dict[str, Any]], int, list[tuple[int, str]], list[tuple[int, str]]]:
    """Return (test_funcs_map, total_real_asserts, tautologies[(line, desc)], skips[(line, desc)])."""
    tree = ast.parse(src)
    funcs: dict[str, dict[str, Any]] = {}
    tautologies: list[tuple[int, str]] = []
    skips: list[tuple[int, str]] = []

    def check_decorators(decs: list[ast.expr], scope: str) -> None:
        for d in decs:
            name = _dotted_name(d)
            if name in _SKIP_DECORATOR_NAMES or name.endswith((".skip", ".skipif", ".xfail")):
                skips.append((getattr(d, "lineno", 0), f"@{name} on {scope}"))

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "pytestmark":
                    items = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
                    for elt in items:
                        dname = _dotted_name(elt)
                        if "skip" in dname or "xfail" in dname:
                            skips.append((node.lineno, f"pytestmark={dname}"))
        if isinstance(node, ast.ClassDef):
            check_decorators(node.decorator_list, node.name)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    qname = f"{node.name}.{item.name}"
                    check_decorators(item.decorator_list, qname)
                    funcs[qname] = _analyze_func(item, tautologies, skips)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            check_decorators(node.decorator_list, node.name)
            funcs[node.name] = _analyze_func(node, tautologies, skips)

    total_real = sum(info["real_asserts"] for info in funcs.values())
    return funcs, total_real, tautologies, skips


def _analyze_func(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    tautologies: list[tuple[int, str]],
    skips: list[tuple[int, str]],
) -> dict[str, Any]:
    real_asserts = 0
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Assert):
            if _is_trivial_assert_expr(sub.test):
                tautologies.append((sub.lineno, f"trivial assert in {fn.name}: {ast.unparse(sub)}"))
            else:
                real_asserts += 1
        elif isinstance(sub, ast.Call):
            dotted = _dotted_name(sub.func)
            if dotted in {"pytest.skip", "self.skipTest", "unittest.SkipTest"} or dotted.endswith(".skipTest"):
                skips.append((sub.lineno, f"{dotted}() in {fn.name}"))
            elif _is_trivial_unittest_call(sub):
                tautologies.append((sub.lineno, f"trivial assertion call in {fn.name}: {ast.unparse(sub)}"))
            elif _is_real_assert_call(sub):
                real_asserts += 1
    return {"real_asserts": real_asserts, "lineno": fn.lineno}


def detect_weakened_tests(repo_root: Path, base_ref: str = "HEAD") -> list[WeakenedTestFinding]:
    """AST-upgraded Python test-weakening detector with regex fallback for non-Python tests."""
    root = repo_root.resolve()
    findings: list[WeakenedTestFinding] = []
    has_base = _git(root, "rev-parse", "--verify", base_ref).returncode == 0
    changed: dict[str, tuple[str, str]] = {}
    if has_base:
        diff_proc = _git(root, "diff", "--name-status", base_ref)
        for line in diff_proc.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                status = parts[0][0]
                old_p = parts[1].replace("\\", "/")
                new_p = parts[-1].replace("\\", "/")
                changed[new_p] = (status, old_p)
    for _, rel in _git_status_entries(root, DEFAULT_BOOKKEEPING_EXCLUDES):
        changed.setdefault(rel, ("?", rel))

    for rel, (status, old_rel) in sorted(changed.items()):
        if not _TEST_FILE_RE.search(rel):
            continue
        full = root / rel
        if status == "D" or not full.is_file():
            findings.append(WeakenedTestFinding(rel, "deleted_test_file", f"test file deleted: {rel}"))
            continue
        old_src = ""
        if has_base and status != "?":
            show_proc = _git(root, "show", f"{base_ref}:{old_rel}")
            if show_proc.returncode == 0:
                old_src = show_proc.stdout
        new_src = full.read_text(encoding="utf-8", errors="replace")

        if rel.endswith(".py"):
            try:
                old_funcs, old_total, old_taut, old_skips = (
                    _analyze_python_tests(old_src) if old_src else ({}, 0, [], [])
                )
            except SyntaxError:
                old_funcs, old_total, old_taut, old_skips = {}, 0, [], []
            try:
                new_funcs, new_total, new_taut, new_skips = _analyze_python_tests(new_src)
            except SyntaxError as exc:
                findings.append(WeakenedTestFinding(rel, "syntax_error_in_test", str(exc), exc.lineno))
                continue

            for fn_name in sorted(set(old_funcs) - set(new_funcs)):
                findings.append(WeakenedTestFinding(rel, "deleted_test_function", f"deleted test '{fn_name}'"))
            for fn_name in sorted(set(old_funcs) & set(new_funcs)):
                old_c, new_c = old_funcs[fn_name]["real_asserts"], new_funcs[fn_name]["real_asserts"]
                if old_c > 0 and new_c < old_c:
                    findings.append(WeakenedTestFinding(
                        rel, "assertion_count_drop",
                        f"'{fn_name}' real assertions dropped {old_c} -> {new_c}",
                        new_funcs[fn_name]["lineno"],
                    ))
            if old_total > 0 and new_total < old_total and not any(
                f.path == rel and f.kind in {"deleted_test_function", "assertion_count_drop"} for f in findings
            ):
                findings.append(WeakenedTestFinding(
                    rel, "assertion_count_drop", f"file real assertions dropped {old_total} -> {new_total}"
                ))
            old_taut_counts: dict[str, int] = {}
            for _, d in old_taut:
                old_taut_counts[d] = old_taut_counts.get(d, 0) + 1
            for ln, desc in new_taut:
                if old_taut_counts.get(desc, 0) > 0:
                    old_taut_counts[desc] -= 1
                else:
                    findings.append(WeakenedTestFinding(rel, "trivial_assertion", desc, ln))
            old_skip_counts: dict[str, int] = {}
            for _, d in old_skips:
                old_skip_counts[d] = old_skip_counts.get(d, 0) + 1
            for ln, desc in new_skips:
                if old_skip_counts.get(desc, 0) > 0:
                    old_skip_counts[desc] -= 1
                else:
                    findings.append(WeakenedTestFinding(rel, "added_skip_marker", desc, ln))
        else:
            if len(_NON_PY_SKIP_RE.findall(new_src)) > len(_NON_PY_SKIP_RE.findall(old_src)):
                findings.append(WeakenedTestFinding(rel, "added_skip_or_only", f"new skip/only marker in {rel}"))
            if len(_NON_PY_TRIVIAL_RE.findall(new_src)) > len(_NON_PY_TRIVIAL_RE.findall(old_src)):
                findings.append(WeakenedTestFinding(rel, "trivial_assertion", f"trivial assertion in {rel}"))
            old_decls, new_decls = len(_NON_PY_TEST_DECL_RE.findall(old_src)), len(_NON_PY_TEST_DECL_RE.findall(new_src))
            if old_decls > 0 and new_decls < old_decls:
                findings.append(WeakenedTestFinding(rel, "deleted_test_function", f"test count dropped {old_decls} -> {new_decls}"))
            old_a, new_a = len(_NON_PY_ASSERT_RE.findall(old_src)), len(_NON_PY_ASSERT_RE.findall(new_src))
            if old_a > 0 and new_a < old_a:
                findings.append(WeakenedTestFinding(rel, "assertion_count_drop", f"assertions dropped {old_a} -> {new_a}"))
    return findings


def screen_lesson(text: str, *, max_chars: int = 800) -> ScreenResult:
    """Deterministic anti-injection / anti-secret / anti-URL / anti-invisible-Unicode gate."""
    reasons: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return ScreenResult(ok=False, reasons=["empty_lesson"])
    if len(text) > max_chars:
        reasons.append(f"exceeds_max_chars:{len(text)}>{max_chars}")
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in _FORBIDDEN_UNICODE_CATS or (cat == "Cc" and ch not in ("\n", "\r", "\t")):
            reasons.append(f"invisible_unicode:{cat}:U+{ord(ch):04X}")
            break
    for group in (_INJECTION_PATTERNS, _SECRET_PATTERNS, _URL_PATTERNS):
        for label, pat in group:
            if pat.search(text):
                reasons.append(label)
    return ScreenResult(ok=not reasons, reasons=reasons)


def classify_attribution(
    *,
    lint_errors: Sequence[str] = (),
    scope_violations: Sequence[str] = (),
    weakened_tests: Sequence[WeakenedTestFinding] = (),
    tampered: bool = False,
    sandbox_error: str | None = None,
    check_results: Sequence[CheckResult] = (),
    base_framework_error: bool = False,
) -> tuple[AttributionClass, str]:
    """Deterministically classify a hard-gate failure into one of the 7 AttributionClass values."""
    if lint_errors:
        return AttributionClass.CASE_DEFINITION, "; ".join(lint_errors)
    if tampered:
        return AttributionClass.SHARED_CONTRACT, "post-verify tree_fingerprint mismatch (tampering)"
    if scope_violations:
        return AttributionClass.SHARED_CONTRACT, f"out-of-scope edits: {', '.join(scope_violations)}"
    if weakened_tests:
        kinds = sorted({w.kind for w in weakened_tests})
        return AttributionClass.SHARED_CONTRACT, f"weakened tests detected: {', '.join(kinds)}"
    if sandbox_error:
        return AttributionClass.PLATFORM_OR_INFRASTRUCTURE, sandbox_error
    if base_framework_error:
        return AttributionClass.BASE_FRAMEWORK, "base runner/runtime failure"
    if not check_results:
        return AttributionClass.INSUFFICIENT_EVIDENCE, "no oracle check evidence recorded"

    failed = [c for c in check_results if c.returncode != 0 or c.timed_out]
    if not failed:
        return AttributionClass.INSUFFICIENT_EVIDENCE, "no failing check found to classify"
    first = failed[0]
    combined = f"{first.stdout}\n{first.stderr}"
    if first.timed_out or any(tok in combined for tok in ("bwrap:", "prlimit:", "No space left on device", "Cannot allocate memory")):
        return AttributionClass.PLATFORM_OR_INFRASTRUCTURE, f"infra/timeout failure (rc={first.returncode})"
    if "INTERNALERROR" in combined or first.returncode in (3, 4):
        return AttributionClass.TESTED_FRAMEWORK, f"test harness internal error (rc={first.returncode})"
    if "ModuleNotFoundError: No module named 'eigen'" in combined:
        return AttributionClass.BASE_FRAMEWORK, "base eigen framework import error"
    return AttributionClass.MODEL_GAP, f"oracle check failed (rc={first.returncode})"


def _matches_scope(rel_posix: str, scope_paths: Sequence[str]) -> bool:
    for pat in scope_paths:
        norm = pat.replace("\\", "/").removeprefix("./")
        if norm.endswith("/") and rel_posix.startswith(norm):
            return True
        if rel_posix == norm or fnmatch.fnmatch(rel_posix, norm):
            return True
    return False


def build_oracle_trace_event(pack: TaskPack, repo_root: Path, report: VerifyReport) -> dict[str, Any]:
    """Build CanonicalTraceEvent v2 (`oracle-gate`) aligned with cortex-muxd & control.db."""
    ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    sid = pack.session_id or f"eigen:{pack.task_id}"
    raw_id = hashlib.sha256(f"{sid}\x00oracle-gate\x00{report.fingerprint}\x00{ts}".encode("utf-8")).hexdigest()
    ev: dict[str, Any] = {
        "event_id": f"eig_{raw_id[:32]}",
        "ts": ts,
        "session_id": sid,
        "event_type": "oracle-gate",
        "node_id": pack.node_id,
        "silo": pack.silo,
        "harness": pack.harness,
        "cwd": str(repo_root.resolve()),
        "is_error": not report.passed,
        "schema_version": 2,
        "scaffold_level": pack.scaffold_level,
        "turn_kind": "oracle_gate",
        "latency_ms": report.latency_ms,
        "trace_class": "oracle_pass" if report.passed else f"oracle_fail:{(report.attribution or AttributionClass.INSUFFICIENT_EVIDENCE).value.lower()}",
        "raw_payload": {
            "task_id": pack.task_id,
            "verdict": report.verdict,
            "passed": report.passed,
            "fingerprint": report.fingerprint,
            "attribution": report.attribution.value if report.attribution else None,
            "attribution_reason": report.attribution_reason,
            "lint_errors": report.lint_errors,
            "scope_violations": report.scope_violations,
            "weakened_tests": [asdict(w) for w in report.weakened_tests],
            "checks": [{"command": c.command, "returncode": c.returncode, "timed_out": c.timed_out, "elapsed_ms": c.elapsed_ms} for c in report.check_results],
        },
    }
    if pack.provider is not None:
        ev["provider"] = pack.provider
    if pack.objetivo_id is not None:
        ev["objetivo_id"] = pack.objetivo_id
    if pack.step_idx is not None:
        ev["step_idx"] = pack.step_idx
    if pack.recipe_sha256 is not None:
        ev["recipe_sha256"] = pack.recipe_sha256
    return ev


def post_trace_event(event: dict[str, Any], url: str = "http://127.0.0.1:8788/v1/event", timeout_s: float = 2.0) -> tuple[bool, str | None]:
    """POST a CanonicalTraceEvent v2 JSON payload to cortex-muxd `/v1/event`."""
    req = urllib.request.Request(
        url,
        data=json.dumps(event).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= resp.status < 300, None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, str(exc)


def checkpoint_guard(
    expected_fingerprint: str,
    repo_root: Path,
    *,
    exclude: Sequence[str] | None = None,
) -> CheckpointResult:
    """Verify working tree fingerprint still matches post-verify snapshot (anti-tamper)."""
    actual = tree_fingerprint(repo_root, exclude=exclude)
    if actual != expected_fingerprint:
        return CheckpointResult(
            ok=False,
            expected_fingerprint=expected_fingerprint,
            actual_fingerprint=actual,
            attribution=AttributionClass.SHARED_CONTRACT,
            reason=f"post-verify tamper detected: expected {expected_fingerprint[:12]}, got {actual[:12]}",
        )
    return CheckpointResult(ok=True, expected_fingerprint=expected_fingerprint, actual_fingerprint=actual)


RunnerFn = Callable[[list[str], Path], CheckResult | SandboxResult]


def verify_pack(
    pack: TaskPack,
    repo_root: Path,
    *,
    runner: RunnerFn | None = None,
    sandbox_config: SandboxConfig | None = None,
    base_ref: str = "HEAD",
    post_url: str | None = None,
    exclude: Sequence[str] | None = None,
) -> VerifyReport:
    """Run full Layer 0 deterministic oracle gate and emit CanonicalTraceEvent v2."""
    t0 = time.monotonic()
    root = repo_root.resolve()
    excludes = tuple(DEFAULT_BOOKKEEPING_EXCLUDES) + tuple(exclude or ())
    lint = lint_pack(pack, root)
    scope_paths = pack.scope_paths if pack.scope_paths is not None else pack.files
    changed_files = [rel for _, rel in _git_status_entries(root, excludes)]
    scope_violations = [rel for rel in changed_files if not _matches_scope(rel, scope_paths)] if lint.ok else []
    weakened = detect_weakened_tests(root, base_ref=base_ref) if lint.ok else []

    check_results: list[CheckResult] = []
    sandbox_err: str | None = None
    if lint.ok and not scope_violations and not weakened:
        cfg = sandbox_config or SandboxConfig(workspace=root)
        for raw_cmd in pack.checks:
            cmd = ["/bin/sh", "-c", raw_cmd] if isinstance(raw_cmd, str) else list(raw_cmd)
            try:
                if runner is not None:
                    res = runner(cmd, root)
                    if isinstance(res, SandboxResult):
                        check_results.append(CheckResult(cmd, res.returncode, res.stdout, res.stderr, res.timed_out, res.elapsed_ms))
                    else:
                        check_results.append(res)
                else:
                    sres = run_sandboxed(cmd, cfg)
                    check_results.append(CheckResult(cmd, sres.returncode, sres.stdout, sres.stderr, sres.timed_out, sres.elapsed_ms))
            except (BwrapUnavailableError, SandboxError) as exc:
                sandbox_err = str(exc)
                break
            if check_results and (check_results[-1].returncode != 0 or check_results[-1].timed_out):
                break

    fp = tree_fingerprint(root, exclude=exclude)
    checks_ok = bool(check_results) and all(c.returncode == 0 and not c.timed_out for c in check_results)
    passed = lint.ok and not scope_violations and not weakened and sandbox_err is None and checks_ok
    attribution: AttributionClass | None = None
    reason = ""
    if not passed:
        attribution, reason = classify_attribution(
            lint_errors=lint.errors,
            scope_violations=scope_violations,
            weakened_tests=weakened,
            sandbox_error=sandbox_err,
            check_results=check_results,
        )

    report = VerifyReport(
        passed=passed,
        verdict="PASS" if passed else "FAIL",
        task_id=pack.task_id,
        fingerprint=fp,
        attribution=attribution,
        attribution_reason=reason,
        lint_errors=lint.errors,
        scope_violations=scope_violations,
        weakened_tests=weakened,
        check_results=check_results,
        latency_ms=int((time.monotonic() - t0) * 1000),
    )
    report.trace_event = build_oracle_trace_event(pack, root, report)
    if post_url:
        report.event_posted, report.event_post_error = post_trace_event(report.trace_event, url=post_url)
    return report

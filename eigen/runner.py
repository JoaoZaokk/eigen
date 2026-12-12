"""Zero-framework minimal 1-tool `execute_code` runner over fail-closed bwrap + AST anti-noop + wait-tax breaker."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import selectors
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .recipe import VALID_SCAFFOLD_LEVELS
from .sandbox import (
    DEFAULT_BWRAP,
    DEFAULT_PRLIMIT,
    PreparedSandbox,
    SandboxConfig,
    SandboxError,
    SandboxLimits,
    kill_tree,
    prepare_sandbox_command,
)
from .verify import post_trace_event

SCAFFOLD_PROFILES: dict[str, dict[str, Any]] = {
    "L3": {
        "emit_hints": True,
        "guidance": (
            "L3 high-scaffold mode: use execute_code for every concrete inspection, edit, or test. "
            "Never emit empty, comment-only, or constant-print turns."
        ),
    },
    "L2": {
        "emit_hints": True,
        "guidance": "L2 standard mode: perform state-changing or diagnostic actions via execute_code.",
    },
    "L1": {
        "emit_hints": False,
        "guidance": "L1 lean mode: single tool execute_code; minimal scaffolding.",
    },
    "L0": {
        "emit_hints": False,
        "guidance": "L0 minimal mode: raw execute_code inside fail-closed bwrap sandbox.",
    },
}

_WORKER_LOOP_SRC = r"""
import ast, io, json, sys, traceback

_proto_in = sys.stdin
_proto_out = sys.stdout
_ns = {"__name__": "__main__"}

def _exec_cell(code):
    out_buf, err_buf = io.StringIO(), io.StringIO()
    old_out, old_err, old_in = sys.stdout, sys.stderr, sys.stdin
    sys.stdout, sys.stderr, sys.stdin = out_buf, err_buf, io.StringIO("")
    rc = 0
    result_repr = None
    try:
        tree = ast.parse(code, "<cell>", "exec")
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()
            if tree.body:
                exec(compile(tree, "<cell>", "exec"), _ns)
            val = eval(compile(ast.Expression(last_expr.value), "<cell>", "eval"), _ns)
            if val is not None:
                result_repr = repr(val)
        else:
            exec(compile(tree, "<cell>", "exec"), _ns)
    except SystemExit as exc:
        code_val = exc.code
        rc = code_val if isinstance(code_val, int) else (0 if code_val is None else 1)
        if not isinstance(code_val, int) and code_val is not None:
            err_buf.write(str(code_val) + "\n")
    except BaseException:
        rc = 1
        traceback.print_exc(file=err_buf)
    finally:
        sys.stdout, sys.stderr, sys.stdin = old_out, old_err, old_in
    return {
        "ok": rc == 0,
        "returncode": rc,
        "stdout": out_buf.getvalue(),
        "stderr": err_buf.getvalue(),
        "result": result_repr,
    }

for _raw in _proto_in:
    _line = _raw.strip()
    if not _line:
        continue
    try:
        _req = json.loads(_line)
    except Exception as _exc:
        _proto_out.write(json.dumps({"id": None, "ok": False, "returncode": 2, "stdout": "", "stderr": str(_exc), "result": None}) + "\n")
        _proto_out.flush()
        continue
    if _req.get("op") == "shutdown":
        _proto_out.write(json.dumps({"id": _req.get("id"), "ok": True, "returncode": 0, "stdout": "", "stderr": "", "result": "shutdown"}) + "\n")
        _proto_out.flush()
        break
    _res = _exec_cell(_req.get("code", ""))
    _res["id"] = _req.get("id")
    _proto_out.write(json.dumps(_res) + "\n")
    _proto_out.flush()
"""


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _is_pure_constant_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.JoinedStr):
        return all(
            isinstance(v, ast.Constant)
            or (isinstance(v, ast.FormattedValue) and _is_pure_constant_expr(v.value))
            for v in node.values
        )
    if isinstance(node, ast.UnaryOp):
        return _is_pure_constant_expr(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_pure_constant_expr(node.left) and _is_pure_constant_expr(node.right)
    if isinstance(node, ast.BoolOp):
        return all(_is_pure_constant_expr(v) for v in node.values)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_pure_constant_expr(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is None or _is_pure_constant_expr(k)) and _is_pure_constant_expr(v)
            for k, v in zip(node.keys, node.values)
        )
    return False


def _noop_stmt_reason(stmt: ast.stmt) -> str | None:
    if isinstance(stmt, ast.Pass):
        return "pass_only"
    if isinstance(stmt, ast.Expr):
        if _is_pure_constant_expr(stmt.value):
            return "constant_expr_only"
        if isinstance(stmt.value, ast.Call):
            fn = _dotted(stmt.value.func)
            if fn in {"time.sleep", "sleep", "asyncio.sleep"}:
                return "sleep_only"
            if fn == "print":
                has_non_const_file = any(
                    kw.arg == "file" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                    for kw in stmt.value.keywords
                )
                if (
                    not has_non_const_file
                    and all(_is_pure_constant_expr(a) for a in stmt.value.args)
                    and all(_is_pure_constant_expr(kw.value) for kw in stmt.value.keywords)
                ):
                    return "constant_print_only"
    return None


def is_noop_cell(code: str) -> tuple[bool, str]:
    """AST detector rejecting empty, comment-only, pass-only, sleep-only, or constant-print no-op cells."""
    if not isinstance(code, str) or not code.strip():
        return True, "empty_or_whitespace"
    try:
        tree = ast.parse(code, "<cell>", "exec")
    except SyntaxError:
        return False, ""
    if not tree.body:
        return True, "comments_only"
    reasons: list[str] = []
    for stmt in tree.body:
        reason = _noop_stmt_reason(stmt)
        if reason is None:
            return False, ""
        reasons.append(reason)
    # Prefer the most specific reason over pass/constant when mixed.
    for pref in ("constant_print_only", "sleep_only", "pass_only", "constant_expr_only"):
        if pref in reasons:
            return True, pref
    return True, reasons[0]


@dataclass
class RunnerConfig:
    workspace: Path
    max_turns: int = 30
    max_no_action_turns: int = 3
    scaffold_level: str = "L2"
    cell_timeout_s: float = 15.0
    limits: SandboxLimits = field(default_factory=SandboxLimits)
    enable_seccomp: bool = True
    share_net: bool = False
    extra_ro_binds: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    home_dir: Path | None = None
    bwrap_path: str = DEFAULT_BWRAP
    prlimit_path: str = DEFAULT_PRLIMIT
    trace_jsonl: Path | None = None
    post_url: str | None = None
    session_id: str | None = None
    objetivo_id: str | None = None
    recipe_sha256: str | None = None
    harness: str = "bwrap-local"
    provider: str | None = None
    node_id: str = "local"
    silo: str = "default"

    def __post_init__(self) -> None:
        if self.scaffold_level not in VALID_SCAFFOLD_LEVELS:
            raise ValueError(f"scaffold_level must be in {sorted(VALID_SCAFFOLD_LEVELS)}, got {self.scaffold_level!r}")
        if self.max_turns < 1 or self.max_no_action_turns < 1:
            raise ValueError("max_turns and max_no_action_turns must be >= 1")


@dataclass
class CellResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    result: str | None = None
    timed_out: bool = False
    elapsed_ms: int = 0
    killed_pids: list[int] = field(default_factory=list)


@dataclass
class TurnResult:
    turn_idx: int
    turn_kind: str
    ok: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    result: str | None = None
    timed_out: bool = False
    rejected_noop: bool = False
    noop_reason: str = ""
    circuit_broken: bool = False
    circuit_break_reason: str = ""
    consecutive_no_action: int = 0
    scaffold_hint: str = ""
    elapsed_ms: int = 0
    trace_event: dict[str, Any] = field(default_factory=dict)
    event_posted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunSummary:
    ok: bool
    turns_executed: int
    action_turns: int
    no_action_turns: int
    circuit_broken: bool
    circuit_break_reason: str
    scaffold_level: str
    session_id: str
    turns: list[TurnResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PersistentCodeWorker:
    """Long-lived Python execute_code worker isolated inside fail-closed bwrap + prlimit + seccomp."""

    def __init__(self, config: RunnerConfig) -> None:
        self._config = config
        self._prep: PreparedSandbox | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._rx_buf = bytearray()
        self._req_seq = 0
        self.seccomp_active = False
        self.masked_secrets: list[str] = []

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.alive:
            return
        self.close()
        sb_cfg = SandboxConfig(
            workspace=self._config.workspace,
            timeout_s=self._config.cell_timeout_s,
            limits=self._config.limits,
            enable_seccomp=self._config.enable_seccomp,
            share_net=self._config.share_net,
            extra_ro_binds=self._config.extra_ro_binds,
            extra_env=self._config.extra_env,
            bwrap_path=self._config.bwrap_path,
            prlimit_path=self._config.prlimit_path,
            home_dir=self._config.home_dir,
        )
        prep = prepare_sandbox_command(["/usr/bin/python3", "-u", "-c", _WORKER_LOOP_SRC], sb_cfg)
        try:
            proc = subprocess.Popen(
                prep.argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                start_new_session=True,
                pass_fds=prep.pass_fds,
            )
            prep.close_parent_fds()
        except BaseException:
            prep.cleanup()
            raise
        self._prep = prep
        self._proc = proc
        self._rx_buf.clear()
        self.seccomp_active = prep.seccomp_active
        self.masked_secrets = list(prep.masked_secrets)

    def _read_json_line(self, timeout_s: float) -> tuple[dict[str, Any] | None, bool]:
        """Read one newline-delimited JSON frame using selectors; returns (payload, timed_out)."""
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        deadline = time.monotonic() + timeout_s
        sel = selectors.DefaultSelector()
        sel.register(fd, selectors.EVENT_READ)
        try:
            while True:
                nl = self._rx_buf.find(b"\n")
                if nl != -1:
                    line = bytes(self._rx_buf[:nl])
                    del self._rx_buf[: nl + 1]
                    return json.loads(line.decode("utf-8")), False
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None, True
                events = sel.select(timeout=rem)
                if not events:
                    return None, True
                chunk = os.read(fd, 65536)
                if not chunk:
                    return None, False
                self._rx_buf.extend(chunk)
        finally:
            sel.close()

    def exec_cell(self, code: str, *, timeout_s: float | None = None) -> CellResult:
        if not self.alive:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None
        self._req_seq += 1
        req_id = self._req_seq
        t0 = time.monotonic()
        eff_timeout = timeout_s if timeout_s is not None else self._config.cell_timeout_s
        payload = (json.dumps({"id": req_id, "code": code}) + "\n").encode("utf-8")
        try:
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()
        except OSError as exc:
            killed = self.close()
            return CellResult(False, -1, "", f"worker write failed: {exc}", timed_out=False, elapsed_ms=int((time.monotonic() - t0) * 1000), killed_pids=killed)

        msg, timed_out = self._read_json_line(eff_timeout)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if timed_out:
            killed = self.close(force_kill=True)
            return CellResult(
                ok=False,
                returncode=-9,
                stdout="",
                stderr=f"execute_code cell timed out after {eff_timeout:.2f}s",
                timed_out=True,
                elapsed_ms=elapsed_ms,
                killed_pids=killed,
            )
        if msg is None:
            err_tail = ""
            if self._proc is not None and self._proc.stderr is not None:
                try:
                    err_tail = self._proc.stderr.read().decode("utf-8", errors="replace")
                except OSError:
                    pass
            rc = self._proc.poll() if self._proc is not None else -1
            killed = self.close()
            return CellResult(
                ok=False,
                returncode=rc if rc is not None else -1,
                stdout="",
                stderr=err_tail or "persistent worker exited unexpectedly",
                timed_out=False,
                elapsed_ms=elapsed_ms,
                killed_pids=killed,
            )
        return CellResult(
            ok=bool(msg.get("ok")),
            returncode=int(msg.get("returncode", 1)),
            stdout=str(msg.get("stdout") or ""),
            stderr=str(msg.get("stderr") or ""),
            result=msg.get("result"),
            timed_out=False,
            elapsed_ms=elapsed_ms,
        )

    def close(self, *, force_kill: bool = False) -> list[int]:
        killed: list[int] = []
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                if force_kill:
                    killed = kill_tree(proc.pid)
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        pass
                else:
                    try:
                        if proc.stdin is not None:
                            proc.stdin.write(b'{"id":0,"op":"shutdown"}\n')
                            proc.stdin.flush()
                            proc.stdin.close()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=0.4)
                    except subprocess.TimeoutExpired:
                        killed = kill_tree(proc.pid)
                        try:
                            proc.wait(timeout=1.5)
                        except subprocess.TimeoutExpired:
                            pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        if self._prep is not None:
            self._prep.cleanup()
            self._prep = None
        return killed

    def __enter__(self) -> "PersistentCodeWorker":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class CodeRunner:
    """Minimal 1-tool execute_code runner with AST anti-noop, wait-tax breaker, L3..L0 & v2 trace emission."""

    def __init__(self, config: RunnerConfig) -> None:
        self.config = config
        self.session_id = config.session_id or f"eigen-run:{hashlib.sha256(f'{config.workspace}:{time.time_ns()}'.encode()).hexdigest()[:12]}"
        self._worker = PersistentCodeWorker(config)
        self.turn_idx = 0
        self.action_turns = 0
        self.no_action_turns = 0
        self.consecutive_no_action = 0
        self.circuit_broken = False
        self.circuit_break_reason = ""
        self.turns: list[TurnResult] = []

    def scaffold_system_prompt(self) -> str:
        return str(SCAFFOLD_PROFILES[self.config.scaffold_level]["guidance"])

    def _emit_trace(self, turn: TurnResult, code: str | None, step_idx: int) -> tuple[dict[str, Any], bool]:
        ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        eid = "eig_" + hashlib.sha256(
            f"{self.session_id}\x00execute-code\x00{turn.turn_idx}\x00{ts}".encode("utf-8")
        ).hexdigest()[:32]
        trace_class = (
            "circuit_break"
            if turn.circuit_broken
            else ("no_action_noop" if turn.turn_kind == "no_action" else ("code_ok" if turn.ok else "code_error"))
        )
        ev: dict[str, Any] = {
            "event_id": eid,
            "ts": ts,
            "session_id": self.session_id,
            "event_type": "execute-code",
            "node_id": self.config.node_id,
            "silo": self.config.silo,
            "harness": self.config.harness,
            "cwd": str(self.config.workspace.resolve()),
            "tool_name": "execute_code" if code is not None else None,
            "tool_input": {"code": code} if code is not None else None,
            "tool_output": {
                "ok": turn.ok,
                "returncode": turn.returncode,
                "stdout": turn.stdout[:2000],
                "stderr": turn.stderr[:2000],
                "result": turn.result,
                "rejected_noop": turn.rejected_noop,
                "noop_reason": turn.noop_reason,
            },
            "is_error": not turn.ok,
            "schema_version": 2,
            "scaffold_level": self.config.scaffold_level,
            "turn_kind": turn.turn_kind,
            "step_idx": step_idx,
            "latency_ms": turn.elapsed_ms,
            "trace_class": trace_class,
            "raw_payload": {
                "turn_idx": turn.turn_idx,
                "consecutive_no_action": turn.consecutive_no_action,
                "circuit_broken": turn.circuit_broken,
                "circuit_break_reason": turn.circuit_break_reason,
                "timed_out": turn.timed_out,
            },
        }
        if self.config.provider is not None:
            ev["provider"] = self.config.provider
        if self.config.objetivo_id is not None:
            ev["objetivo_id"] = self.config.objetivo_id
        if self.config.recipe_sha256 is not None:
            ev["recipe_sha256"] = self.config.recipe_sha256
        # Omit None optional fields cleanly (matching CanonicalTraceEvent v2 wire contract #8/#9).
        ev = {k: v for k, v in ev.items() if v is not None}

        if self.config.trace_jsonl is not None:
            self.config.trace_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self.config.trace_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
                fh.flush()

        posted = False
        if self.config.post_url:
            posted, _ = post_trace_event(ev, url=self.config.post_url)
        return ev, posted

    def _trip_circuit(self, reason: str) -> None:
        self.circuit_broken = True
        self.circuit_break_reason = reason
        self._worker.close()

    def record_no_action_turn(
        self,
        text: str = "",
        *,
        reason: str = "text_only_turn",
        step_idx: int | None = None,
    ) -> TurnResult:
        """Record a non-action / wait-tax turn and enforce max_no_action_turns circuit breaker."""
        if self.circuit_broken:
            return TurnResult(
                turn_idx=self.turn_idx,
                turn_kind="no_action",
                ok=False,
                returncode=1,
                stderr=f"runner circuit already broken: {self.circuit_break_reason}",
                circuit_broken=True,
                circuit_break_reason=self.circuit_break_reason,
                consecutive_no_action=self.consecutive_no_action,
            )
        if self.turn_idx >= self.config.max_turns:
            self._trip_circuit(f"max_turns_exceeded ({self.turn_idx}/{self.config.max_turns})")
            return TurnResult(
                turn_idx=self.turn_idx,
                turn_kind="no_action",
                ok=False,
                returncode=1,
                stderr=self.circuit_break_reason,
                circuit_broken=True,
                circuit_break_reason=self.circuit_break_reason,
                consecutive_no_action=self.consecutive_no_action,
            )
        self.turn_idx += 1
        self.no_action_turns += 1
        self.consecutive_no_action += 1
        s_idx = step_idx if step_idx is not None else self.turn_idx

        if self.consecutive_no_action >= self.config.max_no_action_turns:
            self._trip_circuit(
                f"max_no_action_turns_exceeded ({self.consecutive_no_action}/{self.config.max_no_action_turns})"
            )

        hint = ""
        if SCAFFOLD_PROFILES[self.config.scaffold_level]["emit_hints"]:
            hint = f"No-op rejected ({reason}); execute a concrete state-changing or diagnostic action."

        turn = TurnResult(
            turn_idx=self.turn_idx,
            turn_kind="no_action",
            ok=False,
            returncode=1,
            stderr=f"rejected no-action turn: {reason}" + (f" ({text[:120]})" if text else ""),
            rejected_noop=True,
            noop_reason=reason,
            circuit_broken=self.circuit_broken,
            circuit_break_reason=self.circuit_break_reason,
            consecutive_no_action=self.consecutive_no_action,
            scaffold_hint=hint,
        )
        turn.trace_event, turn.event_posted = self._emit_trace(turn, None, s_idx)
        self.turns.append(turn)
        return turn

    def execute_code(self, code: str, *, step_idx: int | None = None) -> TurnResult:
        """Execute one Python cell in the persistent bwrap worker with anti-noop & wait-tax enforcement."""
        if self.circuit_broken:
            return TurnResult(
                turn_idx=self.turn_idx,
                turn_kind="no_action",
                ok=False,
                returncode=1,
                stderr=f"runner circuit already broken: {self.circuit_break_reason}",
                circuit_broken=True,
                circuit_break_reason=self.circuit_break_reason,
                consecutive_no_action=self.consecutive_no_action,
            )

        if self.turn_idx >= self.config.max_turns:
            self._trip_circuit(f"max_turns_exceeded ({self.turn_idx}/{self.config.max_turns})")
            return TurnResult(
                turn_idx=self.turn_idx,
                turn_kind="no_action",
                ok=False,
                returncode=1,
                stderr=self.circuit_break_reason,
                circuit_broken=True,
                circuit_break_reason=self.circuit_break_reason,
                consecutive_no_action=self.consecutive_no_action,
            )

        noop, reason = is_noop_cell(code)
        if noop:
            self.turn_idx += 1
            self.no_action_turns += 1
            self.consecutive_no_action += 1
            s_idx = step_idx if step_idx is not None else self.turn_idx
            if self.consecutive_no_action >= self.config.max_no_action_turns:
                self._trip_circuit(
                    f"max_no_action_turns_exceeded ({self.consecutive_no_action}/{self.config.max_no_action_turns})"
                )
            hint = (
                f"Rejected no-op cell ({reason}); perform a real inspection, computation, or file edit."
                if SCAFFOLD_PROFILES[self.config.scaffold_level]["emit_hints"]
                else ""
            )
            turn = TurnResult(
                turn_idx=self.turn_idx,
                turn_kind="no_action",
                ok=False,
                returncode=1,
                stderr=f"no-op cell rejected: {reason}",
                rejected_noop=True,
                noop_reason=reason,
                circuit_broken=self.circuit_broken,
                circuit_break_reason=self.circuit_break_reason,
                consecutive_no_action=self.consecutive_no_action,
                scaffold_hint=hint,
            )
            turn.trace_event, turn.event_posted = self._emit_trace(turn, code, s_idx)
            self.turns.append(turn)
            return turn

        self.turn_idx += 1
        self.action_turns += 1
        self.consecutive_no_action = 0
        s_idx = step_idx if step_idx is not None else self.turn_idx

        cell_res = self._worker.exec_cell(code, timeout_s=self.config.cell_timeout_s)

        turn = TurnResult(
            turn_idx=self.turn_idx,
            turn_kind="action",
            ok=cell_res.ok,
            returncode=cell_res.returncode,
            stdout=cell_res.stdout,
            stderr=cell_res.stderr,
            result=cell_res.result,
            timed_out=cell_res.timed_out,
            circuit_broken=self.circuit_broken,
            circuit_break_reason=self.circuit_break_reason,
            consecutive_no_action=self.consecutive_no_action,
            elapsed_ms=cell_res.elapsed_ms,
        )
        turn.trace_event, turn.event_posted = self._emit_trace(turn, code, s_idx)
        self.turns.append(turn)
        return turn

    def run_cells(self, cells: Sequence[str]) -> RunSummary:
        """Execute a sequence of code cells until completion or circuit break."""
        for cell in cells:
            if self.circuit_broken:
                break
            self.execute_code(cell)
        all_ok = not self.circuit_broken and all(t.ok for t in self.turns)
        return RunSummary(
            ok=all_ok,
            turns_executed=len(self.turns),
            action_turns=self.action_turns,
            no_action_turns=self.no_action_turns,
            circuit_broken=self.circuit_broken,
            circuit_break_reason=self.circuit_break_reason,
            scaffold_level=self.config.scaffold_level,
            session_id=self.session_id,
            turns=list(self.turns),
        )

    def close(self) -> None:
        self._worker.close()

    def __enter__(self) -> "CodeRunner":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

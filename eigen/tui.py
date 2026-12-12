"""Interactive Rich terminal UI for `eigen` (`python -m eigen tui`).

Displays:
- Live `<OBJETIVO>` status & step checklist
- Active model + `autocalib` anti-spoof fingerprint badge (`VERIFIED` / `SPOOF` / `UNVERIFIED`)
- Scaffold level (`L0_silent` / `L1_on_error` / `L2_self_ssd`) & workflow mode (`plan` / `build` / `verify`)
- Cassandra `p_error` & `p_loop` risk bar gauges
- Token & prompt cache-hit counters
- Conversation / event log + worktree rewind checkpoints

Slash commands wired to real `eigen` primitives:
- `/compact` — runs `trace_cleaner.clean_trace_events` on live session events + summary
- `/rewind [id]` — snapshots/restores turn state + git worktree state (verified via `tree_fingerprint`)
- `/mode <L0|L1|L2|plan|build|verify>` — switches scaffold level or workflow mode
- `/model <name>` — switches active model & refreshes `autocalib` anti-spoof badge
- `/clean-trace <in> <out>` — runs `trace_cleaner.clean_trace_file` deterministically
- `/history [N]` — lists recent conversation/event turns and rewind checkpoints
- `/status` — prints full live telemetry & state summary
- `/help` — command reference
- `/quit` — clean exit

Uses `rich` when installed, with a zero-dependency ANSI/stdlib fallback (`use_rich=False`).
"""

from __future__ import annotations

import copy
import io
import json
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .autocalib import (
    AUTOCALIB_SCAFFOLD_LEVELS,
    SCAFFOLD_L0_SILENT,
    SCAFFOLD_L1_ON_ERROR,
    SCAFFOLD_L2_SELF_SSD,
    SpoofVerdict,
    load_calibrated_profiles,
)
from .kernel import ObjetivoPlan, parse_objetivo_plan
from .trace_cleaner import TraceCleanConfig, clean_trace_events, clean_trace_file
from .verify import DEFAULT_BOOKKEEPING_EXCLUDES, _git_status_entries, tree_fingerprint

try:
    from rich import box as rich_box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    RICH_AVAILABLE = True
except Exception:  # noqa: BLE001 — graceful stdlib fallback when rich is absent
    RICH_AVAILABLE = False
    rich_box = None  # type: ignore[assignment]
    Console = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    Text = None  # type: ignore[assignment]

BADGE_VERIFIED = "VERIFIED"
BADGE_SPOOF = "SPOOF"
BADGE_UNVERIFIED = "UNVERIFIED"

WORKFLOW_MODES: tuple[str, ...] = ("plan", "build", "verify")

_SCAFFOLD_ALIASES: dict[str, str] = {
    "l0": SCAFFOLD_L0_SILENT,
    "l0_silent": SCAFFOLD_L0_SILENT,
    "l1": SCAFFOLD_L1_ON_ERROR,
    "l1_on_error": SCAFFOLD_L1_ON_ERROR,
    "l2": SCAFFOLD_L2_SELF_SSD,
    "l2_self_ssd": SCAFFOLD_L2_SELF_SSD,
}

_STEP_ICONS: dict[str, str] = {
    "passed": "✓",
    "running": "▶",
    "failed": "✗",
    "rolled_back": "↺",
    "pending": "·",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _is_git_repo(path: Path) -> bool:
    if not path.is_dir():
        return False
    proc = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(path),
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and proc.stdout.strip().lower() == "true"


def _git_head_sha(path: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(path),
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


# ---------------------------------------------------------------------------
# State & Snapshot Models
# ---------------------------------------------------------------------------


@dataclass
class ObjetivoStepView:
    step_idx: int
    domain: str
    title: str
    status: str = "pending"  # pending | running | passed | failed | rolled_back
    oracle_verdict: str = ""
    wall_ms: int = 0


@dataclass
class WorktreeSnapshot:
    is_git_repo: bool
    head_sha: str = ""
    fingerprint: str = ""
    tracked_overrides: dict[str, bytes | None] = field(default_factory=dict)
    untracked_files: dict[str, bytes] = field(default_factory=dict)


@dataclass
class TurnSnapshot:
    snapshot_id: int
    ts: str
    label: str
    events: list[dict[str, Any]]
    steps: list[ObjetivoStepView]
    input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float
    p_error: float
    p_loop: float
    worktree: WorktreeSnapshot


@dataclass
class CommandResult:
    ok: bool
    command: str
    output: str
    should_quit: bool = False
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TUIState:
    workspace: Path = field(default_factory=lambda: Path("."))
    control_db_path: Path | None = None
    objetivo_id: str = "(none)"
    objetivo_description: str = ""
    steps: list[ObjetivoStepView] = field(default_factory=list)
    model: str = "muse-ember-1.1-free"
    provider: str = "meta"
    spoof_badge: str = BADGE_UNVERIFIED
    behavior_sha256: str = ""
    spoof_reason: str = ""
    scaffold_level: str = SCAFFOLD_L0_SILENT
    workflow_mode: str = "build"
    p_error: float = 0.0
    p_loop: float = 0.0
    cassandra_threshold: float = 0.50
    input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)
    snapshots: list[TurnSnapshot] = field(default_factory=list)
    verdict_registry: dict[str, SpoofVerdict] = field(default_factory=dict)
    status_banner: str = "Ready. Type /help for slash commands."
    should_quit: bool = False

    @property
    def cache_hit_ratio(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return max(0.0, min(1.0, float(self.cache_read_tokens) / float(self.input_tokens)))

    @property
    def completed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status == "passed")


# ---------------------------------------------------------------------------
# Worktree Snapshot / Restore Helpers (Real Git Worktree State for /rewind)
# ---------------------------------------------------------------------------


def capture_worktree_snapshot(workspace: Path) -> WorktreeSnapshot:
    """Capture exact working-tree dirty tracked + untracked files and tree_fingerprint."""
    ws = workspace.resolve()
    if not _is_git_repo(ws):
        return WorktreeSnapshot(is_git_repo=False)

    head = _git_head_sha(ws)
    fp = tree_fingerprint(ws)
    tracked_overrides: dict[str, bytes | None] = {}
    untracked_files: dict[str, bytes] = {}

    for status_xy, rel in _git_status_entries(ws, DEFAULT_BOOKKEEPING_EXCLUDES):
        full = ws / rel
        if status_xy == "??":
            if full.is_file() and not full.is_symlink():
                untracked_files[rel] = full.read_bytes()
        else:
            if full.is_file() and not full.is_symlink():
                tracked_overrides[rel] = full.read_bytes()
            elif not full.exists():
                tracked_overrides[rel] = None

    return WorktreeSnapshot(
        is_git_repo=True,
        head_sha=head,
        fingerprint=fp,
        tracked_overrides=tracked_overrides,
        untracked_files=untracked_files,
    )


def restore_worktree_snapshot(workspace: Path, snap: WorktreeSnapshot) -> tuple[bool, str]:
    """Restore a git working tree cleanly to `snap` and verify `tree_fingerprint`."""
    ws = workspace.resolve()
    if not snap.is_git_repo or not _is_git_repo(ws):
        return False, "not a git repo"

    # 1. Unstage any staged changes back to snapshot HEAD so staged-new files become untracked
    if snap.head_sha:
        subprocess.run(
            ["git", "reset", "-q", snap.head_sha],
            cwd=str(ws),
            capture_output=True,
            text=True,
        )

    # 2. Remove any untracked non-bookkeeping files currently present
    for status_xy, rel in _git_status_entries(ws, DEFAULT_BOOKKEEPING_EXCLUDES):
        if status_xy == "??":
            p = ws / rel
            if p.is_file() or p.is_symlink():
                p.unlink(missing_ok=True)

    # 3. Reset tracked files back to snapshot HEAD (without touching ignored dirs like .venv)
    if snap.head_sha:
        subprocess.run(
            ["git", "checkout", snap.head_sha, "--", "."],
            cwd=str(ws),
            capture_output=True,
            text=True,
        )
    else:
        subprocess.run(
            ["git", "checkout", "--", "."],
            cwd=str(ws),
            capture_output=True,
            text=True,
        )

    # 4. Re-apply snapshot tracked modifications/deletions & untracked files
    for rel, raw in snap.tracked_overrides.items():
        p = ws / rel
        if raw is None:
            p.unlink(missing_ok=True)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
    for rel, raw in snap.untracked_files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)

    restored_fp = tree_fingerprint(ws)
    if snap.fingerprint and restored_fp != snap.fingerprint:
        return False, f"fingerprint mismatch after restore ({restored_fp[:12]} != {snap.fingerprint[:12]})"
    return True, restored_fp


# ---------------------------------------------------------------------------
# Gauge & Badge Formatting Helpers
# ---------------------------------------------------------------------------


def format_gauge_bar(value: float, *, width: int = 12) -> str:
    v = max(0.0, min(1.0, float(value)))
    filled = int(round(v * width))
    return f"[{'█' * filled}{'░' * (width - filled)}] {v * 100:5.1f}%"


def badge_from_spoof_verdict(verdict: SpoofVerdict) -> str:
    if verdict.spoof_detected or verdict.verdict_code == "SPOOF_DETECTED":
        return BADGE_SPOOF
    if verdict.verdict_code == "VERIFIED_CONSISTENT":
        return BADGE_VERIFIED
    return BADGE_UNVERIFIED


# ---------------------------------------------------------------------------
# EigenTUI Controller & Renderer
# ---------------------------------------------------------------------------


class EigenTUI:
    """Stateful controller + Rich/ANSI renderer for `python -m eigen tui`."""

    def __init__(
        self,
        state: TUIState | None = None,
        *,
        use_rich: bool = True,
        ansi_color: bool = True,
    ) -> None:
        self.state = state or TUIState()
        self.use_rich = bool(use_rich and RICH_AVAILABLE)
        self.ansi_color = bool(ansi_color)
        # Ensure at least one initial baseline snapshot exists if not pre-populated
        if not self.state.snapshots:
            self.take_snapshot("initial")

    # -- State Mutation & Integration Helpers ------------------------------

    def load_objetivo_plan(self, source: str | Path | dict[str, Any] | ObjetivoPlan) -> None:
        plan = source if isinstance(source, ObjetivoPlan) else parse_objetivo_plan(source)
        self.state.objetivo_id = plan.objetivo_id
        self.state.objetivo_description = plan.description
        self.state.steps = [
            ObjetivoStepView(
                step_idx=sc.step_idx,
                domain=sc.domain,
                title=(sc.prompt[:72] + "…" if len(sc.prompt) > 72 else sc.prompt)
                or f"Step {sc.step_idx} ({sc.domain})",
                status="pending",
            )
            for sc in plan.subchains
        ]

    def apply_spoof_verdict(self, verdict: SpoofVerdict) -> None:
        """Bind an `autocalib.SpoofVerdict` to a model and update the live badge if active."""
        self.state.verdict_registry[verdict.claimed_model] = verdict
        if verdict.claimed_model == self.state.model:
            self.state.spoof_badge = badge_from_spoof_verdict(verdict)
            self.state.behavior_sha256 = verdict.observed_behavior_sha256
            self.state.spoof_reason = verdict.reason

    def update_cassandra(self, *, p_error: float | None = None, p_loop: float | None = None) -> None:
        if p_error is not None:
            self.state.p_error = max(0.0, min(1.0, float(p_error)))
        if p_loop is not None:
            self.state.p_loop = max(0.0, min(1.0, float(p_loop)))

    def record_event(self, event: Mapping[str, Any], *, auto_snapshot: bool = False) -> None:
        ev = copy.deepcopy(dict(event))
        if auto_snapshot:
            self.take_snapshot(f"before_{ev.get('event_type', 'turn')}")
        self.state.events.append(ev)
        # Update cumulative token & cache-hit counters when present
        self.state.input_tokens += int(ev.get("input_tokens") or 0)
        self.state.cache_read_tokens += int(ev.get("cache_read_tokens") or 0)
        self.state.output_tokens += int(ev.get("output_tokens") or 0)
        self.state.reasoning_tokens += int(ev.get("reasoning_tokens") or 0)
        if ev.get("cost_usd"):
            self.state.cost_usd += float(ev["cost_usd"])

    def take_snapshot(self, label: str = "turn") -> TurnSnapshot:
        sid = (self.state.snapshots[-1].snapshot_id + 1) if self.state.snapshots else 1
        snap = TurnSnapshot(
            snapshot_id=sid,
            ts=_utc_now(),
            label=label,
            events=copy.deepcopy(self.state.events),
            steps=copy.deepcopy(self.state.steps),
            input_tokens=self.state.input_tokens,
            cache_read_tokens=self.state.cache_read_tokens,
            output_tokens=self.state.output_tokens,
            reasoning_tokens=self.state.reasoning_tokens,
            cost_usd=self.state.cost_usd,
            p_error=self.state.p_error,
            p_loop=self.state.p_loop,
            worktree=capture_worktree_snapshot(self.state.workspace),
        )
        self.state.snapshots.append(snap)
        return snap

    def _refresh_model_calibration(self, model_name: str) -> str:
        """Resolve `autocalib` anti-spoof badge & optimal scaffold from registry or control.db."""
        verdict = self.state.verdict_registry.get(model_name)
        if verdict is not None:
            self.state.spoof_badge = badge_from_spoof_verdict(verdict)
            self.state.behavior_sha256 = verdict.observed_behavior_sha256
            self.state.spoof_reason = verdict.reason
            return f"registry:{verdict.verdict_code}"

        if self.state.control_db_path is not None and self.state.control_db_path.is_file():
            try:
                profiles = load_calibrated_profiles(self.state.control_db_path)
            except Exception:  # noqa: BLE001
                profiles = []
            for row in profiles:
                if row.get("claimed_model") == model_name:
                    self.state.behavior_sha256 = str(row.get("behavior_sha256") or "")
                    self.state.provider = str(row.get("provider") or self.state.provider)
                    opt = str(row.get("recommended_scaffold") or row.get("optimal_scaffold") or "")
                    if opt in AUTOCALIB_SCAFFOLD_LEVELS:
                        self.state.scaffold_level = opt
                    spoof_info = (row.get("profile") or {}).get("spoof_verdict")
                    if isinstance(spoof_info, dict) and spoof_info.get("spoof_detected"):
                        self.state.spoof_badge = BADGE_SPOOF
                        self.state.spoof_reason = str(spoof_info.get("reason") or "spoof_detected")
                    else:
                        self.state.spoof_badge = BADGE_VERIFIED
                        self.state.spoof_reason = f"calibrated profile ({opt or self.state.scaffold_level})"
                    return f"control_db:{self.state.spoof_badge}"

        self.state.spoof_badge = BADGE_UNVERIFIED
        self.state.behavior_sha256 = ""
        self.state.spoof_reason = "no autocalib fingerprint registered"
        return "unverified"

    # -- Interactive Slash Commands ----------------------------------------

    def handle_command(self, raw_line: str) -> CommandResult:
        """Parse and execute one interactive slash command or plain user message."""
        line = (raw_line or "").strip()
        if not line:
            return CommandResult(ok=True, command="", output="")

        if not line.startswith("/"):
            self.take_snapshot(f"turn_{len(self.state.events) + 1}")
            self.record_event(
                {
                    "event_type": "user-prompt",
                    "role": "user",
                    "turn_kind": "user",
                    "prompt_text": line,
                    "ts": _utc_now(),
                }
            )
            msg = f"Recorded user turn #{len(self.state.events)}."
            self.state.status_banner = msg
            return CommandResult(ok=True, command="user-input", output=msg)

        try:
            parts = shlex.split(line)
        except ValueError as exc:
            err = f"Invalid command quoting: {exc}"
            self.state.status_banner = err
            return CommandResult(ok=False, command=line, output=err)

        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("/quit", "/exit", "/q"):
            self.state.should_quit = True
            self.state.status_banner = "Exiting eigen TUI."
            return CommandResult(ok=True, command=cmd, output="Bye.", should_quit=True)

        if cmd == "/help":
            help_text = (
                "Slash commands:\n"
                "  /compact                       Run deterministic trace_cleaner on active session events\n"
                "  /rewind [snapshot_id]          Restore turn + git worktree state (verified via tree_fingerprint)\n"
                "  /mode <L0|L1|L2|plan|build|verify>  Switch scaffold level or workflow mode\n"
                "  /model <name>                  Switch active model & refresh autocalib anti-spoof badge\n"
                "  /clean-trace <in> <out>        Sanitize a JSONL/JSON trace file deterministically\n"
                "  /history [N]                   Show recent events and available rewind snapshots\n"
                "  /status                        Show full live status, gauges, tokens & worktree fingerprint\n"
                "  /help                          Show this help\n"
                "  /quit                          Exit TUI"
            )
            self.state.status_banner = "Displayed /help."
            return CommandResult(ok=True, command=cmd, output=help_text)

        if cmd == "/compact":
            return self._cmd_compact()

        if cmd == "/rewind":
            return self._cmd_rewind(args)

        if cmd == "/mode":
            return self._cmd_mode(args)

        if cmd == "/model":
            return self._cmd_model(args)

        if cmd == "/clean-trace":
            return self._cmd_clean_trace(args)

        if cmd == "/history":
            return self._cmd_history(args)

        if cmd == "/status":
            return self._cmd_status()

        err = f"Unknown command: {cmd}. Type /help for available commands."
        self.state.status_banner = err
        return CommandResult(ok=False, command=cmd, output=err)

    def _cmd_compact(self) -> CommandResult:
        self.take_snapshot("pre_compact")
        cfg = TraceCleanConfig(workspace_roots=(str(self.state.workspace.resolve()),))
        res = clean_trace_events(self.state.events, config=cfg)
        self.state.events = res.events
        st = res.stats
        summary = (
            f"Compacted session trace: {st.input_events} -> {st.output_events} events | "
            f"{st.orig_bytes:,} -> {st.cleaned_bytes:,} bytes (saved {st.bytes_saved:,} B, "
            f"{st.orig_tokens_est:,} -> {st.cleaned_tokens_est:,} est tok) | "
            f"loops={st.collapsed_loops} (repair_pairs={st.preserved_error_fix_pairs}) | "
            f"scaffold={st.scaffold_blocks_stripped} | secrets={st.scrubbed_secrets} | "
            f"tool_compacts={st.compacted_tool_outputs} | think_trims={st.trimmed_thinking_segments}"
        )
        self.state.status_banner = summary
        return CommandResult(ok=True, command="/compact", output=summary, data=st.to_dict())

    def _cmd_rewind(self, args: list[str]) -> CommandResult:
        if not self.state.snapshots:
            msg = "No snapshots available to rewind."
            self.state.status_banner = msg
            return CommandResult(ok=False, command="/rewind", output=msg)

        target: TurnSnapshot | None = None
        if args:
            try:
                want_id = int(args[0])
            except ValueError:
                msg = f"Invalid snapshot id: {args[0]!r} (expected integer)."
                self.state.status_banner = msg
                return CommandResult(ok=False, command="/rewind", output=msg)
            for s in self.state.snapshots:
                if s.snapshot_id == want_id:
                    target = s
                    break
            if target is None:
                msg = f"Snapshot #{want_id} not found (available: {[s.snapshot_id for s in self.state.snapshots]})."
                self.state.status_banner = msg
                return CommandResult(ok=False, command="/rewind", output=msg)
        else:
            # Default: rewind to the most recent snapshot (or previous if both events and worktree are unchanged)
            target = self.state.snapshots[-1]
            if len(self.state.snapshots) >= 2 and len(target.events) == len(self.state.events):
                worktree_unchanged = (
                    not target.worktree.is_git_repo
                    or tree_fingerprint(self.state.workspace) == target.worktree.fingerprint
                )
                if worktree_unchanged:
                    target = self.state.snapshots[-2]

        self.state.events = copy.deepcopy(target.events)
        self.state.steps = copy.deepcopy(target.steps)
        self.state.input_tokens = target.input_tokens
        self.state.cache_read_tokens = target.cache_read_tokens
        self.state.output_tokens = target.output_tokens
        self.state.reasoning_tokens = target.reasoning_tokens
        self.state.cost_usd = target.cost_usd
        self.state.p_error = target.p_error
        self.state.p_loop = target.p_loop
        # Truncate snapshots newer than target
        self.state.snapshots = [s for s in self.state.snapshots if s.snapshot_id <= target.snapshot_id]

        wt_restored = False
        wt_detail = "non-git workspace"
        if target.worktree.is_git_repo:
            wt_restored, wt_detail = restore_worktree_snapshot(self.state.workspace, target.worktree)

        msg = (
            f"Rewound to snapshot #{target.snapshot_id} ({target.label}): "
            f"events={len(self.state.events)}, worktree_restored={wt_restored} ({wt_detail[:24]})"
        )
        self.state.status_banner = msg
        return CommandResult(
            ok=True,
            command="/rewind",
            output=msg,
            data={
                "snapshot_id": target.snapshot_id,
                "label": target.label,
                "events": len(self.state.events),
                "worktree_restored": wt_restored,
                "worktree_fingerprint": wt_detail if wt_restored else "",
            },
        )

    def _cmd_mode(self, args: list[str]) -> CommandResult:
        if not args:
            msg = f"Current mode: workflow={self.state.workflow_mode}, scaffold={self.state.scaffold_level}. Usage: /mode <L0|L1|L2|plan|build|verify>"
            self.state.status_banner = msg
            return CommandResult(ok=True, command="/mode", output=msg)
        raw = args[0].strip().lower()
        if raw in _SCAFFOLD_ALIASES:
            self.state.scaffold_level = _SCAFFOLD_ALIASES[raw]
            msg = f"Scaffold level switched to {self.state.scaffold_level} (workflow={self.state.workflow_mode})."
            self.state.status_banner = msg
            return CommandResult(
                ok=True,
                command="/mode",
                output=msg,
                data={"scaffold_level": self.state.scaffold_level, "workflow_mode": self.state.workflow_mode},
            )
        if raw in WORKFLOW_MODES:
            self.state.workflow_mode = raw
            msg = f"Workflow mode switched to {self.state.workflow_mode} (scaffold={self.state.scaffold_level})."
            self.state.status_banner = msg
            return CommandResult(
                ok=True,
                command="/mode",
                output=msg,
                data={"scaffold_level": self.state.scaffold_level, "workflow_mode": self.state.workflow_mode},
            )
        msg = f"Invalid mode {args[0]!r}. Choose L0, L1, L2, L0_silent, L1_on_error, L2_self_ssd, plan, build, or verify."
        self.state.status_banner = msg
        return CommandResult(ok=False, command="/mode", output=msg)

    def _cmd_model(self, args: list[str]) -> CommandResult:
        if not args:
            msg = f"Active model: {self.state.model} [{self.state.spoof_badge}] (sha={self.state.behavior_sha256[:12] or 'none'})"
            self.state.status_banner = msg
            return CommandResult(ok=True, command="/model", output=msg)
        new_model = args[0].strip()
        if not new_model:
            return CommandResult(ok=False, command="/model", output="Usage: /model <name>")
        self.state.model = new_model
        src = self._refresh_model_calibration(new_model)
        msg = (
            f"Active model -> {self.state.model} [{self.state.spoof_badge}] "
            f"(scaffold={self.state.scaffold_level}, source={src})"
        )
        self.state.status_banner = msg
        return CommandResult(
            ok=True,
            command="/model",
            output=msg,
            data={
                "model": self.state.model,
                "spoof_badge": self.state.spoof_badge,
                "behavior_sha256": self.state.behavior_sha256,
                "scaffold_level": self.state.scaffold_level,
                "source": src,
            },
        )

    def _cmd_clean_trace(self, args: list[str]) -> CommandResult:
        if len(args) < 2:
            msg = "Usage: /clean-trace <in_path> <out_path>"
            self.state.status_banner = msg
            return CommandResult(ok=False, command="/clean-trace", output=msg)
        in_p = Path(args[0])
        out_p = Path(args[1])
        if not in_p.is_file():
            msg = f"Input trace file not found: {in_p}"
            self.state.status_banner = msg
            return CommandResult(ok=False, command="/clean-trace", output=msg)
        try:
            cfg = TraceCleanConfig(workspace_roots=(str(self.state.workspace.resolve()),))
            res = clean_trace_file(in_p, out_p, config=cfg)
        except Exception as exc:  # noqa: BLE001
            msg = f"clean-trace failed: {exc}"
            self.state.status_banner = msg
            return CommandResult(ok=False, command="/clean-trace", output=msg)
        st = res.stats
        msg = (
            f"Cleaned {in_p} -> {out_p}: {st.input_events}->{st.output_events} events, "
            f"{st.orig_bytes:,}->{st.cleaned_bytes:,} B ({st.compression_ratio:.2%}), "
            f"loops={st.collapsed_loops}, secrets={st.scrubbed_secrets}, pii={st.scrubbed_pii}, "
            f"paths={st.scrubbed_paths}, tool_compacts={st.compacted_tool_outputs}, "
            f"think_trims={st.trimmed_thinking_segments}"
        )
        self.state.status_banner = msg
        return CommandResult(ok=True, command="/clean-trace", output=msg, data=st.to_dict())

    def _cmd_history(self, args: list[str]) -> CommandResult:
        limit = 10
        if args:
            try:
                limit = max(1, min(100, int(args[0])))
            except ValueError:
                pass
        lines = [f"Events ({len(self.state.events)} total, showing last {limit}):"]
        for idx, ev in enumerate(self.state.events[-limit:], start=max(1, len(self.state.events) - limit + 1)):
            kind = ev.get("event_type") or ev.get("role") or "event"
            tname = ev.get("tool_name") or ""
            preview = str(
                ev.get("prompt_text")
                or ev.get("assistant_text")
                or ev.get("content")
                or ev.get("tool_output")
                or ""
            ).replace("\n", " ")[:60]
            lines.append(f"  #{idx:02d} [{kind}{'/' + tname if tname else ''}] {preview}")
        lines.append(f"Snapshots ({len(self.state.snapshots)}):")
        for s in self.state.snapshots[-limit:]:
            fp_s = s.worktree.fingerprint[:10] if s.worktree.fingerprint else "no-git"
            lines.append(
                f"  snap #{s.snapshot_id} ({s.label}) @ {s.ts} events={len(s.events)} fp={fp_s}"
            )
        out = "\n".join(lines)
        self.state.status_banner = f"Displayed /history ({len(self.state.events)} events, {len(self.state.snapshots)} snapshots)."
        return CommandResult(
            ok=True,
            command="/history",
            output=out,
            data={"event_count": len(self.state.events), "snapshot_count": len(self.state.snapshots)},
        )

    def _cmd_status(self) -> CommandResult:
        fp = tree_fingerprint(self.state.workspace) if _is_git_repo(self.state.workspace) else ""
        data = {
            "objetivo_id": self.state.objetivo_id,
            "completed_steps": self.state.completed_steps,
            "total_steps": len(self.state.steps),
            "model": self.state.model,
            "provider": self.state.provider,
            "spoof_badge": self.state.spoof_badge,
            "behavior_sha256": self.state.behavior_sha256,
            "scaffold_level": self.state.scaffold_level,
            "workflow_mode": self.state.workflow_mode,
            "p_error": self.state.p_error,
            "p_loop": self.state.p_loop,
            "input_tokens": self.state.input_tokens,
            "cache_read_tokens": self.state.cache_read_tokens,
            "cache_hit_pct": round(self.state.cache_hit_ratio * 100.0, 1),
            "output_tokens": self.state.output_tokens,
            "reasoning_tokens": self.state.reasoning_tokens,
            "cost_usd": round(self.state.cost_usd, 6),
            "events": len(self.state.events),
            "snapshots": len(self.state.snapshots),
            "worktree_fingerprint": fp,
        }
        out = (
            f"OBJETIVO: {self.state.objetivo_id} ({self.state.completed_steps}/{len(self.state.steps)} passed) | "
            f"Model: {self.state.model} [{self.state.spoof_badge}] | "
            f"Mode: {self.state.workflow_mode} / {self.state.scaffold_level} | "
            f"Cassandra: p_error={self.state.p_error:.2f}, p_loop={self.state.p_loop:.2f} | "
            f"Tokens: in={self.state.input_tokens:,} (cache={self.state.cache_read_tokens:,}, {self.state.cache_hit_ratio*100:.1f}%), "
            f"out={self.state.output_tokens:,} | Snapshots={len(self.state.snapshots)}"
        )
        self.state.status_banner = "Status refreshed."
        return CommandResult(ok=True, command="/status", output=out, data=data)

    # -- Renderers (Rich + Graceful ANSI/Stdlib Fallback) ------------------

    def _risk_color_rich(self, val: float) -> str:
        if val >= self.state.cassandra_threshold:
            return "bold red"
        if val >= self.state.cassandra_threshold * 0.65:
            return "yellow"
        return "green"

    def _badge_style_rich(self) -> str:
        if self.state.spoof_badge == BADGE_VERIFIED:
            return "bold green"
        if self.state.spoof_badge == BADGE_SPOOF:
            return "bold white on red"
        return "bold yellow"

    def _render_rich_to_str(self, *, width: int = 110, max_events: int = 8) -> str:
        buf = io.StringIO()
        console = Console(file=buf, width=width, force_terminal=self.ansi_color, color_system="standard" if self.ansi_color else None)
        st = self.state

        # 1. Header bar
        hdr = Text()
        hdr.append("EIGEN ", style="bold cyan")
        hdr.append("│ ", style="dim")
        hdr.append(f"Model: {st.model} ", style="bold white")
        hdr.append(f"[{st.spoof_badge}]", style=self._badge_style_rich())
        if st.behavior_sha256:
            hdr.append(f" ({st.behavior_sha256[:10]})", style="dim")
        hdr.append(" │ ", style="dim")
        hdr.append(f"Scaffold: {st.scaffold_level}", style="bold magenta")
        hdr.append(" │ ", style="dim")
        hdr.append(f"Mode: {st.workflow_mode}", style="bold blue")
        console.print(Panel(hdr, box=rich_box.ROUNDED, border_style="cyan", padding=(0, 1)))

        # 2. Telemetry & Cassandra Gauges
        metrics_tbl = Table(box=rich_box.SIMPLE_HEAVY, expand=True, show_header=True)
        metrics_tbl.add_column("Cassandra Risk Gauges", ratio=1)
        metrics_tbl.add_column("Tokens & Cache-Hit Counters", ratio=1)

        cass = Text()
        cass.append("p_error: ", style="bold")
        cass.append(format_gauge_bar(st.p_error) + "\n", style=self._risk_color_rich(st.p_error))
        cass.append("p_loop:  ", style="bold")
        cass.append(format_gauge_bar(st.p_loop), style=self._risk_color_rich(st.p_loop))

        tok = Text()
        tok.append(f"Input:  {st.input_tokens:,}   Cache Read: {st.cache_read_tokens:,} ({st.cache_hit_ratio * 100:.1f}%)\n")
        tok.append(f"Output: {st.output_tokens:,}   Reasoning:  {st.reasoning_tokens:,}   Cost: ${st.cost_usd:.5f}")
        metrics_tbl.add_row(cass, tok)
        console.print(Panel(metrics_tbl, title="Telemetry", border_style="blue", box=rich_box.ROUNDED))

        # 3. <OBJETIVO> Checklist
        obj_tbl = Table(box=rich_box.SIMPLE, expand=True)
        obj_tbl.add_column("#", width=4, justify="right")
        obj_tbl.add_column("State", width=13)
        obj_tbl.add_column("Domain", width=14)
        obj_tbl.add_column("Step", ratio=1)
        obj_tbl.add_column("Oracle", width=10)
        if st.steps:
            for step in st.steps:
                icon = _STEP_ICONS.get(step.status, "·")
                style = {
                    "passed": "green",
                    "running": "cyan",
                    "failed": "red",
                    "rolled_back": "yellow",
                }.get(step.status, "dim")
                obj_tbl.add_row(
                    str(step.step_idx),
                    Text(f"{icon} {step.status}", style=style),
                    step.domain,
                    step.title,
                    step.oracle_verdict or "-",
                )
        else:
            obj_tbl.add_row("-", "idle", "-", "No active <OBJETIVO> plan loaded.", "-")
        obj_title = f"<OBJETIVO> {st.objetivo_id} ({st.completed_steps}/{len(st.steps)})"
        console.print(Panel(obj_tbl, title=obj_title, border_style="green", box=rich_box.ROUNDED))

        # 4. Event / Conversation Log
        log_tbl = Table(box=rich_box.SIMPLE, expand=True, show_header=True)
        log_tbl.add_column("#", width=4, justify="right")
        log_tbl.add_column("Type", width=16)
        log_tbl.add_column("Kind", width=10)
        log_tbl.add_column("Detail", ratio=1)
        if st.events:
            start_idx = max(1, len(st.events) - max_events + 1)
            for idx, ev in enumerate(st.events[-max_events:], start=start_idx):
                etype = str(ev.get("event_type") or ev.get("role") or "event")
                tkind = str(ev.get("turn_kind") or ("error" if ev.get("is_error") else "-"))
                tname = str(ev.get("tool_name") or "")
                body = str(
                    ev.get("prompt_text")
                    or ev.get("assistant_text")
                    or ev.get("content")
                    or ev.get("tool_output")
                    or ""
                ).replace("\n", " ")[:90]
                detail = f"[{tname}] {body}".strip() if tname else body
                log_tbl.add_row(str(idx), etype, tkind, detail)
        else:
            log_tbl.add_row("-", "-", "-", "(no conversation/events yet)")
        console.print(
            Panel(
                log_tbl,
                title=f"Conversation / Event Log (events={len(st.events)}, snapshots={len(st.snapshots)})",
                border_style="white",
                box=rich_box.ROUNDED,
            )
        )

        # 5. Status & Command Footer
        console.print(f"[bold]Status:[/bold] {st.status_banner}")
        console.print(
            "[dim]Commands: /compact | /rewind | /mode <L0|L1|L2|plan|build|verify> | "
            "/model <name> | /clean-trace <in> <out> | /history | /status | /help | /quit[/dim]"
        )
        return buf.getvalue()

    def _render_ansi_fallback(self, *, width: int = 110, max_events: int = 8) -> str:
        st = self.state
        bar = "=" * min(width, 96)
        c_cyan = "\033[1;36m" if self.ansi_color else ""
        c_green = "\033[1;32m" if self.ansi_color else ""
        c_red = "\033[1;31m" if self.ansi_color else ""
        c_yellow = "\033[1;33m" if self.ansi_color else ""
        c_rst = "\033[0m" if self.ansi_color else ""

        badge_c = c_green if st.spoof_badge == BADGE_VERIFIED else (c_red if st.spoof_badge == BADGE_SPOOF else c_yellow)
        lines = [
            bar,
            f"{c_cyan}EIGEN TUI{c_rst} | Model: {st.model} {badge_c}[{st.spoof_badge}]{c_rst}"
            + (f" ({st.behavior_sha256[:10]})" if st.behavior_sha256 else "")
            + f" | Scaffold: {st.scaffold_level} | Mode: {st.workflow_mode}",
            bar,
            f"Cassandra  p_error: {format_gauge_bar(st.p_error)}   p_loop: {format_gauge_bar(st.p_loop)}",
            f"Tokens     in={st.input_tokens:,}  cache_read={st.cache_read_tokens:,} ({st.cache_hit_ratio * 100:.1f}%)"
            f"  out={st.output_tokens:,}  reason={st.reasoning_tokens:,}  cost=${st.cost_usd:.5f}",
            "-" * min(width, 96),
            f"<OBJETIVO> {st.objetivo_id} ({st.completed_steps}/{len(st.steps)} passed)",
        ]
        if st.steps:
            for step in st.steps:
                icon = _STEP_ICONS.get(step.status, "·")
                lines.append(
                    f"  [{icon}] #{step.step_idx} ({step.domain}) {step.title} — {step.status}"
                    + (f" [{step.oracle_verdict}]" if step.oracle_verdict else "")
                )
        else:
            lines.append("  (no active <OBJETIVO> plan loaded)")
        lines.append("-" * min(width, 96))
        lines.append(f"Conversation / Event Log (events={len(st.events)}, snapshots={len(st.snapshots)}):")
        if st.events:
            start_idx = max(1, len(st.events) - max_events + 1)
            for idx, ev in enumerate(st.events[-max_events:], start=start_idx):
                etype = str(ev.get("event_type") or ev.get("role") or "event")
                body = str(
                    ev.get("prompt_text")
                    or ev.get("assistant_text")
                    or ev.get("content")
                    or ev.get("tool_output")
                    or ""
                ).replace("\n", " ")[:80]
                lines.append(f"  #{idx:02d} [{etype}] {body}")
        else:
            lines.append("  (no conversation/events yet)")
        lines.append(bar)
        lines.append(f"Status: {st.status_banner}")
        lines.append(
            "Commands: /compact | /rewind | /mode <L0|L1|L2|plan|build|verify> | "
            "/model <name> | /clean-trace <in> <out> | /history | /status | /help | /quit"
        )
        return "\n".join(lines) + "\n"

    def render_to_str(self, *, width: int = 110, max_events: int = 8) -> str:
        if self.use_rich:
            return self._render_rich_to_str(width=width, max_events=max_events)
        return self._render_ansi_fallback(width=width, max_events=max_events)

    def render(self, stream: Any = None, *, width: int = 110) -> None:
        target = stream if stream is not None else sys.stdout
        target.write(self.render_to_str(width=width))
        target.flush()

    def run(
        self,
        *,
        commands: Sequence[str] | None = None,
        once: bool = False,
        input_fn: Callable[[str], str] | None = None,
        output_stream: Any = None,
        width: int = 110,
    ) -> list[CommandResult]:
        """Run interactive REPL, single-frame render (`once=True`), or scripted headless commands."""
        out = output_stream if output_stream is not None else sys.stdout
        results: list[CommandResult] = []
        self.render(out, width=width)
        if once:
            return results

        if commands is not None:
            for raw in commands:
                res = self.handle_command(raw)
                results.append(res)
                if res.output:
                    out.write(res.output + "\n")
                if res.should_quit or self.state.should_quit:
                    break
            if not self.state.should_quit:
                self.render(out, width=width)
            return results

        reader = input_fn or input
        while not self.state.should_quit:
            try:
                raw = reader("eigen> ")
            except (EOFError, KeyboardInterrupt):
                self.state.should_quit = True
                break
            res = self.handle_command(raw)
            results.append(res)
            if res.output:
                out.write(res.output + "\n")
            if not self.state.should_quit:
                self.render(out, width=width)
        return results


def run_tui(
    *,
    workspace: Path = Path("."),
    plan_path: Path | None = None,
    control_db_path: Path | None = None,
    model: str = "muse-ember-1.1-free",
    mode: str | None = None,
    use_rich: bool = True,
    ansi_color: bool = True,
    once: bool = False,
    commands: Sequence[str] | None = None,
    output_stream: Any = None,
) -> tuple[EigenTUI, list[CommandResult]]:
    """High-level factory + runner for CLI `python -m eigen tui`."""
    state = TUIState(
        workspace=workspace.resolve(),
        control_db_path=control_db_path.resolve() if control_db_path is not None else None,
        model=model,
    )
    tui = EigenTUI(state, use_rich=use_rich, ansi_color=ansi_color)
    tui._refresh_model_calibration(model)
    if plan_path is not None and plan_path.is_file():
        tui.load_objetivo_plan(plan_path)
    if mode:
        tui.handle_command(f"/mode {mode}")
    # Capture clean post-init snapshot as snapshot #1
    tui.state.snapshots.clear()
    tui.take_snapshot("initial")
    results = tui.run(commands=commands, once=once, output_stream=output_stream)
    return tui, results


__all__ = [
    "BADGE_SPOOF",
    "BADGE_UNVERIFIED",
    "BADGE_VERIFIED",
    "CommandResult",
    "EigenTUI",
    "ObjetivoStepView",
    "RICH_AVAILABLE",
    "TUIState",
    "TurnSnapshot",
    "WORKFLOW_MODES",
    "WorktreeSnapshot",
    "badge_from_spoof_verdict",
    "capture_worktree_snapshot",
    "format_gauge_bar",
    "restore_worktree_snapshot",
    "run_tui",
]

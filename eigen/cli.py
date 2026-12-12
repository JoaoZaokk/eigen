"""CLI entrypoint: python -m eigen {lint,verify,fingerprint,screen,self-check,sandbox-run,recipe-validate,compile,run-code,objetivo,split-traces,trace-clean,tui}."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .calibration import builtin_self_check
from .compiler import (
    DEFAULT_MCP_SHIM,
    DEFAULT_MUXD_URL,
    DEFAULT_WIRE_URL,
    SUPPORTED_TARGETS,
    CompileError,
    compile_recipe,
)
from .kernel import parse_objetivo_plan, run_objetivo
from .recipe import load_recipe, validate_recipe
from .runner import CodeRunner, RunnerConfig
from .sandbox import BwrapUnavailableError, DEFAULT_BWRAP, DEFAULT_PRLIMIT, SandboxConfig, SandboxError, run_sandboxed
from .splitter import split_from_control_db
from .trace_cleaner import TraceCleanConfig, clean_trace_file
from .tui import run_tui
from .verify import TaskPack, checkpoint_guard, lint_pack, screen_lesson, tree_fingerprint, verify_pack


def _emit(payload: dict) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m eigen", description="Eigen Layer 0 deterministic gate")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_lint = sub.add_parser("lint", help="Lint a TaskPack JSON contract")
    p_lint.add_argument("pack", type=Path)
    p_lint.add_argument("--repo", type=Path, default=Path("."))

    p_ver = sub.add_parser("verify", help="Run TaskPack oracle gate inside fail-closed bwrap sandbox")
    p_ver.add_argument("pack", type=Path)
    p_ver.add_argument("--repo", type=Path, default=Path("."))
    p_ver.add_argument("--base-ref", default="HEAD")
    p_ver.add_argument("--post-url", default=None)
    p_ver.add_argument("--timeout", type=float, default=60.0)
    p_ver.add_argument("--no-seccomp", action="store_true")
    p_ver.add_argument("--exclude", action="append", default=[])
    p_ver.add_argument("--expect-fingerprint", default=None)

    p_fp = sub.add_parser("fingerprint", help="Compute deterministic working-tree SHA-256 fingerprint")
    p_fp.add_argument("--repo", type=Path, default=Path("."))
    p_fp.add_argument("--exclude", action="append", default=[])
    p_fp.add_argument("--expect", default=None, help="Verify against expected fingerprint (checkpoint_guard)")

    p_scr = sub.add_parser("screen", help="Screen a lesson for injection, secrets, URLs, or invisible Unicode")
    p_scr.add_argument("--text", default=None)
    p_scr.add_argument("--file", type=Path, default=None)
    p_scr.add_argument("--max-chars", type=int, default=800)

    p_sc = sub.add_parser("self-check", help="Run dual clean/broken calibration self-check")
    p_sc.add_argument("--log-jsonl", type=Path, default=None)

    p_sb = sub.add_parser("sandbox-run", help="Execute a command inside fail-closed bwrap + prlimit sandbox")
    p_sb.add_argument("--workspace", type=Path, default=Path("."))
    p_sb.add_argument("--timeout", type=float, default=30.0)
    p_sb.add_argument("--no-seccomp", action="store_true")
    p_sb.add_argument("--share-net", action="store_true")
    p_sb.add_argument("--ro-bind", action="append", default=[])
    p_sb.add_argument("--bwrap-path", default=DEFAULT_BWRAP)
    p_sb.add_argument("--prlimit-path", default=DEFAULT_PRLIMIT)
    p_sb.add_argument("--json", dest="as_json", action="store_true")
    p_sb.add_argument("command", nargs=argparse.REMAINDER)

    p_rv = sub.add_parser("recipe-validate", help="Validate a canonical recipe.yaml/json & run sandboxed contract tests")
    p_rv.add_argument("recipe", type=Path)
    p_rv.add_argument("--workspace", type=Path, default=None)
    p_rv.add_argument("--skip-contract-tests", action="store_true")

    p_cp = sub.add_parser("compile", help="Compile canonical recipe.yaml/json to target harness configs")
    p_cp.add_argument("recipe", type=Path)
    p_cp.add_argument("--target", required=True, choices=list(SUPPORTED_TARGETS))
    p_cp.add_argument("--out-dir", type=Path, required=True)
    p_cp.add_argument("--mcp-shim", default=DEFAULT_MCP_SHIM)
    p_cp.add_argument("--wire-url", default=DEFAULT_WIRE_URL)
    p_cp.add_argument("--muxd-url", default=DEFAULT_MUXD_URL)
    p_cp.add_argument("--strict-hooks", action="store_true")

    p_rc = sub.add_parser("run-code", help="Execute one or more Python cells in persistent bwrap execute_code runner")
    p_rc.add_argument("--workspace", type=Path, default=Path("."))
    p_rc.add_argument("--cell", action="append", default=[], help="Python code cell (repeatable; persists state across cells)")
    p_rc.add_argument("--file", type=Path, default=None, help="Read a single Python cell from file")
    p_rc.add_argument("--scaffold-level", default="L2", choices=["L3", "L2", "L1", "L0"])
    p_rc.add_argument("--max-turns", type=int, default=30)
    p_rc.add_argument("--max-no-action-turns", type=int, default=3)
    p_rc.add_argument("--timeout", type=float, default=15.0)
    p_rc.add_argument("--no-seccomp", action="store_true")
    p_rc.add_argument("--trace-jsonl", type=Path, default=None)
    p_rc.add_argument("--post-url", default=None)
    p_rc.add_argument("--recipe-sha256", default=None)

    p_obj = sub.add_parser("objetivo", help="Execute an <OBJETIVO> N </OBJETIVO> plan across isolated git worktrees")
    p_obj.add_argument("plan", type=Path)
    p_obj.add_argument("--repo", type=Path, default=Path("."))
    p_obj.add_argument("--control-db", type=Path, required=True)
    p_obj.add_argument("--split-out-dir", type=Path, default=None)
    p_obj.add_argument("--harness", default="bwrap-local")
    p_obj.add_argument("--provider", default="local")
    p_obj.add_argument("--model", default="default")
    p_obj.add_argument("--recipe-sha256", default="")
    p_obj.add_argument("--strategy", default="thompson", choices=["thompson", "ucb"])
    p_obj.add_argument("--seed", type=int, default=None)
    p_obj.add_argument("--continue-on-fail", action="store_true")
    p_obj.add_argument("--post-url", default=None)

    p_sp = sub.add_parser("split-traces", help="Route control.db objetivo_runs + v2 traces into 4 JSONL buckets")
    p_sp.add_argument("--control-db", type=Path, required=True)
    p_sp.add_argument("--out-dir", type=Path, required=True)
    p_sp.add_argument("--objetivo-id", default=None)
    p_sp.add_argument("--extra-events", type=Path, default=None)

    p_tc = sub.add_parser("trace-clean", help="Deterministically sanitize a JSONL/JSON trace for SFT/OPD/compaction")
    p_tc.add_argument("input", type=Path)
    p_tc.add_argument("output", type=Path)
    p_tc.add_argument("--keep-scaffold", action="store_true")
    p_tc.add_argument("--keep-loops", action="store_true")
    p_tc.add_argument("--no-preserve-repair-pairs", action="store_true")
    p_tc.add_argument("--no-secret-scrub", action="store_true")
    p_tc.add_argument("--no-pii-scrub", action="store_true")
    p_tc.add_argument("--no-path-scrub", action="store_true")
    p_tc.add_argument("--no-compact-outputs", action="store_true")
    p_tc.add_argument("--no-trim-thinking", action="store_true")
    p_tc.add_argument("--max-tool-chars", type=int, default=2400)
    p_tc.add_argument("--tool-head-chars", type=int, default=1000)
    p_tc.add_argument("--tool-tail-chars", type=int, default=1000)
    p_tc.add_argument("--thinking-max-chars", type=int, default=6000)
    p_tc.add_argument("--workspace-root", action="append", default=[])

    p_tui = sub.add_parser("tui", help="Launch interactive Rich/ANSI terminal UI for eigen")
    p_tui.add_argument("--workspace", type=Path, default=Path("."))
    p_tui.add_argument("--plan", type=Path, default=None)
    p_tui.add_argument("--control-db", type=Path, default=None)
    p_tui.add_argument("--model", default="muse-ember-1.1-free")
    p_tui.add_argument("--mode", default=None)
    p_tui.add_argument("--no-rich", action="store_true")
    p_tui.add_argument("--no-color", action="store_true")
    p_tui.add_argument("--once", action="store_true")
    p_tui.add_argument("--command", action="append", default=[], help="Run slash command(s) headlessly and exit")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "lint":
        pack = TaskPack.from_json_file(args.pack)
        res = lint_pack(pack, args.repo)
        _emit(asdict(res))
        return 0 if res.ok else 1

    if args.cmd == "verify":
        pack = TaskPack.from_json_file(args.pack)
        cfg = SandboxConfig(
            workspace=args.repo.resolve(),
            timeout_s=args.timeout,
            enable_seccomp=not args.no_seccomp,
        )
        rep = verify_pack(
            pack,
            args.repo,
            sandbox_config=cfg,
            base_ref=args.base_ref,
            post_url=args.post_url,
            exclude=args.exclude,
        )
        out = rep.to_dict()
        ok = rep.passed
        if args.expect_fingerprint:
            cg = checkpoint_guard(args.expect_fingerprint, args.repo, exclude=args.exclude)
            out["checkpoint_guard"] = asdict(cg)
            out["checkpoint_guard"]["attribution"] = cg.attribution.value if cg.attribution else None
            ok = ok and cg.ok
        _emit(out)
        return 0 if ok else 1

    if args.cmd == "fingerprint":
        if args.expect:
            cg = checkpoint_guard(args.expect, args.repo, exclude=args.exclude)
            out = asdict(cg)
            out["attribution"] = cg.attribution.value if cg.attribution else None
            _emit(out)
            return 0 if cg.ok else 1
        fp = tree_fingerprint(args.repo, exclude=args.exclude)
        _emit({"repo": str(args.repo.resolve()), "fingerprint": fp})
        return 0

    if args.cmd == "screen":
        if args.text is not None:
            text = args.text
        elif args.file is not None:
            text = args.file.read_text(encoding="utf-8")
        else:
            text = sys.stdin.read()
        res = screen_lesson(text, max_chars=args.max_chars)
        _emit(asdict(res))
        return 0 if res.ok else 1

    if args.cmd == "self-check":
        cal = builtin_self_check(log_path=args.log_jsonl)
        _emit(cal.to_dict())
        return 0 if cal.ok else 1

    if args.cmd == "sandbox-run":
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            print("sandbox-run requires a command after --", file=sys.stderr)
            return 2
        cfg = SandboxConfig(
            workspace=args.workspace.resolve(),
            timeout_s=args.timeout,
            enable_seccomp=not args.no_seccomp,
            share_net=args.share_net,
            extra_ro_binds=tuple(args.ro_bind),
            bwrap_path=args.bwrap_path,
            prlimit_path=args.prlimit_path,
        )
        try:
            res = run_sandboxed(cmd, cfg)
        except (BwrapUnavailableError, SandboxError) as exc:
            if args.as_json:
                _emit({"ok": False, "error": str(exc)})
            else:
                print(f"sandbox error: {exc}", file=sys.stderr)
            return 126
        if args.as_json:
            _emit(asdict(res))
        else:
            if res.stdout:
                sys.stdout.write(res.stdout)
            if res.stderr:
                sys.stderr.write(res.stderr)
        return 124 if res.timed_out else res.returncode

    if args.cmd == "recipe-validate":
        try:
            rec = load_recipe(args.recipe)
        except (OSError, ValueError) as exc:
            _emit({"ok": False, "errors": [str(exc)]})
            return 1
        res = validate_recipe(
            rec,
            workspace=args.workspace,
            run_contract_tests=not args.skip_contract_tests,
        )
        _emit(res.to_dict())
        return 0 if res.ok else 1

    if args.cmd == "compile":
        try:
            rec = load_recipe(args.recipe)
            cres = compile_recipe(
                rec,
                args.target,
                args.out_dir,
                mcp_shim=args.mcp_shim,
                wire_url=args.wire_url,
                muxd_url=args.muxd_url,
                strict_hooks=args.strict_hooks,
            )
        except (OSError, ValueError, CompileError) as exc:
            _emit({"ok": False, "error": str(exc)})
            return 1
        _emit({"ok": True, **cres.to_dict()})
        return 0

    if args.cmd == "run-code":
        cells = list(args.cell)
        if args.file is not None:
            cells.append(args.file.read_text(encoding="utf-8"))
        if not cells:
            cells.append(sys.stdin.read())
        rcfg = RunnerConfig(
            workspace=args.workspace.resolve(),
            max_turns=args.max_turns,
            max_no_action_turns=args.max_no_action_turns,
            scaffold_level=args.scaffold_level,
            cell_timeout_s=args.timeout,
            enable_seccomp=not args.no_seccomp,
            trace_jsonl=args.trace_jsonl,
            post_url=args.post_url,
            recipe_sha256=args.recipe_sha256,
        )
        try:
            with CodeRunner(rcfg) as runner:
                summary = runner.run_cells(cells)
        except (BwrapUnavailableError, SandboxError) as exc:
            _emit({"ok": False, "error": str(exc)})
            return 126
        _emit(summary.to_dict())
        return 0 if summary.ok else 1

    if args.cmd == "objetivo":
        try:
            plan = parse_objetivo_plan(args.plan)
        except (OSError, ValueError) as exc:
            _emit({"ok": False, "error": str(exc)})
            return 1
        rep = run_objetivo(
            plan,
            args.repo,
            control_db_path=args.control_db,
            split_out_dir=args.split_out_dir,
            default_harness=args.harness,
            default_provider=args.provider,
            default_model=args.model,
            default_recipe_sha256=args.recipe_sha256,
            bandit_strategy=args.strategy,
            bandit_seed=args.seed,
            stop_on_fail=not args.continue_on_fail,
            post_url=args.post_url,
        )
        _emit(rep.to_dict())
        return 0 if rep.passed else 1

    if args.cmd == "split-traces":
        srep = split_from_control_db(
            args.control_db,
            args.out_dir,
            objetivo_id=args.objetivo_id,
            extra_events_jsonl=args.extra_events,
        )
        _emit(srep.to_dict())
        return 0

    if args.cmd == "trace-clean":
        cfg = TraceCleanConfig(
            scaffold_strip=not args.keep_scaffold,
            collapse_loops=not args.keep_loops,
            preserve_error_fix_pairs=not args.no_preserve_repair_pairs,
            secret_scrub=not args.no_secret_scrub,
            scrub_pii=not args.no_pii_scrub,
            scrub_paths=not args.no_path_scrub,
            compact_outputs=not args.no_compact_outputs,
            max_tool_output_chars=args.max_tool_chars,
            tool_head_chars=args.tool_head_chars,
            tool_tail_chars=args.tool_tail_chars,
            trim_thinking=not args.no_trim_thinking,
            thinking_max_chars=args.thinking_max_chars,
            workspace_roots=tuple(args.workspace_root),
        )
        try:
            res = clean_trace_file(args.input, args.output, config=cfg)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _emit({"ok": False, "error": str(exc)})
            return 1
        _emit(
            {
                "ok": True,
                "input": str(args.input.resolve()),
                "output": str(args.output.resolve()),
                "stats": res.stats.to_dict(),
            }
        )
        return 0

    if args.cmd == "tui":
        if args.plan is not None and not args.plan.is_file():
            _emit({"ok": False, "error": f"plan file not found: {args.plan}"})
            return 1
        try:
            run_tui(
                workspace=args.workspace,
                plan_path=args.plan,
                control_db_path=args.control_db,
                model=args.model,
                mode=args.mode,
                use_rich=not args.no_rich,
                ansi_color=not args.no_color,
                once=args.once,
                commands=args.command if args.command else None,
            )
        except (OSError, ValueError) as exc:
            _emit({"ok": False, "error": str(exc)})
            return 1
        return 0

    return 2

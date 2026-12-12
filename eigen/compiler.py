"""Thin multi-harness compiler from canonical Recipe IR to 5 target runtimes."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .recipe import HookSpec, Recipe, recipe_sha256

logger = logging.getLogger(__name__)

SUPPORTED_TARGETS: tuple[str, ...] = (
    "claude-code",
    "codex",
    "antigravity",
    "opencode",
    "bwrap-local",
)
MARKER_START = "<!-- EIGEN-RECIPE-START -->"
MARKER_END = "<!-- EIGEN-RECIPE-END -->"
TOML_MARKER_START = "# EIGEN-RECIPE-START"
TOML_MARKER_END = "# EIGEN-RECIPE-END"
DEFAULT_MCP_SHIM = "cortex-mcp-shim"
DEFAULT_WIRE_URL = "http://127.0.0.1:8789"
DEFAULT_MUXD_URL = "http://127.0.0.1:8788"

_EVENT_NORM_MAP: dict[str, str] = {
    "sessionstart": "SessionStart",
    "userpromptsubmit": "UserPromptSubmit",
    "userprompt": "UserPromptSubmit",
    "pretooluse": "PreToolUse",
    "pretool": "PreToolUse",
    "posttooluse": "PostToolUse",
    "posttool": "PostToolUse",
    "stop": "Stop",
    "stopfailure": "StopFailure",
    "precompact": "PreCompact",
}


class CompileError(ValueError):
    """Raised on invalid compilation target or hard-guard violation."""


class AntigravityPreToolUseError(CompileError):
    """Raised in strict mode when attempting to emit PreToolUse hooks for Antigravity."""


@dataclass
class CompileResult:
    target: str
    recipe_id: str
    recipe_sha256: str
    out_dir: str
    written_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    refused_hooks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_hook_event(event: str) -> str:
    key = re.sub(r"[\s_-]+", "", event.strip().lower())
    return _EVENT_NORM_MAP.get(key, event.strip())


def is_pre_tool_use(event: str) -> bool:
    return normalize_hook_event(event) == "PreToolUse"


def upsert_marked_block(
    existing: str,
    body: str,
    *,
    start_marker: str = MARKER_START,
    end_marker: str = MARKER_END,
) -> str:
    """Idempotently insert or replace a marked block while preserving surrounding text."""
    block = f"{start_marker}\n{body.rstrip()}\n{end_marker}\n"
    s_idx = existing.find(start_marker)
    e_idx = existing.find(end_marker)
    if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
        after_end = e_idx + len(end_marker)
        if after_end < len(existing) and existing[after_end] == "\n":
            after_end += 1
        return existing[:s_idx] + block + existing[after_end:]
    if not existing:
        return block
    sep = "" if existing.endswith("\n\n") else ("\n" if existing.endswith("\n") else "\n\n")
    return existing + sep + block


def _read_json_or_empty(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except ValueError:
        return {}


def _write_text(path: Path, content: str, written: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    written.append(str(path))


def _write_json(path: Path, payload: dict[str, Any], written: list[str]) -> None:
    _write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n", written)


def _merge_hook_entries(existing: list[Any], new_entries: list[dict[str, Any]]) -> list[Any]:
    kept = [
        item for item in existing
        if not (isinstance(item, dict) and item.get("_managed_by") == "eigen-recipe")
    ]
    return kept + new_entries


def _hook_entry(hook: HookSpec, target: str, sha: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "_managed_by": "eigen-recipe",
        "recipe_sha256": sha,
        "harness": target,
        "hooks": [{"type": "command", "command": hook.command, "timeout": hook.timeout_s}],
    }
    if hook.matcher:
        entry["matcher"] = hook.matcher
    return entry


def _render_recipe_markdown(recipe: Recipe, target: str, sha: str, wire_url: str, muxd_url: str) -> str:
    cp = recipe.control_policy
    lines = [
        f"## Eigen Recipe: `{recipe.id}` v{recipe.semver} (`{target}`)",
        "",
        f"- `api_version`: `{recipe.api_version}`",
        f"- `recipe_sha256`: `{sha}`",
        f"- `domain`: `{recipe.domain}`",
        f"- `control_policy`: `max_turns={cp.max_turns}`, `max_no_action_turns={cp.max_no_action_turns}`, `scaffold_level={cp.scaffold_level}`",
        f"- `wire_url`: `{wire_url}` | `muxd_url`: `{muxd_url}`",
    ]
    if recipe.instructions.strip():
        lines.extend(["", "### Instructions", "", recipe.instructions.strip()])
    if recipe.model_routing:
        lines.extend(["", "### Model Routing", ""])
        for r in recipe.model_routing:
            eff = f" (effort={r.reasoning_effort})" if r.reasoning_effort else ""
            lines.append(f"- `{r.role}` -> `{r.provider}/{r.model}` via `{r.wire_url}`{eff}")
    if recipe.skills:
        lines.extend(["", "### Verified Skills", ""])
        for sk in sorted(recipe.skills, key=lambda s: s.name):
            lines.append(f"- `{sk.name}`: {sk.description}")
    return "\n".join(lines)


def _mcp_env(recipe: Recipe, target: str, sha: str, wire_url: str, muxd_url: str) -> dict[str, str]:
    return {
        "CORTEX_HARNESS": target,
        "CORTEX_RECIPE_SHA256": sha,
        "CORTEX_SCAFFOLD_LEVEL": recipe.control_policy.scaffold_level,
        "CORTEX_WIRE_URL": wire_url,
        "CORTEX_MUXD_URL": muxd_url,
    }


def _build_mcp_servers(
    recipe: Recipe,
    target: str,
    sha: str,
    mcp_shim: str,
    wire_url: str,
    muxd_url: str,
) -> dict[str, dict[str, Any]]:
    env = _mcp_env(recipe, target, sha, wire_url, muxd_url)
    servers: dict[str, dict[str, Any]] = {
        "cortex": {
            "command": mcp_shim,
            "args": ["cortex"],
            "env": dict(env),
        }
    }
    for t in sorted(recipe.tools, key=lambda x: x.name):
        if t.enabled and t.kind == "mcp" and t.name != "cortex":
            servers[t.name] = {
                "command": mcp_shim,
                "args": [t.name, *t.args],
                "env": dict(env),
            }
    return servers


def _emit_skills(recipe: Recipe, skills_root: Path, sha: str, written: list[str]) -> None:
    for sk in sorted(recipe.skills, key=lambda s: s.name):
        skill_path = skills_root / sk.name / "SKILL.md"
        existing = skill_path.read_text(encoding="utf-8") if skill_path.is_file() else ""
        body = (
            f"# {sk.name}\n\n"
            f"- `recipe_id`: `{recipe.id}`\n"
            f"- `recipe_sha256`: `{sha}`\n"
            f"- `description`: {sk.description}\n\n"
            f"{sk.instructions.strip()}"
        )
        _write_text(skill_path, upsert_marked_block(existing, body), written)


def compile_recipe(
    recipe: Recipe,
    target: str,
    out_dir: Path,
    *,
    mcp_shim: str = DEFAULT_MCP_SHIM,
    wire_url: str = DEFAULT_WIRE_URL,
    muxd_url: str = DEFAULT_MUXD_URL,
    strict_hooks: bool = False,
) -> CompileResult:
    """Compile canonical Recipe IR to target harness files inside out_dir."""
    if target not in SUPPORTED_TARGETS:
        raise CompileError(f"Unsupported target {target!r}; expected one of {SUPPORTED_TARGETS}")

    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sha = recipe_sha256(recipe)
    written: list[str] = []
    warnings: list[str] = []
    refused_hooks: list[dict[str, Any]] = []

    md_body = _render_recipe_markdown(recipe, target, sha, wire_url, muxd_url)
    md_rel = {"claude-code": "CLAUDE.md", "antigravity": "GEMINI.md"}.get(target, "AGENTS.md")
    md_path = out / md_rel
    old_md = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    _write_text(md_path, upsert_marked_block(old_md, md_body), written)

    mcp_servers = _build_mcp_servers(recipe, target, sha, mcp_shim, wire_url, muxd_url)

    if target == "claude-code":
        settings_path = out / ".claude" / "settings.json"
        settings = _read_json_or_empty(settings_path)
        hooks_map = settings.get("hooks") if isinstance(settings.get("hooks"), dict) else {}
        grouped: dict[str, list[dict[str, Any]]] = {}
        for h in recipe.hooks:
            ev = normalize_hook_event(h.event)
            grouped.setdefault(ev, []).append(_hook_entry(h, target, sha))
        for ev, entries in grouped.items():
            cur = hooks_map.get(ev) if isinstance(hooks_map.get(ev), list) else []
            hooks_map[ev] = _merge_hook_entries(cur, entries)
        settings["hooks"] = hooks_map
        env_block = settings.get("env") if isinstance(settings.get("env"), dict) else {}
        env_block.update(_mcp_env(recipe, target, sha, wire_url, muxd_url))
        env_block["ANTHROPIC_BASE_URL"] = wire_url
        settings["env"] = env_block
        _write_json(settings_path, settings, written)

        mcp_path = out / ".mcp.json"
        mcp_obj = _read_json_or_empty(mcp_path)
        srvs = mcp_obj.get("mcpServers") if isinstance(mcp_obj.get("mcpServers"), dict) else {}
        srvs.update(mcp_servers)
        mcp_obj["mcpServers"] = srvs
        _write_json(mcp_path, mcp_obj, written)
        _emit_skills(recipe, out / ".claude" / "skills", sha, written)

    elif target == "codex":
        hooks_path = out / ".codex" / "hooks.json"
        h_obj = _read_json_or_empty(hooks_path)
        hooks_map = h_obj.get("hooks") if isinstance(h_obj.get("hooks"), dict) else {}
        grouped = {}
        for h in recipe.hooks:
            ev = normalize_hook_event(h.event)
            grouped.setdefault(ev, []).append(_hook_entry(h, target, sha))
        for ev, entries in grouped.items():
            cur = hooks_map.get(ev) if isinstance(hooks_map.get(ev), list) else []
            hooks_map[ev] = _merge_hook_entries(cur, entries)
        h_obj["hooks"] = hooks_map
        _write_json(hooks_path, h_obj, written)

        toml_path = out / ".codex" / "config.toml"
        old_toml = toml_path.read_text(encoding="utf-8") if toml_path.is_file() else ""
        toml_lines = [
            f'model_provider = "cortex_wire"',
            "",
            "[model_providers.cortex_wire]",
            f'name = "cortex-wire ({recipe.id})"',
            f'base_url = "{wire_url.rstrip("/")}/v1"',
            'wire_api = "responses"',
            "",
        ]
        for srv_name, srv_cfg in mcp_servers.items():
            args_lit = ", ".join(json.dumps(a) for a in srv_cfg["args"])
            toml_lines.extend([
                f"[mcp_servers.{srv_name}]",
                f'command = {json.dumps(srv_cfg["command"])}',
                f"args = [{args_lit}]",
                f"[mcp_servers.{srv_name}.env]",
            ])
            for ek, ev_val in sorted(srv_cfg["env"].items()):
                toml_lines.append(f"{ek} = {json.dumps(ev_val)}")
            toml_lines.append("")
        _write_text(
            toml_path,
            upsert_marked_block(old_toml, "\n".join(toml_lines), start_marker=TOML_MARKER_START, end_marker=TOML_MARKER_END),
            written,
        )
        _emit_skills(recipe, out / ".codex" / "skills", sha, written)

    elif target == "antigravity":
        # MANDATORY HARD GUARD (node_setup.py:267): NEVER emit PreToolUse for Antigravity
        # because an empty hook response denies the tool call. Degrade cleanly to PostToolUse + MCP/muxd.
        hooks_path = out / ".gemini" / "config" / "hooks.json"
        h_obj = _read_json_or_empty(hooks_path)
        hooks_map = h_obj.get("hooks") if isinstance(h_obj.get("hooks"), dict) else {}
        for existing_ev in [k for k in list(hooks_map) if is_pre_tool_use(k)]:
            hooks_map.pop(existing_ev, None)
            msg = (
                f"ANTIGRAVITY HARD GUARD (node_setup.py:267): stripped pre-existing {existing_ev!r} hook "
                "from .gemini/config/hooks.json; degraded to PostToolUse + MCP/muxd observation."
            )
            warnings.append(msg)
            logger.warning(msg)

        grouped = {}
        degraded_post_entries: list[dict[str, Any]] = []
        for h in recipe.hooks:
            ev = normalize_hook_event(h.event)
            if is_pre_tool_use(ev):
                if strict_hooks:
                    raise AntigravityPreToolUseError(
                        f"Refused to emit PreToolUse hook {h.command!r} for target 'antigravity' "
                        "(measured node_setup.py:267 invariant: empty response denies tool)."
                    )
                refused_hooks.append({"event": h.event, "command": h.command, "reason": "antigravity_pre_tool_use_forbidden"})
                msg = (
                    f"ANTIGRAVITY HARD GUARD (node_setup.py:267): refused PreToolUse hook {h.command!r} "
                    "(empty response denies tool in Antigravity); degraded to PostToolUse + cortex-mcp-shim/muxd."
                )
                warnings.append(msg)
                logger.warning(msg)
                degraded_hook = HookSpec(
                    event="PostToolUse",
                    command=h.command,
                    matcher=h.matcher,
                    timeout_s=h.timeout_s,
                )
                entry = _hook_entry(degraded_hook, target, sha)
                entry["degraded_from"] = "PreToolUse"
                degraded_post_entries.append(entry)
                continue
            grouped.setdefault(ev, []).append(_hook_entry(h, target, sha))

        if degraded_post_entries:
            grouped.setdefault("PostToolUse", []).extend(degraded_post_entries)

        for ev, entries in grouped.items():
            cur = hooks_map.get(ev) if isinstance(hooks_map.get(ev), list) else []
            hooks_map[ev] = _merge_hook_entries(cur, entries)
        # Hard assertion guaranteeing invariant is never violated.
        assert "PreToolUse" not in hooks_map, "Invariant violated: PreToolUse emitted for Antigravity!"
        h_obj["hooks"] = hooks_map
        _write_json(hooks_path, h_obj, written)

        mcp_path = out / ".gemini" / "antigravity" / "mcp_config.json"
        mcp_obj = _read_json_or_empty(mcp_path)
        srvs = mcp_obj.get("mcpServers") if isinstance(mcp_obj.get("mcpServers"), dict) else {}
        srvs.update(mcp_servers)
        mcp_obj["mcpServers"] = srvs
        _write_json(mcp_path, mcp_obj, written)
        _emit_skills(recipe, out / ".gemini" / "skills", sha, written)

    elif target == "opencode":
        oc_path = out / "opencode.json"
        oc_obj = _read_json_or_empty(oc_path)
        providers = oc_obj.get("provider") if isinstance(oc_obj.get("provider"), dict) else {}
        providers["cortex_wire"] = {
            "options": {"baseURL": f"{wire_url.rstrip('/')}/v1"},
            "models": {r.model: {"role": r.role, "provider": r.provider} for r in recipe.model_routing},
        }
        oc_obj["provider"] = providers
        oc_mcp = oc_obj.get("mcp") if isinstance(oc_obj.get("mcp"), dict) else {}
        for srv_name, srv_cfg in mcp_servers.items():
            oc_mcp[srv_name] = {
                "type": "local",
                "command": [srv_cfg["command"], *srv_cfg["args"]],
                "environment": srv_cfg["env"],
                "enabled": True,
            }
        oc_obj["mcp"] = oc_mcp
        oc_obj["eigen_recipe"] = {
            "id": recipe.id,
            "semver": recipe.semver,
            "recipe_sha256": sha,
            "control_policy": asdict(recipe.control_policy),
            "muxd_url": muxd_url,
            "hooks": [asdict(h) for h in recipe.hooks],
        }
        _write_json(oc_path, oc_obj, written)
        _emit_skills(recipe, out / ".opencode" / "skills", sha, written)

    elif target == "bwrap-local":
        runner_cfg_path = out / "bwrap_runner.json"
        payload = {
            "api_version": recipe.api_version,
            "recipe_id": recipe.id,
            "semver": recipe.semver,
            "recipe_sha256": sha,
            "domain": recipe.domain,
            "control_policy": asdict(recipe.control_policy),
            "compaction": asdict(recipe.compaction),
            "wire_url": wire_url,
            "muxd_event_url": f"{muxd_url.rstrip('/')}/v1/event",
            "mcp_shim": mcp_shim,
            "mcp_servers": mcp_servers,
            "model_routing": [asdict(r) for r in recipe.model_routing],
            "hooks": [asdict(h) for h in recipe.hooks],
            "skills": [sk.name for sk in sorted(recipe.skills, key=lambda s: s.name)],
        }
        _write_json(runner_cfg_path, payload, written)
        _emit_skills(recipe, out / "skills", sha, written)

    return CompileResult(
        target=target,
        recipe_id=recipe.id,
        recipe_sha256=sha,
        out_dir=str(out),
        written_files=written,
        warnings=warnings,
        refused_hooks=refused_hooks,
    )

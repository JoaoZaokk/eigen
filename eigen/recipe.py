"""Canonical recipe.yaml / JSON IR (cortex.recipe/v1), deterministic SHA-256, and sandboxed validator."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .sandbox import BwrapUnavailableError, SandboxConfig, SandboxError, run_sandboxed
from .verify import screen_lesson

RECIPE_API_VERSION = "cortex.recipe/v1"
VALID_SCAFFOLD_LEVELS = frozenset({"L3", "L2", "L1", "L0"})
VALID_COMPACTION_STRATEGIES = frozenset({"extractive", "summary", "none"})
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass
class ControlPolicy:
    max_turns: int = 30
    max_no_action_turns: int = 3
    scaffold_level: str = "L2"
    timeout_s: float = 60.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ControlPolicy":
        d = data or {}
        return cls(
            max_turns=int(d.get("max_turns", 30)),
            max_no_action_turns=int(d.get("max_no_action_turns", 3)),
            scaffold_level=str(d.get("scaffold_level", "L2")),
            timeout_s=float(d.get("timeout_s", 60.0)),
        )


@dataclass
class ToolSpec:
    name: str
    kind: str = "mcp"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    enabled: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolSpec":
        return cls(
            name=str(data.get("name") or ""),
            kind=str(data.get("kind") or "mcp"),
            command=str(data["command"]) if data.get("command") is not None else None,
            args=[str(a) for a in (data.get("args") or [])],
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class CompactionConfig:
    strategy: str = "extractive"
    trigger_tokens: int = 120_000
    preserve_recent_turns: int = 6

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "CompactionConfig":
        d = data or {}
        return cls(
            strategy=str(d.get("strategy", "extractive")),
            trigger_tokens=int(d.get("trigger_tokens", 120_000)),
            preserve_recent_turns=int(d.get("preserve_recent_turns", 6)),
        )


@dataclass
class ModelRoute:
    role: str
    provider: str
    model: str
    wire_url: str = "http://127.0.0.1:8789"
    reasoning_effort: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelRoute":
        return cls(
            role=str(data.get("role") or "primary"),
            provider=str(data.get("provider") or ""),
            model=str(data.get("model") or ""),
            wire_url=str(data.get("wire_url") or "http://127.0.0.1:8789"),
            reasoning_effort=str(data["reasoning_effort"]) if data.get("reasoning_effort") is not None else None,
        )


@dataclass
class SkillSpec:
    name: str
    description: str
    instructions: str
    contract_test: str | list[str] = ""
    applies_to: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillSpec":
        ct = data.get("contract_test")
        if isinstance(ct, list):
            parsed_ct: str | list[str] = [str(x) for x in ct]
        else:
            parsed_ct = str(ct or "")
        return cls(
            name=str(data.get("name") or ""),
            description=str(data.get("description") or ""),
            instructions=str(data.get("instructions") or ""),
            contract_test=parsed_ct,
            applies_to=[str(x) for x in (data.get("applies_to") or [])],
        )


@dataclass
class HookSpec:
    event: str
    command: str
    matcher: str | None = None
    timeout_s: float = 10.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HookSpec":
        return cls(
            event=str(data.get("event") or ""),
            command=str(data.get("command") or ""),
            matcher=str(data["matcher"]) if data.get("matcher") is not None else None,
            timeout_s=float(data.get("timeout_s", 10.0)),
        )


@dataclass
class Recipe:
    id: str
    api_version: str = RECIPE_API_VERSION
    semver: str = "0.1.0"
    domain: str = "general"
    parent_sha256: str | None = None
    instructions: str = ""
    control_policy: ControlPolicy = field(default_factory=ControlPolicy)
    tools: list[ToolSpec] = field(default_factory=list)
    compaction: CompactionConfig = field(default_factory=CompactionConfig)
    model_routing: list[ModelRoute] = field(default_factory=list)
    skills: list[SkillSpec] = field(default_factory=list)
    hooks: list[HookSpec] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Recipe":
        if not isinstance(data, dict):
            raise ValueError("Recipe document must be a mapping/object.")
        return cls(
            api_version=str(data.get("api_version") or ""),
            id=str(data.get("id") or ""),
            semver=str(data.get("semver") or "0.1.0"),
            domain=str(data.get("domain") or "general"),
            parent_sha256=str(data["parent_sha256"]) if data.get("parent_sha256") else None,
            instructions=str(data.get("instructions") or ""),
            control_policy=ControlPolicy.from_dict(data.get("control_policy")),
            tools=[ToolSpec.from_dict(t) for t in (data.get("tools") or [])],
            compaction=CompactionConfig.from_dict(data.get("compaction")),
            model_routing=[ModelRoute.from_dict(r) for r in (data.get("model_routing") or [])],
            skills=[SkillSpec.from_dict(s) for s in (data.get("skills") or [])],
            hooks=[HookSpec.from_dict(h) for h in (data.get("hooks") or [])],
            metadata=dict(data.get("metadata") or {}),
        )

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return deterministically ordered canonical dictionary for hashing & serialization."""
        return {
            "api_version": self.api_version,
            "id": self.id,
            "semver": self.semver,
            "domain": self.domain,
            "parent_sha256": self.parent_sha256,
            "instructions": self.instructions.strip(),
            "control_policy": asdict(self.control_policy),
            "tools": [asdict(t) for t in sorted(self.tools, key=lambda x: (x.name, x.kind))],
            "compaction": asdict(self.compaction),
            "model_routing": [
                asdict(r) for r in sorted(self.model_routing, key=lambda x: (x.role, x.provider, x.model))
            ],
            "skills": [asdict(s) for s in sorted(self.skills, key=lambda x: x.name)],
            "hooks": [asdict(h) for h in self.hooks],
            "metadata": self.metadata,
        }


@dataclass
class RecipeValidationResult:
    ok: bool
    recipe_sha256: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    skill_test_results: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_recipe_text(text: str) -> Recipe:
    """Parse YAML or JSON recipe text into a canonical Recipe object."""
    raw = text.strip()
    if not raw:
        raise ValueError("Recipe content is empty.")
    data: Any
    try:
        try:
            import yaml  # type: ignore[import-untyped]

            data = yaml.safe_load(raw)
        except ImportError:
            data = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Failed to parse recipe YAML/JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Parsed recipe must be a YAML/JSON object.")
    return Recipe.from_dict(data)


def load_recipe(path: Path) -> Recipe:
    """Load a recipe.yaml or recipe.json file from disk."""
    return parse_recipe_text(path.read_text(encoding="utf-8"))


def recipe_sha256(recipe: Recipe | dict[str, Any]) -> str:
    """Compute deterministic canonical SHA-256 over normalized Recipe IR."""
    rec = recipe if isinstance(recipe, Recipe) else Recipe.from_dict(recipe)
    canonical_json = json.dumps(
        rec.to_canonical_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _check_skill_contract_test(
    skill: SkillSpec,
    workspace: Path,
    base_cfg: SandboxConfig | None,
) -> tuple[bool, dict[str, Any], str | None]:
    ct = skill.contract_test
    cmd = ["/bin/sh", "-c", ct] if isinstance(ct, str) else list(ct)
    cfg = base_cfg or SandboxConfig(workspace=workspace, timeout_s=15.0)
    try:
        res = run_sandboxed(cmd, cfg)
    except (BwrapUnavailableError, SandboxError) as exc:
        return False, {"error": str(exc), "returncode": 126, "timed_out": False}, f"sandbox error: {exc}"
    info = {
        "command": cmd,
        "returncode": res.returncode,
        "timed_out": res.timed_out,
        "elapsed_ms": res.elapsed_ms,
        "stdout": res.stdout[:500],
        "stderr": res.stderr[:500],
    }
    if res.timed_out or res.returncode != 0:
        return False, info, f"skill '{skill.name}' contract_test failed (rc={res.returncode}, timed_out={res.timed_out})"
    return True, info, None


def validate_recipe(
    recipe: Recipe,
    *,
    workspace: Path | None = None,
    run_contract_tests: bool = True,
    sandbox_config: SandboxConfig | None = None,
) -> RecipeValidationResult:
    """Validate Recipe schema, screen_lesson safety, and mandatory sandboxed skill contract_tests."""
    errors: list[str] = []
    warnings: list[str] = []
    skill_results: dict[str, dict[str, Any]] = {}
    sha = recipe_sha256(recipe)

    if recipe.api_version != RECIPE_API_VERSION:
        errors.append(f"api_version must be {RECIPE_API_VERSION!r}, got {recipe.api_version!r}")
    if not recipe.id or not _SLUG_RE.match(recipe.id):
        errors.append(f"id must be a lowercase slug (1-64 chars), got {recipe.id!r}")
    if not _SEMVER_RE.match(recipe.semver):
        errors.append(f"semver must be valid SemVer (X.Y.Z), got {recipe.semver!r}")

    cp = recipe.control_policy
    if cp.max_turns < 1:
        errors.append(f"control_policy.max_turns must be >= 1, got {cp.max_turns}")
    if cp.max_no_action_turns < 1:
        errors.append(f"control_policy.max_no_action_turns must be >= 1, got {cp.max_no_action_turns}")
    if cp.scaffold_level not in VALID_SCAFFOLD_LEVELS:
        errors.append(f"control_policy.scaffold_level must be one of {sorted(VALID_SCAFFOLD_LEVELS)}, got {cp.scaffold_level!r}")
    if cp.timeout_s <= 0:
        errors.append(f"control_policy.timeout_s must be > 0, got {cp.timeout_s}")

    comp = recipe.compaction
    if comp.strategy not in VALID_COMPACTION_STRATEGIES:
        errors.append(f"compaction.strategy must be one of {sorted(VALID_COMPACTION_STRATEGIES)}, got {comp.strategy!r}")
    if comp.trigger_tokens <= 0:
        errors.append(f"compaction.trigger_tokens must be > 0, got {comp.trigger_tokens}")
    if comp.preserve_recent_turns < 0:
        errors.append(f"compaction.preserve_recent_turns must be >= 0, got {comp.preserve_recent_turns}")

    if recipe.instructions.strip():
        scr = screen_lesson(recipe.instructions)
        if not scr.ok:
            errors.append(f"recipe.instructions failed screen_lesson: {', '.join(scr.reasons)}")

    seen_tools: set[str] = set()
    for t in recipe.tools:
        if not t.name.strip():
            errors.append("tool.name must be non-empty")
        elif t.name in seen_tools:
            errors.append(f"duplicate tool name: {t.name!r}")
        seen_tools.add(t.name)

    for r in recipe.model_routing:
        if not r.provider.strip() or not r.model.strip():
            errors.append(f"model_routing role={r.role!r} requires non-empty provider and model")

    for h in recipe.hooks:
        if not h.event.strip() or not h.command.strip():
            errors.append(f"hook requires non-empty event and command: {h!r}")

    seen_skills: set[str] = set()
    runnable_skills: list[SkillSpec] = []
    for sk in recipe.skills:
        if not sk.name or not _SLUG_RE.match(sk.name):
            errors.append(f"skill.name must be a lowercase slug, got {sk.name!r}")
            continue
        if sk.name in seen_skills:
            errors.append(f"duplicate skill name: {sk.name!r}")
            continue
        seen_skills.add(sk.name)

        for field_name, content in (("description", sk.description), ("instructions", sk.instructions)):
            scr = screen_lesson(content)
            if not scr.ok:
                errors.append(f"skill '{sk.name}' {field_name} failed screen_lesson: {', '.join(scr.reasons)}")

        ct_empty = (isinstance(sk.contract_test, str) and not sk.contract_test.strip()) or (
            isinstance(sk.contract_test, list) and not sk.contract_test
        )
        if ct_empty:
            errors.append(f"skill '{sk.name}' missing mandatory contract_test")
        else:
            runnable_skills.append(sk)

    if run_contract_tests and runnable_skills:
        if workspace is not None:
            ws = workspace.resolve()
            for sk in runnable_skills:
                ok_ct, info, err = _check_skill_contract_test(sk, ws, sandbox_config)
                skill_results[sk.name] = info
                if not ok_ct and err:
                    errors.append(err)
        else:
            with tempfile.TemporaryDirectory(prefix="eigen_recipe_ct_") as td:
                ws = Path(td)
                for sk in runnable_skills:
                    ok_ct, info, err = _check_skill_contract_test(sk, ws, sandbox_config)
                    skill_results[sk.name] = info
                    if not ok_ct and err:
                        errors.append(err)

    return RecipeValidationResult(
        ok=not errors,
        recipe_sha256=sha,
        errors=errors,
        warnings=warnings,
        skill_test_results=skill_results,
    )

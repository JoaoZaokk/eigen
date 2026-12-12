"""Standalone SQLite WAL control store for the Eigen exoskeleton (Beta).

Stores CanonicalTraceEvent v2 traces, content-addressed recipes, isolated
<OBJETIVO> runs, and contextual Thompson/UCB bandit arms without external
dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sqlite3
import uuid
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_EVENT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{6,120}$")
_SECRET_PATTERNS = (
    re.compile(r"\bctx_[0-9a-f]{8}_[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-|or-v1-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{24,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._~+/=-]{16,}"),
)

_SCHEMA_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE NOT NULL,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    silo TEXT NOT NULL DEFAULT 'default',
    node_id TEXT NOT NULL DEFAULT 'local',
    harness TEXT NOT NULL DEFAULT 'unknown',
    cwd TEXT NOT NULL DEFAULT '',
    project TEXT NOT NULL DEFAULT '',
    seq INTEGER,
    model TEXT,
    effort TEXT,
    system_subtype TEXT,
    thinking TEXT,
    prompt_text TEXT,
    assistant_text TEXT,
    tool_name TEXT,
    tool_input TEXT,
    tool_output TEXT,
    is_error INTEGER NOT NULL DEFAULT 0,
    raw_payload TEXT,
    raw_zlib BLOB,
    ts TEXT NOT NULL,
    epoch_ms INTEGER NOT NULL,
    schema_version INTEGER NOT NULL DEFAULT 2,
    provider TEXT,
    objetivo_id TEXT,
    step_idx INTEGER,
    recipe_sha256 TEXT,
    scaffold_level TEXT,
    turn_kind TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_creation_tokens INTEGER,
    reasoning_tokens INTEGER,
    latency_ms INTEGER,
    trace_class TEXT
);
CREATE INDEX IF NOT EXISTS idx_trace_session ON trace_events(session_id, epoch_ms);
CREATE INDEX IF NOT EXISTS idx_trace_objetivo ON trace_events(objetivo_id, step_idx);

CREATE TABLE IF NOT EXISTS recipes (
    recipe_sha256 TEXT PRIMARY KEY,
    id TEXT NOT NULL,
    semver TEXT NOT NULL DEFAULT '0.1.0',
    parent_sha256 TEXT,
    domain TEXT NOT NULL DEFAULT 'default',
    yaml_text TEXT NOT NULL,
    contract_tests_passed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS objetivo_runs (
    run_id TEXT PRIMARY KEY,
    objetivo_id TEXT NOT NULL,
    step_idx INTEGER NOT NULL DEFAULT 0,
    recipe_sha256 TEXT,
    harness TEXT NOT NULL DEFAULT 'unknown',
    provider TEXT,
    model TEXT,
    scaffold_level TEXT,
    oracle_cmd TEXT,
    oracle_verdict TEXT,
    exit_code INTEGER,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    no_action_turns INTEGER NOT NULL DEFAULT 0,
    total_turns INTEGER NOT NULL DEFAULT 0,
    wall_ms INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    trace_class TEXT,
    git_diff_sha256 TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obj_runs_obj ON objetivo_runs(objetivo_id, step_idx);

CREATE TABLE IF NOT EXISTS bandit_arms (
    arm_key TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    harness TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    recipe_sha256 TEXT NOT NULL DEFAULT '',
    alpha REAL NOT NULL DEFAULT 1.0,
    beta REAL NOT NULL DEFAULT 1.0,
    mean_tokens_eff REAL NOT NULL DEFAULT 0.0,
    mean_no_action_ratio REAL NOT NULL DEFAULT 0.0,
    within_harness_z_sum REAL NOT NULL DEFAULT 0.0,
    n_runs INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bandit_lookup ON bandit_arms(domain, harness);
"""


class ControlError(ValueError):
    """Raised on invalid control-plane arguments."""


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def scrub_secrets(text: str | None) -> str:
    if not text:
        return ""
    out = str(text)
    for idx, pat in enumerate(_SECRET_PATTERNS):
        out = pat.sub(r"\1<REDACTED_SECRET>" if idx == len(_SECRET_PATTERNS) - 1 else "<REDACTED_SECRET>", out)
    return out


def _coerce_opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) else None
    if isinstance(val, str) and val.strip():
        try:
            return int(float(val.strip()))
        except ValueError:
            return None
    return None


def _coerce_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def _coerce_schema_version(val: Any, *, has_v2_fields: bool) -> int:
    default_v = 2 if has_v2_fields else 1
    if val is None or isinstance(val, bool):
        return default_v
    if isinstance(val, int):
        return val if val >= 1 else default_v
    if isinstance(val, str):
        s = val.strip().lower().removeprefix("canonical-").removeprefix("v")
        try:
            iv = int(float(s))
            if iv >= 1:
                return iv
        except ValueError:
            pass
    return default_v


def clean_event_id(event_id: Any) -> str | None:
    if not isinstance(event_id, str):
        return None
    eid = event_id.strip()
    return eid if _EVENT_ID_RE.match(eid) else None


def _ts_and_epoch(ts: str | None) -> tuple[str, int]:
    now = datetime.now(timezone.utc)
    if isinstance(ts, str) and ts.strip():
        try:
            dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
            if dt.timestamp() <= now.timestamp() + 300:
                return dt.isoformat(timespec="seconds"), int(dt.timestamp() * 1000)
        except (ValueError, OverflowError, OSError):
            pass
    return now.isoformat(timespec="seconds"), int(now.timestamp() * 1000)


def connect_control(db_path: Path | str) -> sqlite3.Connection:
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=15.0)
    con.row_factory = sqlite3.Row
    con.executescript(_SCHEMA_DDL)
    return con


def record_trace_event(
    con: sqlite3.Connection,
    *,
    session_id: str,
    event_type: str,
    silo: str = "default",
    node_id: str = "local",
    harness: str = "unknown",
    cwd: str = "",
    project: str | None = None,
    seq: int | None = None,
    model: str | None = None,
    effort: str | None = None,
    system_subtype: str | None = None,
    thinking: str | None = None,
    prompt_text: str | None = None,
    assistant_text: str | None = None,
    tool_name: str | None = None,
    tool_input: Any = None,
    tool_output: Any = None,
    is_error: bool = False,
    raw_payload: Any = None,
    ts: str | None = None,
    event_id: str | None = None,
    schema_version: int | str | None = None,
    provider: str | None = None,
    objetivo_id: str | None = None,
    step_idx: int | None = None,
    recipe_sha256: str | None = None,
    scaffold_level: str | None = None,
    turn_kind: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cache_read_tokens: int | None = None,
    cache_creation_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    latency_ms: int | None = None,
    trace_class: str | None = None,
) -> dict[str, Any]:
    sid = (session_id or "").strip()
    if not sid:
        raise ControlError("session_id is required")
    etype = (event_type or "").strip()
    if not etype:
        raise ControlError("event_type is required")

    def _s(v: Any) -> str | None:
        if v is None:
            return None
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)

    ts_iso, epoch_ms = _ts_and_epoch(ts)
    raw_s = scrub_secrets(_s(raw_payload)) if raw_payload is not None else None
    raw_z = zlib.compress(raw_s.encode("utf-8", "replace")) if raw_s is not None else None
    eid = clean_event_id(event_id)
    if not eid:
        basis = f"{sid}|{etype}|{ts_iso}|{hashlib.sha256((raw_s or '').encode()).hexdigest()}"
        eid = "evt_" + hashlib.sha256(basis.encode()).hexdigest()[:40]

    v2 = (
        provider, objetivo_id, step_idx, recipe_sha256, scaffold_level,
        turn_kind, input_tokens, output_tokens, cache_read_tokens,
        cache_creation_tokens, reasoning_tokens, latency_ms, trace_class,
    )
    sv = _coerce_schema_version(schema_version, has_v2_fields=any(x is not None for x in v2))

    exists = con.execute("SELECT 1 FROM trace_events WHERE event_id=?", (eid,)).fetchone()
    inserted = exists is None
    if inserted:
        con.execute(
            """INSERT INTO trace_events(
                event_id, session_id, event_type, silo, node_id, harness, cwd, project,
                seq, model, effort, system_subtype, thinking, prompt_text, assistant_text,
                tool_name, tool_input, tool_output, is_error, raw_payload, raw_zlib, ts, epoch_ms,
                schema_version, provider, objetivo_id, step_idx, recipe_sha256, scaffold_level,
                turn_kind, input_tokens, output_tokens, cache_read_tokens,
                cache_creation_tokens, reasoning_tokens, latency_ms, trace_class
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                eid, sid, etype, (silo or "default").strip(), (node_id or "local").strip(),
                (harness or "unknown").strip().lower(), str(cwd or ""),
                str(project or Path(cwd).name if cwd else ""),
                _coerce_opt_int(seq), _s(model), _s(effort), _s(system_subtype),
                scrub_secrets(_s(thinking)) if thinking else None,
                scrub_secrets(_s(prompt_text)) if prompt_text else None,
                scrub_secrets(_s(assistant_text)) if assistant_text else None,
                _s(tool_name),
                scrub_secrets(_s(tool_input)) if tool_input is not None else None,
                scrub_secrets(_s(tool_output)) if tool_output is not None else None,
                1 if is_error else 0, raw_s, raw_z, ts_iso, epoch_ms, sv,
                _coerce_opt_str(provider), _coerce_opt_str(objetivo_id),
                _coerce_opt_int(step_idx), _coerce_opt_str(recipe_sha256),
                _coerce_opt_str(scaffold_level), _coerce_opt_str(turn_kind),
                _coerce_opt_int(input_tokens), _coerce_opt_int(output_tokens),
                _coerce_opt_int(cache_read_tokens), _coerce_opt_int(cache_creation_tokens),
                _coerce_opt_int(reasoning_tokens), _coerce_opt_int(latency_ms),
                _coerce_opt_str(trace_class),
            ),
        )
        con.commit()
    row = dict(con.execute("SELECT * FROM trace_events WHERE event_id=?", (eid,)).fetchone())
    row["inserted"] = inserted
    return row


def _row_to_recipe(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "recipe_sha256": row["recipe_sha256"],
        "id": row["id"],
        "semver": row["semver"],
        "parent_sha256": row["parent_sha256"],
        "domain": row["domain"],
        "yaml_text": row["yaml_text"],
        "contract_tests_passed": bool(row["contract_tests_passed"]),
        "created_at": row["created_at"],
    }


def register_recipe(
    con: sqlite3.Connection,
    *,
    id: str,
    yaml_text: str,
    semver: str = "0.1.0",
    domain: str = "default",
    parent_sha256: str | None = None,
    contract_tests_passed: bool | int = False,
    recipe_sha256: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    rec_id = (id or "").strip()
    if not rec_id or not str(yaml_text or "").strip():
        raise ControlError("id and yaml_text are required")
    clean_yaml = scrub_secrets(str(yaml_text))
    sha = _coerce_opt_str(recipe_sha256) or hashlib.sha256(clean_yaml.encode("utf-8")).hexdigest()
    now = _coerce_opt_str(created_at) or _iso_now()
    exists = con.execute("SELECT 1 FROM recipes WHERE recipe_sha256=?", (sha,)).fetchone()
    con.execute(
        """INSERT INTO recipes(recipe_sha256, id, semver, parent_sha256, domain, yaml_text, contract_tests_passed, created_at)
           VALUES(?,?,?,?,?,?,?,?)
           ON CONFLICT(recipe_sha256) DO UPDATE SET
             contract_tests_passed=MAX(recipes.contract_tests_passed, excluded.contract_tests_passed)""",
        (sha, rec_id, _coerce_opt_str(semver) or "0.1.0", _coerce_opt_str(parent_sha256),
         (_coerce_opt_str(domain) or "default").lower(), clean_yaml, 1 if contract_tests_passed else 0, now),
    )
    con.commit()
    out = _row_to_recipe(con.execute("SELECT * FROM recipes WHERE recipe_sha256=?", (sha,)).fetchone())
    out["inserted"] = exists is None
    return out


def get_recipe(con: sqlite3.Connection, recipe_sha256: str) -> dict[str, Any] | None:
    sha = _coerce_opt_str(recipe_sha256)
    if not sha:
        return None
    row = con.execute("SELECT * FROM recipes WHERE recipe_sha256=?", (sha,)).fetchone()
    return _row_to_recipe(row) if row is not None else None


def record_objetivo_run(
    con: sqlite3.Connection,
    *,
    objetivo_id: str,
    step_idx: int = 0,
    run_id: str | None = None,
    recipe_sha256: str | None = None,
    harness: str = "unknown",
    provider: str | None = None,
    model: str | None = None,
    scaffold_level: str | None = None,
    oracle_cmd: str | None = None,
    oracle_verdict: str | None = None,
    exit_code: int | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    no_action_turns: int = 0,
    total_turns: int = 0,
    wall_ms: int = 0,
    cost_usd: float = 0.0,
    trace_class: str | None = None,
    git_diff_sha256: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    obj_id = _coerce_opt_str(objetivo_id)
    if not obj_id:
        raise ControlError("objetivo_id is required")
    rid = _coerce_opt_str(run_id) or f"run_{uuid.uuid4().hex[:20]}"
    now = _coerce_opt_str(created_at) or _iso_now()
    exists = con.execute("SELECT 1 FROM objetivo_runs WHERE run_id=?", (rid,)).fetchone()
    if exists is None:
        con.execute(
            """INSERT INTO objetivo_runs(
                run_id, objetivo_id, step_idx, recipe_sha256, harness, provider, model,
                scaffold_level, oracle_cmd, oracle_verdict, exit_code, input_tokens,
                output_tokens, cache_read_tokens, no_action_turns, total_turns,
                wall_ms, cost_usd, trace_class, git_diff_sha256, created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rid, obj_id, _coerce_opt_int(step_idx) or 0, _coerce_opt_str(recipe_sha256),
                (_coerce_opt_str(harness) or "unknown").lower(),
                (_coerce_opt_str(provider) or "").lower() or None,
                _coerce_opt_str(model), _coerce_opt_str(scaffold_level),
                scrub_secrets(oracle_cmd) if oracle_cmd else None,
                _coerce_opt_str(oracle_verdict), _coerce_opt_int(exit_code),
                max(0, _coerce_opt_int(input_tokens) or 0),
                max(0, _coerce_opt_int(output_tokens) or 0),
                max(0, _coerce_opt_int(cache_read_tokens) or 0),
                max(0, _coerce_opt_int(no_action_turns) or 0),
                max(0, _coerce_opt_int(total_turns) or 0),
                max(0, _coerce_opt_int(wall_ms) or 0),
                float(cost_usd or 0.0), _coerce_opt_str(trace_class),
                _coerce_opt_str(git_diff_sha256), now,
            ),
        )
        con.commit()
    out = dict(con.execute("SELECT * FROM objetivo_runs WHERE run_id=?", (rid,)).fetchone())
    out["inserted"] = exists is None
    return out


def list_objetivo_runs(
    con: sqlite3.Connection,
    *,
    objetivo_id: str | None = None,
    step_idx: int | None = None,
    harness: str | None = None,
    model: str | None = None,
    recipe_sha256: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    k = max(1, min(int(limit or 100), 1000))
    where, args = ["1=1"], []
    if objetivo_id:
        where.append("objetivo_id = ?")
        args.append(objetivo_id.strip())
    if step_idx is not None:
        where.append("step_idx = ?")
        args.append(int(step_idx))
    if harness:
        where.append("LOWER(COALESCE(harness, '')) = ?")
        args.append(harness.strip().lower())
    if model:
        where.append("model = ?")
        args.append(model.strip())
    if recipe_sha256:
        where.append("recipe_sha256 = ?")
        args.append(recipe_sha256.strip())
    rows = con.execute(
        f"SELECT * FROM objetivo_runs WHERE {' AND '.join(where)} ORDER BY created_at DESC, run_id ASC LIMIT ?",
        [*args, k],
    ).fetchall()
    return [dict(r) for r in rows]


def bandit_arm_key(*, domain: str, harness: str, provider: str, model: str, recipe_sha256: str = "") -> str:
    return "|".join((
        (domain or "default").strip().lower(),
        (harness or "unknown").strip().lower(),
        (provider or "unknown").strip().lower(),
        (model or "unknown").strip(),
        (recipe_sha256 or "").strip(),
    ))


def _bandit_composite_score(reward_rate: float, tokens_eff: float, no_action_ratio: float) -> float:
    r = max(0.0, min(1.0, float(reward_rate)))
    v = max(0.0, float(tokens_eff))
    te = v if v <= 1.0 else (v / (1.0 + v))
    nar = max(0.0, min(1.0, float(no_action_ratio)))
    return 0.70 * r + 0.15 * te + 0.15 * (1.0 - nar)


def _row_to_bandit_arm(row: sqlite3.Row) -> dict[str, Any]:
    alpha = float(row["alpha"] if row["alpha"] is not None else 1.0)
    beta = float(row["beta"] if row["beta"] is not None else 1.0)
    n_runs = int(row["n_runs"] or 0)
    z_sum = float(row["within_harness_z_sum"] or 0.0)
    return {
        "arm_key": row["arm_key"],
        "domain": row["domain"],
        "harness": row["harness"],
        "provider": row["provider"],
        "model": row["model"],
        "recipe_sha256": row["recipe_sha256"],
        "alpha": alpha,
        "beta": beta,
        "mean_tokens_eff": float(row["mean_tokens_eff"] or 0.0),
        "mean_no_action_ratio": float(row["mean_no_action_ratio"] or 0.0),
        "within_harness_z_sum": z_sum,
        "mean_within_harness_z": (z_sum / n_runs) if n_runs > 0 else 0.0,
        "mean_reward": alpha / max(1e-9, alpha + beta),
        "n_runs": n_runs,
        "updated_at": row["updated_at"],
    }


def update_bandit_arm(
    con: sqlite3.Connection,
    *,
    domain: str,
    harness: str,
    provider: str,
    model: str,
    recipe_sha256: str = "",
    arm_key: str | None = None,
    success: bool | None = None,
    reward: float | None = None,
    tokens_eff: float | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cache_read_tokens: int | None = None,
    no_action_ratio: float | None = None,
    no_action_turns: int | None = None,
    total_turns: int | None = None,
    within_harness_z: float | None = None,
) -> dict[str, Any]:
    domain_s = (_coerce_opt_str(domain) or "default").lower()
    harness_s = (_coerce_opt_str(harness) or "unknown").lower()
    provider_s = (_coerce_opt_str(provider) or "unknown").lower()
    model_s = _coerce_opt_str(model) or "unknown"
    recipe_s = _coerce_opt_str(recipe_sha256) or ""
    key = _coerce_opt_str(arm_key) or bandit_arm_key(
        domain=domain_s, harness=harness_s, provider=provider_s, model=model_s, recipe_sha256=recipe_s
    )
    if reward is not None:
        r_val = max(0.0, min(1.0, float(reward)))
    elif success is not None:
        r_val = 1.0 if bool(success) else 0.0
    else:
        raise ControlError("Provide success or reward")

    if tokens_eff is not None:
        t_eff = max(0.0, float(tokens_eff))
    elif any(x is not None for x in (input_tokens, output_tokens, cache_read_tokens)):
        inp = max(0, _coerce_opt_int(input_tokens) or 0)
        out = max(0, _coerce_opt_int(output_tokens) or 0)
        cache_r = max(0, min(inp, _coerce_opt_int(cache_read_tokens) or 0))
        t_eff = 1.0 / (1.0 + ((inp - cache_r) + 0.1 * cache_r + out) / 10_000.0)
    else:
        t_eff = 0.0

    if no_action_ratio is not None:
        nar = max(0.0, min(1.0, float(no_action_ratio)))
    elif total_turns and int(total_turns) > 0:
        nar = max(0.0, min(1.0, float(max(0, _coerce_opt_int(no_action_turns) or 0)) / float(total_turns)))
    else:
        nar = 0.0

    obs_score = _bandit_composite_score(r_val, t_eff, nar)
    if within_harness_z is not None:
        z_val = max(-5.0, min(5.0, float(within_harness_z)))
    else:
        peers = con.execute(
            "SELECT alpha, beta, mean_tokens_eff, mean_no_action_ratio, n_runs FROM bandit_arms WHERE domain=? AND harness=? AND n_runs > 0",
            (domain_s, harness_s),
        ).fetchall()
        if peers:
            scores, tw = [], 0
            for pr in peers:
                pn = max(1, int(pr["n_runs"] or 1))
                pa, pb = float(pr["alpha"] or 1.0), float(pr["beta"] or 1.0)
                den = (pa - 1.0) + (pb - 1.0)
                prate = max(0.0, min(1.0, (pa - 1.0) / den)) if den > 1e-9 else pa / max(1e-9, pa + pb)
                scores.append((pn, _bandit_composite_score(prate, float(pr["mean_tokens_eff"] or 0.0), float(pr["mean_no_action_ratio"] or 0.0))))
                tw += pn
            mu = sum(w * s for w, s in scores) / max(1, tw)
            sigma = max(math.sqrt(sum(w * (s - mu) ** 2 for w, s in scores) / max(1, tw)), 0.10)
            z_val = max(-3.0, min(3.0, (obs_score - mu) / sigma))
        else:
            z_val = max(-3.0, min(3.0, (obs_score - 0.5) / 0.25))

    cur = con.execute("SELECT * FROM bandit_arms WHERE arm_key=?", (key,)).fetchone()
    old_n = max(0, int(cur["n_runs"] or 0)) if cur else 0
    new_n = old_n + 1
    new_alpha = (float(cur["alpha"]) if cur else 1.0) + r_val
    new_beta = (float(cur["beta"]) if cur else 1.0) + (1.0 - r_val)
    new_te = (((float(cur["mean_tokens_eff"]) if cur else 0.0) * old_n) + t_eff) / new_n
    new_nar = (((float(cur["mean_no_action_ratio"]) if cur else 0.0) * old_n) + nar) / new_n
    new_z = (float(cur["within_harness_z_sum"]) if cur else 0.0) + z_val
    now = _iso_now()
    con.execute(
        """INSERT INTO bandit_arms(
            arm_key, domain, harness, provider, model, recipe_sha256,
            alpha, beta, mean_tokens_eff, mean_no_action_ratio, within_harness_z_sum, n_runs, updated_at
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(arm_key) DO UPDATE SET
            domain=excluded.domain, harness=excluded.harness, provider=excluded.provider,
            model=excluded.model, recipe_sha256=excluded.recipe_sha256,
            alpha=excluded.alpha, beta=excluded.beta, mean_tokens_eff=excluded.mean_tokens_eff,
            mean_no_action_ratio=excluded.mean_no_action_ratio,
            within_harness_z_sum=excluded.within_harness_z_sum, n_runs=excluded.n_runs, updated_at=excluded.updated_at""",
        (key, domain_s, harness_s, provider_s, model_s, recipe_s, new_alpha, new_beta, new_te, new_nar, new_z, new_n, now),
    )
    con.commit()
    out = _row_to_bandit_arm(con.execute("SELECT * FROM bandit_arms WHERE arm_key=?", (key,)).fetchone())
    out["last_reward"] = r_val
    out["last_z"] = z_val
    return out


def list_bandit_arms(
    con: sqlite3.Connection,
    *,
    domain: str | None = None,
    harness: str | None = None,
    provider: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    k = max(1, min(int(limit or 100), 1000))
    where, args = ["1=1"], []
    if domain:
        where.append("LOWER(COALESCE(domain, '')) = ?")
        args.append(domain.strip().lower())
    if harness:
        where.append("LOWER(COALESCE(harness, '')) = ?")
        args.append(harness.strip().lower())
    if provider:
        where.append("LOWER(COALESCE(provider, '')) = ?")
        args.append(provider.strip().lower())
    rows = con.execute(
        f"SELECT * FROM bandit_arms WHERE {' AND '.join(where)} ORDER BY updated_at DESC, arm_key ASC LIMIT ?",
        [*args, k],
    ).fetchall()
    return [_row_to_bandit_arm(r) for r in rows]


def select_bandit_arm(
    con: sqlite3.Connection,
    *,
    domain: str | None = None,
    harness: str | None = None,
    provider: str | None = None,
    strategy: str = "thompson",
    exploration_c: float = 1.4142135623730951,
    z_weight: float = 0.15,
    no_action_penalty: float = 0.10,
    seed: int | None = None,
) -> dict[str, Any] | None:
    strat = (strategy or "thompson").strip().lower()
    if strat not in ("thompson", "ucb"):
        raise ControlError(f"invalid bandit strategy: {strategy!r}")
    rows = list_bandit_arms(con, domain=domain, harness=harness, provider=provider, limit=1000)
    if not rows:
        return None
    rows.sort(key=lambda r: r["arm_key"])
    rng = random.Random(seed) if seed is not None else random
    total_n = sum(max(0, int(r["n_runs"])) for r in rows)
    best, best_score = None, -float("inf")
    for arm in rows:
        a, b, n = max(1e-6, arm["alpha"]), max(1e-6, arm["beta"]), arm["n_runs"]
        z_bonus = float(z_weight) * math.tanh(arm["mean_within_harness_z"] / 2.0)
        nar_pen = float(no_action_penalty) * max(0.0, min(1.0, arm["mean_no_action_ratio"]))
        if strat == "thompson":
            score = rng.betavariate(a, b) + z_bonus - nar_pen
        else:
            ucb_bonus = float(exploration_c) * math.sqrt(math.log(max(total_n, 1) + (2.0 if n <= 0 else 1.0)) / (0.1 if n <= 0 else float(n)))
            score = (a / (a + b)) + ucb_bonus + z_bonus - nar_pen
        if score > best_score:
            best_score = score
            best = dict(arm, score=score, strategy=strat, candidates_evaluated=len(rows))
    return best

"""Eigen Layer 1 — Local ``cortex-wire`` multi-protocol HTTP proxy (127.0.0.1:8789).

Implements the three wire-level invariants required for lossless multi-provider
agent execution without cache invalidation or opaque-state HTTP 400 corruption:

1. **Typed Opaque-State Envelope (`OpaqueStateEnvelope`)**:
   Tags opaque provider state (`anthropic:signature`, `anthropic:redacted_thinking`,
   `openai:encrypted_content`, `google:thought_signature`) by `(provider, model_family)`.
   Same-provider/family turns replay verbatim; cross-provider failover strips
   foreign opaque blobs cleanly while preserving all visible text and tool results.

2. **Prefix-Stability Canonicalizer (`canonicalize_prefix`)**:
   Deterministically sorts `tools[]` by name, keeps `system`/`instructions` prefixes
   byte-immutable, and appends any dynamic injected context (`[CORTEX MEMÓRIA...]`,
   guard notices) strictly as a suffix on the last user/tool message so KV, Radix,
   and Anthropic prompt caches never invalidate.

3. **Passive `llm-call` Telemetry + `muse-ember-1.1` Reasoning Guard**:
   Emits `CanonicalTraceEvent v2` (`event_type="llm-call"`, `schema_version=2`,
   all 14 additive v2 fields aligned with `cortex-muxd` and `control.db`)
   asynchronously to `http://127.0.0.1:8788/v1/event` (never failing the LLM call
   if `cortex-muxd` is down), and enforces explicit `reasoning_effort` on
   `muse-ember-1.1` (defaulting to `"low"` for judge/router routes so Meta's
   `"max"` default never silently burns tokens).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping, Sequence

DEFAULT_WIRE_HOST = "127.0.0.1"
DEFAULT_WIRE_PORT = 8789
DEFAULT_MUXD_EVENT_URL = "http://127.0.0.1:8788/v1/event"

FRONTEND_MESSAGES = "/v1/messages"
FRONTEND_RESPONSES = "/v1/responses"
FRONTEND_CHAT_COMPLETIONS = "/v1/chat/completions"

SUPPORTED_FRONTENDS: dict[str, str] = {
    FRONTEND_MESSAGES: "messages",
    FRONTEND_RESPONSES: "responses",
    FRONTEND_CHAT_COMPLETIONS: "chat_completions",
}

OPAQUE_ANTHROPIC_SIGNATURE = "anthropic:signature"
OPAQUE_ANTHROPIC_REDACTED = "anthropic:redacted_thinking"
OPAQUE_OPENAI_ENCRYPTED = "openai:encrypted_content"
OPAQUE_GOOGLE_THOUGHT_SIG = "google:thought_signature"

OPAQUE_KINDS = frozenset(
    {
        OPAQUE_ANTHROPIC_SIGNATURE,
        OPAQUE_ANTHROPIC_REDACTED,
        OPAQUE_OPENAI_ENCRYPTED,
        OPAQUE_GOOGLE_THOUGHT_SIG,
    }
)

VALID_EMBER_REASONING_EFFORTS = frozenset(
    {"minimal", "low", "medium", "high", "xhigh", "max"}
)
JUDGE_ROUTER_ROLES = frozenset(
    {"judge", "router", "critic", "classifier", "evaluator", "triage"}
)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

_SECRET_PATTERNS = (
    re.compile(r"\bctx_[0-9a-f]{8}_[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{24,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._~+/=-]{16,}"),
)

__all__ = [
    "DEFAULT_WIRE_HOST",
    "DEFAULT_WIRE_PORT",
    "DEFAULT_MUXD_EVENT_URL",
    "FRONTEND_MESSAGES",
    "FRONTEND_RESPONSES",
    "FRONTEND_CHAT_COMPLETIONS",
    "SUPPORTED_FRONTENDS",
    "OPAQUE_ANTHROPIC_SIGNATURE",
    "OPAQUE_ANTHROPIC_REDACTED",
    "OPAQUE_OPENAI_ENCRYPTED",
    "OPAQUE_GOOGLE_THOUGHT_SIG",
    "OPAQUE_KINDS",
    "VALID_EMBER_REASONING_EFFORTS",
    "UpstreamRoute",
    "WireConfig",
    "OpaqueStateEnvelope",
    "OpaqueFilterResult",
    "PrefixCanonicalResult",
    "ResponseMetrics",
    "WireResponse",
    "AsyncTelemetryEmitter",
    "WireProxy",
    "WireHTTPServer",
    "default_routes",
    "infer_model_family",
    "is_muse_ember_model",
    "extract_opaque_envelopes",
    "filter_opaque_state",
    "canonicalize_prefix",
    "apply_reasoning_guard",
    "extract_response_metrics",
    "build_llm_call_trace_event",
    "start_wire_server",
    "create_fastapi_app",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _scrub_text(text: str | None, max_chars: int = 4000) -> str | None:
    if not text:
        return None
    out = str(text)
    for idx, pat in enumerate(_SECRET_PATTERNS):
        if idx >= 5:
            out = pat.sub(r"\1<REDACTED_SECRET>", out)
        else:
            out = pat.sub("<REDACTED_SECRET>", out)
    if len(out) > max_chars:
        out = out[: max_chars - 1] + "…"
    return out


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8", "replace")


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return None
    return None


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def _header_get(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            val = str(v).strip()
            return val or None
    return None


# ---------------------------------------------------------------------------
# Routing configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UpstreamRoute:
    """Target upstream LLM endpoint entry in the ``cortex-wire`` route table."""

    name: str
    provider: str
    base_url: str
    protocol: str  # "messages" | "responses" | "chat_completions"
    model_prefixes: tuple[str, ...] = ()
    api_key_env: str | None = None
    api_key: str | None = None
    default_headers: dict[str, str] = field(default_factory=dict)
    role: str = "general"
    default_reasoning_effort: str | None = None
    timeout_s: float = 120.0

    def resolved_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env) or None
        return None


def default_routes() -> tuple[UpstreamRoute, ...]:
    """Built-in upstream route table covering Anthropic, OpenAI, xAI, Meta Ember, and local vLLM/SGLang."""
    return (
        UpstreamRoute(
            name="anthropic",
            provider="anthropic",
            base_url=os.environ.get("CORTEX_WIRE_ANTHROPIC_URL", "https://api.anthropic.com"),
            protocol="messages",
            model_prefixes=("claude-", "anthropic/"),
            api_key_env="ANTHROPIC_API_KEY",
            default_headers={"anthropic-version": "2023-06-01"},
        ),
        UpstreamRoute(
            name="openai",
            provider="openai",
            base_url=os.environ.get("CORTEX_WIRE_OPENAI_URL", "https://api.openai.com/v1"),
            protocol="responses",
            model_prefixes=("gpt-", "o1", "o3", "o4", "codex", "openai/"),
            api_key_env="OPENAI_API_KEY",
        ),
        UpstreamRoute(
            name="xai",
            provider="xai",
            base_url=os.environ.get("CORTEX_WIRE_XAI_URL", "https://api.x.ai/v1"),
            protocol="chat_completions",
            model_prefixes=("grok-", "xai/"),
            api_key_env="XAI_API_KEY",
        ),
        UpstreamRoute(
            name="meta",
            provider="meta",
            base_url=os.environ.get("CORTEX_WIRE_META_URL", "https://api.meta.ai/v1"),
            protocol="chat_completions",
            model_prefixes=("muse-ember", "meta/muse-ember", "muse-"),
            api_key_env="META_API_KEY",
        ),
        UpstreamRoute(
            name="local",
            provider="local",
            base_url=os.environ.get("CORTEX_WIRE_LOCAL_URL", "http://127.0.0.1:8000/v1"),
            protocol="chat_completions",
            model_prefixes=("lfm3", "local/", "vllm/", "sglang/"),
            api_key_env="LOCAL_LLM_API_KEY",
        ),
    )


@dataclass
class WireConfig:
    """Configuration for ``WireProxy`` and ``WireHTTPServer``."""

    host: str = DEFAULT_WIRE_HOST
    port: int = DEFAULT_WIRE_PORT
    routes: tuple[UpstreamRoute, ...] = field(default_factory=default_routes)
    muxd_event_url: str = DEFAULT_MUXD_EVENT_URL
    telemetry_enabled: bool = True
    telemetry_timeout_s: float = 1.5
    ember_judge_effort: str = "low"
    ember_default_effort: str = "medium"
    default_node_id: str = "local"
    default_silo: str = "default"
    default_harness: str = "cortex-wire"


def infer_model_family(provider: str | None, model: str | None) -> str:
    """Maps `(provider, model)` to a stable opaque-state compatibility family."""
    prov = (provider or "unknown").strip().lower()
    raw = (model or "").strip().lower()
    if not raw:
        return f"{prov}:default"
    # Strip provider prefixes like "meta/muse-ember-1.1:free" or "anthropic/claude-opus-4-6"
    if "/" in raw:
        raw = raw.split("/", 1)[1]
    if ":" in raw:
        raw = raw.split(":", 1)[0]

    # Anthropic families: claude-opus-4-6 -> claude-opus-4, claude-3-5-sonnet -> claude-3-5-sonnet
    m = re.match(r"^(claude-(?:opus|sonnet|haiku)-\d+)", raw)
    if m:
        return m.group(1)
    m = re.match(r"^(claude-\d+(?:[.-]\d+)?-(?:opus|sonnet|haiku))", raw)
    if m:
        return m.group(1)
    # OpenAI families: gpt-5.4-codex -> gpt-5, o3-mini -> o3
    m = re.match(r"^(gpt-\d+|o[134])", raw)
    if m:
        return m.group(1)
    # Google families: gemini-2.5-pro-exp -> gemini-2.5
    m = re.match(r"^(gemini-\d+(?:\.\d+)?)", raw)
    if m:
        return m.group(1)
    # Meta Muse Ember: muse-ember-1.1 -> muse-ember-1
    m = re.match(r"^(muse-[a-z]+-\d+)", raw)
    if m:
        return m.group(1)
    # xAI Grok: grok-4-fast -> grok-4
    m = re.match(r"^(grok-\d+)", raw)
    if m:
        return m.group(1)
    # Local LFM3
    if raw.startswith("lfm3"):
        return "lfm3"
    # Generic fallback: first two hyphen segments
    parts = [p for p in re.split(r"[-_]+", raw) if p]
    return "-".join(parts[:2]) if parts else f"{prov}:default"


def is_muse_ember_model(model: str | None) -> bool:
    if not model:
        return False
    m = model.strip().lower()
    return "muse-ember-1.1" in m or "muse-ember" in m


def build_upstream_url(route: UpstreamRoute, frontend_path: str) -> str:
    """Joins `route.base_url` and `frontend_path` cleanly without duplicating `/v1`."""
    base = route.base_url.rstrip("/")
    path = "/" + frontend_path.lstrip("/")
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[3:]
    return base + path


def resolve_route(
    frontend_path: str,
    model: str | None,
    headers: Mapping[str, str],
    routes: Sequence[UpstreamRoute],
) -> UpstreamRoute:
    """Resolves the upstream route by explicit header, model prefix, or frontend protocol."""
    if not routes:
        raise ValueError("Nenhuma rota upstream configurada no cortex-wire.")

    override_name = _header_get(headers, "x-cortex-upstream") or _header_get(
        headers, "x-cortex-route"
    )
    if override_name:
        low = override_name.lower()
        for r in routes:
            if r.name.lower() == low:
                return r

    override_prov = _header_get(headers, "x-cortex-provider")
    if override_prov:
        low = override_prov.lower()
        for r in routes:
            if r.provider.lower() == low:
                return r

    if model:
        m_low = model.strip().lower()
        best_route: UpstreamRoute | None = None
        best_len = -1
        for r in routes:
            for pref in r.model_prefixes:
                p_low = pref.lower()
                if m_low.startswith(p_low) and len(p_low) > best_len:
                    best_route = r
                    best_len = len(p_low)
        if best_route is not None:
            return best_route

    proto = SUPPORTED_FRONTENDS.get(frontend_path, "chat_completions")
    for r in routes:
        if r.protocol == proto:
            return r
    return routes[0]


# ---------------------------------------------------------------------------
# Invariant 1: Typed Opaque-State Envelope (`OpaqueStateEnvelope`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpaqueStateEnvelope:
    """Typed wrapper for provider-opaque reasoning/signature state."""

    kind: str
    provider: str
    model_family: str
    payload: Any
    sha256: str
    byte_len: int

    @classmethod
    def wrap(
        cls,
        *,
        kind: str,
        provider: str,
        model_family: str,
        payload: Any,
    ) -> "OpaqueStateEnvelope":
        if kind not in OPAQUE_KINDS:
            raise ValueError(
                f"Opaque state kind inválido: {kind!r} (use {', '.join(sorted(OPAQUE_KINDS))})."
            )
        raw = _canonical_json_bytes(payload)
        return cls(
            kind=kind,
            provider=(provider or "unknown").strip().lower(),
            model_family=(model_family or "").strip().lower(),
            payload=copy.deepcopy(payload),
            sha256=hashlib.sha256(raw).hexdigest(),
            byte_len=len(raw),
        )

    def matches(self, target_provider: str, target_model_family: str | None = None) -> bool:
        t_prov = (target_provider or "").strip().lower()
        if self.provider != t_prov:
            return False
        if self.model_family and target_model_family:
            t_fam = target_model_family.strip().lower()
            if t_fam and self.model_family != t_fam:
                return False
        return True

    def to_wire_tag(self) -> dict[str, Any]:
        """Serializes as a typed wire envelope that can be replayed or stripped safely."""
        return {
            "_cortex_opaque": {
                "kind": self.kind,
                "provider": self.provider,
                "model_family": self.model_family,
                "sha256": self.sha256,
                "byte_len": self.byte_len,
            },
            "payload": copy.deepcopy(self.payload),
        }

    @classmethod
    def from_wire_tag(cls, obj: Mapping[str, Any]) -> "OpaqueStateEnvelope":
        meta = obj.get("_cortex_opaque")
        if not isinstance(meta, Mapping):
            raise ValueError("Objeto não contém metadados '_cortex_opaque'.")
        payload = obj.get("payload")
        raw = _canonical_json_bytes(payload)
        return cls(
            kind=str(meta.get("kind") or ""),
            provider=str(meta.get("provider") or "unknown").strip().lower(),
            model_family=str(meta.get("model_family") or "").strip().lower(),
            payload=copy.deepcopy(payload),
            sha256=str(meta.get("sha256") or hashlib.sha256(raw).hexdigest()),
            byte_len=int(meta.get("byte_len") if meta.get("byte_len") is not None else len(raw)),
        )

    def telemetry_summary(self) -> dict[str, Any]:
        """Lossless non-secret fingerprint for telemetry (never leaks raw blobs)."""
        return {
            "kind": self.kind,
            "provider": self.provider,
            "model_family": self.model_family,
            "sha256": self.sha256,
            "byte_len": self.byte_len,
        }


@dataclass
class OpaqueFilterResult:
    replayed: list[OpaqueStateEnvelope] = field(default_factory=list)
    stripped: list[OpaqueStateEnvelope] = field(default_factory=list)


def _detect_native_opaque(item: Mapping[str, Any]) -> tuple[str, str] | None:
    """Detects untagged native opaque blocks and returns `(kind, native_provider)`."""
    t = item.get("type")
    if t == "redacted_thinking" or (t == "redacted_thinking" and "data" in item):
        return (OPAQUE_ANTHROPIC_REDACTED, "anthropic")
    if t == "thinking" and item.get("signature"):
        return (OPAQUE_ANTHROPIC_SIGNATURE, "anthropic")
    if item.get("encrypted_content") is not None and (
        t == "reasoning" or "encrypted_content" in item
    ):
        return (OPAQUE_OPENAI_ENCRYPTED, "openai")
    if "thoughtSignature" in item or "thought_signature" in item:
        return (OPAQUE_GOOGLE_THOUGHT_SIG, "google")
    return None


def _strip_google_thought_sig(item: dict[str, Any]) -> dict[str, Any] | None:
    cleaned = {
        k: v
        for k, v in item.items()
        if k not in ("thoughtSignature", "thought_signature")
    }
    # If this block was purely a thought signature (no visible text/tool payload), drop it.
    meaningful_keys = set(cleaned.keys()) - {"type", "role", "id"}
    if not meaningful_keys:
        return None
    if cleaned.get("type") in ("thought", "thinking") and not cleaned.get("text"):
        return None
    return cleaned


def _filter_content_item(
    item: Any,
    target_provider: str,
    target_model_family: str,
    result: OpaqueFilterResult,
) -> tuple[bool, Any]:
    """Filters one content/input block. Returns `(keep, new_item)`."""
    if not isinstance(item, dict):
        return True, item

    # 1. Explicit typed OpaqueStateEnvelope wire tag
    if "_cortex_opaque" in item and isinstance(item["_cortex_opaque"], dict):
        env = OpaqueStateEnvelope.from_wire_tag(item)
        if env.matches(target_provider, target_model_family):
            result.replayed.append(env)
            return True, copy.deepcopy(env.payload)
        result.stripped.append(env)
        # If the wrapped payload was a Google thoughtSignature attached to a visible block,
        # preserve the visible portion after removing the foreign signature field!
        if env.kind == OPAQUE_GOOGLE_THOUGHT_SIG and isinstance(env.payload, dict):
            kept = _strip_google_thought_sig(env.payload)
            if kept is not None:
                return True, kept
        return False, None

    # 2. Native untagged opaque block detection
    detected = _detect_native_opaque(item)
    if detected is not None:
        kind, native_provider = detected
        # Respect optional inline source family hint if attached
        hint_family = str(item.get("_model_family") or "").strip().lower()
        clean_payload = (
            {k: v for k, v in item.items() if k != "_model_family"}
            if "_model_family" in item
            else item
        )
        env = OpaqueStateEnvelope.wrap(
            kind=kind,
            provider=native_provider,
            model_family=hint_family,
            payload=clean_payload,
        )
        if env.matches(target_provider, target_model_family):
            result.replayed.append(env)
            return True, clean_payload
        result.stripped.append(env)
        if kind == OPAQUE_GOOGLE_THOUGHT_SIG:
            kept = _strip_google_thought_sig(clean_payload)
            if kept is not None:
                return True, kept
        return False, None

    # 3. Recurse into nested message containers (`content`, `parts`, `tool_calls`)
    updated = dict(item)
    if isinstance(updated.get("content"), list):
        had_items = len(updated["content"]) > 0
        new_content: list[Any] = []
        for sub in updated["content"]:
            keep, new_sub = _filter_content_item(
                sub, target_provider, target_model_family, result
            )
            if keep:
                new_content.append(new_sub)
        if had_items and not new_content:
            # Never leave an empty content array on an assistant turn (HTTP 400 on providers).
            if updated.get("tool_calls") or updated.get("function_call"):
                updated["content"] = ""
            elif updated.get("role") in ("assistant", "model"):
                return False, None
            else:
                updated["content"] = ""
        else:
            updated["content"] = new_content

    if isinstance(updated.get("parts"), list):
        new_parts: list[Any] = []
        for sub in updated["parts"]:
            keep, new_sub = _filter_content_item(
                sub, target_provider, target_model_family, result
            )
            if keep:
                new_parts.append(new_sub)
        updated["parts"] = new_parts

    if isinstance(updated.get("tool_calls"), list):
        new_tcs: list[Any] = []
        for tc in updated["tool_calls"]:
            keep, new_tc = _filter_content_item(
                tc, target_provider, target_model_family, result
            )
            if keep:
                new_tcs.append(new_tc)
        updated["tool_calls"] = new_tcs

    return True, updated


def filter_opaque_state(
    payload: Mapping[str, Any],
    *,
    target_provider: str,
    target_model: str | None = None,
    target_model_family: str | None = None,
) -> tuple[dict[str, Any], OpaqueFilterResult]:
    """Applies Invariant 1 across `messages[]`, `input[]`, and `contents[]`."""
    out = copy.deepcopy(dict(payload))
    t_prov = (target_provider or "unknown").strip().lower()
    t_fam = (target_model_family or infer_model_family(t_prov, target_model)).strip().lower()
    result = OpaqueFilterResult()

    for container_key in ("messages", "input", "contents"):
        seq = out.get(container_key)
        if isinstance(seq, list):
            new_seq: list[Any] = []
            for item in seq:
                keep, new_item = _filter_content_item(item, t_prov, t_fam, result)
                if keep:
                    new_seq.append(new_item)
            out[container_key] = new_seq

    return out, result


def extract_opaque_envelopes(
    response_body: Mapping[str, Any],
    *,
    provider: str,
    model: str | None = None,
) -> list[OpaqueStateEnvelope]:
    """Extracts and tags opaque state blocks from an upstream LLM response."""
    prov = (provider or "unknown").strip().lower()
    fam = infer_model_family(prov, model)
    found: list[OpaqueStateEnvelope] = []

    def _scan(node: Any) -> None:
        if isinstance(node, list):
            for el in node:
                _scan(el)
            return
        if not isinstance(node, dict):
            return
        detected = _detect_native_opaque(node)
        if detected is not None:
            kind, native_prov = detected
            found.append(
                OpaqueStateEnvelope.wrap(
                    kind=kind,
                    provider=prov if prov != "unknown" else native_prov,
                    model_family=fam,
                    payload=node,
                )
            )
            return
        for key in ("content", "output", "choices", "message", "candidates", "parts", "tool_calls"):
            if key in node:
                _scan(node[key])

    _scan(response_body)
    return found


# ---------------------------------------------------------------------------
# Invariant 2: Prefix-Stability Canonicalizer (`canonicalize_prefix`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefixCanonicalResult:
    payload: dict[str, Any]
    prefix_sha256: str
    tools_sorted_names: tuple[str, ...]
    dynamic_context_appended: bool


def _tool_sort_key(tool: Any) -> tuple[str, str]:
    if isinstance(tool, Mapping):
        name = tool.get("name")
        if not name and isinstance(tool.get("function"), Mapping):
            name = tool["function"].get("name")
        if not name:
            name = tool.get("type") or ""
        return (str(name), _canonical_json_bytes(tool).decode("utf-8", "replace"))
    return ("", _canonical_json_bytes(tool).decode("utf-8", "replace"))


def _extract_immutable_prefix_bytes(payload: Mapping[str, Any]) -> bytes:
    """Extracts the byte representation of the cache-pinned prefix (system/instructions + sorted tools)."""
    parts: list[bytes] = []
    if "system" in payload and payload["system"] is not None:
        s = payload["system"]
        parts.append(
            s.encode("utf-8") if isinstance(s, str) else _canonical_json_bytes(s)
        )
    if "instructions" in payload and payload["instructions"] is not None:
        ins = payload["instructions"]
        parts.append(
            ins.encode("utf-8") if isinstance(ins, str) else _canonical_json_bytes(ins)
        )
    for seq_key in ("messages", "input"):
        seq = payload.get(seq_key)
        if isinstance(seq, list):
            for msg in seq:
                if isinstance(msg, Mapping) and msg.get("role") in ("system", "developer"):
                    parts.append(_canonical_json_bytes(msg))
                else:
                    break
    if isinstance(payload.get("tools"), list):
        parts.append(_canonical_json_bytes(payload["tools"]))
    return b"\x1f".join(parts)


def _append_dynamic_suffix_messages(messages: list[Any], ctx_text: str) -> None:
    """Appends dynamic context strictly as a suffix on the last user/tool message."""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, dict):
            continue
        if msg.get("role") in ("user", "tool"):
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = f"{content}\n\n{ctx_text}" if content else ctx_text
                return
            if isinstance(content, list):
                content.append({"type": "text", "text": ctx_text})
                return
            if content is None:
                msg["content"] = ctx_text
                return
    messages.append({"role": "user", "content": ctx_text})


def _append_dynamic_suffix_responses(out: dict[str, Any], ctx_text: str) -> None:
    """Appends dynamic context strictly as a suffix on the last user/tool item of `/v1/responses`."""
    inp = out.get("input")
    if isinstance(inp, str):
        out["input"] = f"{inp}\n\n{ctx_text}" if inp else ctx_text
        return
    if isinstance(inp, list):
        for idx in range(len(inp) - 1, -1, -1):
            item = inp[idx]
            if not isinstance(item, dict):
                continue
            if item.get("role") == "user":
                content = item.get("content")
                if isinstance(content, str):
                    item["content"] = f"{content}\n\n{ctx_text}" if content else ctx_text
                    return
                if isinstance(content, list):
                    content.append({"type": "input_text", "text": ctx_text})
                    return
                if content is None:
                    item["content"] = ctx_text
                    return
            if item.get("type") == "function_call_output":
                output = item.get("output")
                if isinstance(output, str):
                    item["output"] = f"{output}\n\n{ctx_text}" if output else ctx_text
                    return
        inp.append({"role": "user", "content": ctx_text})
        return
    out["input"] = ctx_text


def canonicalize_prefix(
    payload: Mapping[str, Any],
    *,
    dynamic_context: str | Sequence[str] | None = None,
    protocol: str = "auto",
) -> PrefixCanonicalResult:
    """Applies Invariant 2: sorts `tools[]` deterministically, preserves `system`
    byte-immutably, and appends dynamic context strictly as a trailing suffix.
    """
    out = copy.deepcopy(dict(payload))

    # Collect dynamic context from parameter AND optional internal `_cortex_dynamic_context`
    ctx_chunks: list[str] = []
    inline_ctx = out.pop("_cortex_dynamic_context", None)
    for src in (inline_ctx, dynamic_context):
        if isinstance(src, str) and src.strip():
            ctx_chunks.append(src.strip())
        elif isinstance(src, (list, tuple)):
            for part in src:
                if isinstance(part, str) and part.strip():
                    ctx_chunks.append(part.strip())

    # 1. Deterministically sort `tools[]` by name (tie-broken by canonical JSON)
    sorted_names: list[str] = []
    if isinstance(out.get("tools"), list):
        sorted_tools = sorted(out["tools"], key=_tool_sort_key)
        out["tools"] = sorted_tools
        sorted_names = [_tool_sort_key(t)[0] for t in sorted_tools]

    # 2. Keep `system` / `instructions` / leading system messages 100% byte-immutable!
    #    Compute prefix SHA-256 BEFORE suffix injection (and it stays identical AFTER!).
    prefix_sha = hashlib.sha256(_extract_immutable_prefix_bytes(out)).hexdigest()

    # 3. Append any dynamic context strictly as a suffix on the last user/tool message
    appended = False
    if ctx_chunks:
        ctx_text = "\n\n".join(ctx_chunks)
        eff_proto = protocol
        if eff_proto == "auto":
            if "input" in out and "messages" not in out:
                eff_proto = "responses"
            else:
                eff_proto = "messages"
        if eff_proto == "responses":
            _append_dynamic_suffix_responses(out, ctx_text)
        else:
            if not isinstance(out.get("messages"), list):
                out["messages"] = []
            _append_dynamic_suffix_messages(out["messages"], ctx_text)
        appended = True

    return PrefixCanonicalResult(
        payload=out,
        prefix_sha256=prefix_sha,
        tools_sorted_names=tuple(sorted_names),
        dynamic_context_appended=appended,
    )


# ---------------------------------------------------------------------------
# Invariant 3: `muse-ember-1.1` Reasoning Guard + Usage/Telemetry Builder
# ---------------------------------------------------------------------------


def apply_reasoning_guard(
    payload: Mapping[str, Any],
    *,
    model: str | None = None,
    route: UpstreamRoute | None = None,
    route_role: str | None = None,
    protocol: str = "chat_completions",
    judge_effort: str = "low",
    default_effort: str = "medium",
) -> tuple[dict[str, Any], str | None, bool]:
    """Enforces explicit `reasoning_effort` on `muse-ember-1.1` so Meta's `"max"`
    default never silently burns thinking tokens on judge/router or general routes.

    Returns `(updated_payload, effective_effort, guard_applied)`.
    """
    out = copy.deepcopy(dict(payload))
    eff_model = _opt_str(model) or _opt_str(out.get("model"))

    existing_effort = _opt_str(out.get("reasoning_effort"))
    if not existing_effort and isinstance(out.get("reasoning"), Mapping):
        existing_effort = _opt_str(out["reasoning"].get("effort"))

    if not is_muse_ember_model(eff_model):
        return out, existing_effort, False

    if existing_effort and existing_effort.lower() in VALID_EMBER_REASONING_EFFORTS:
        return out, existing_effort.lower(), False

    # Missing or invalid effort on muse-ember-1.1 -> inject safe explicit effort!
    role = (
        _opt_str(route_role)
        or (route.role if route else None)
        or "general"
    ).lower()

    if route and route.default_reasoning_effort:
        chosen = route.default_reasoning_effort.strip().lower()
    elif role in JUDGE_ROUTER_ROLES:
        chosen = judge_effort.strip().lower()
    else:
        chosen = default_effort.strip().lower()

    if chosen not in VALID_EMBER_REASONING_EFFORTS:
        chosen = "low"

    if protocol == "responses":
        reasoning_obj = dict(out.get("reasoning") or {}) if isinstance(out.get("reasoning"), Mapping) else {}
        reasoning_obj["effort"] = chosen
        out["reasoning"] = reasoning_obj
    else:
        out["reasoning_effort"] = chosen
    return out, chosen, True


@dataclass(frozen=True)
class ResponseMetrics:
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    reasoning_tokens: int | None = None
    had_tool_call: bool = False
    tool_names: tuple[str, ...] = ()
    assistant_text: str | None = None


def extract_response_metrics(
    protocol: str,
    response_body: Mapping[str, Any] | None,
    *,
    fallback_model: str | None = None,
) -> ResponseMetrics:
    """Extracts token usage, tool-call presence (`action` vs `no_action`), and text across all 3 protocols."""
    if not isinstance(response_body, Mapping):
        return ResponseMetrics(model=fallback_model)

    model = _opt_str(response_body.get("model")) or fallback_model
    usage = response_body.get("usage") if isinstance(response_body.get("usage"), Mapping) else {}
    tool_names: list[str] = []
    text_parts: list[str] = []
    had_tool_call = False

    if protocol == "messages":
        in_tok = _opt_int(usage.get("input_tokens"))
        out_tok = _opt_int(usage.get("output_tokens"))
        cache_read = _opt_int(
            usage.get("cache_read_input_tokens")
            if usage.get("cache_read_input_tokens") is not None
            else usage.get("cache_read_tokens")
        )
        cache_create = _opt_int(
            usage.get("cache_creation_input_tokens")
            if usage.get("cache_creation_input_tokens") is not None
            else usage.get("cache_creation_tokens")
        )
        out_det = (
            usage.get("output_tokens_details")
            if isinstance(usage.get("output_tokens_details"), Mapping)
            else {}
        )
        reason_tok = _opt_int(
            usage.get("thinking_tokens")
            if usage.get("thinking_tokens") is not None
            else (
                usage.get("reasoning_tokens")
                if usage.get("reasoning_tokens") is not None
                else (
                    out_det.get("thinking_tokens")
                    if out_det.get("thinking_tokens") is not None
                    else out_det.get("reasoning_tokens")
                )
            )
        )
        if response_body.get("stop_reason") == "tool_use":
            had_tool_call = True
        for blk in response_body.get("content") or []:
            if not isinstance(blk, Mapping):
                continue
            btype = blk.get("type")
            if btype in ("tool_use", "server_tool_use", "mcp_tool_use"):
                had_tool_call = True
                if blk.get("name"):
                    tool_names.append(str(blk["name"]))
            elif btype == "text" and isinstance(blk.get("text"), str):
                text_parts.append(blk["text"])

    elif protocol == "responses":
        in_tok = _opt_int(usage.get("input_tokens"))
        out_tok = _opt_int(usage.get("output_tokens"))
        in_det = (
            usage.get("input_tokens_details")
            if isinstance(usage.get("input_tokens_details"), Mapping)
            else {}
        )
        out_det = (
            usage.get("output_tokens_details")
            if isinstance(usage.get("output_tokens_details"), Mapping)
            else {}
        )
        cache_read = _opt_int(
            in_det.get("cached_tokens")
            if in_det.get("cached_tokens") is not None
            else usage.get("cache_read_tokens")
        )
        cache_create = _opt_int(usage.get("cache_creation_tokens"))
        reason_tok = _opt_int(
            out_det.get("reasoning_tokens")
            if out_det.get("reasoning_tokens") is not None
            else usage.get("reasoning_tokens")
        )
        if isinstance(response_body.get("output_text"), str) and response_body["output_text"]:
            text_parts.append(response_body["output_text"])
        for item in response_body.get("output") or []:
            if not isinstance(item, Mapping):
                continue
            itype = item.get("type")
            if itype in (
                "function_call",
                "custom_tool_call",
                "mcp_call",
                "computer_call",
                "local_shell_call",
            ):
                had_tool_call = True
                if item.get("name"):
                    tool_names.append(str(item["name"]))
            elif itype == "message" and not text_parts:
                for part in item.get("content") or []:
                    if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                        text_parts.append(part["text"])

    else:  # chat_completions
        in_tok = _opt_int(
            usage.get("prompt_tokens")
            if usage.get("prompt_tokens") is not None
            else usage.get("input_tokens")
        )
        out_tok = _opt_int(
            usage.get("completion_tokens")
            if usage.get("completion_tokens") is not None
            else usage.get("output_tokens")
        )
        p_det = (
            usage.get("prompt_tokens_details")
            if isinstance(usage.get("prompt_tokens_details"), Mapping)
            else {}
        )
        c_det = (
            usage.get("completion_tokens_details")
            if isinstance(usage.get("completion_tokens_details"), Mapping)
            else {}
        )
        cache_read = _opt_int(
            p_det.get("cached_tokens")
            if p_det.get("cached_tokens") is not None
            else usage.get("cache_read_tokens")
        )
        cache_create = _opt_int(
            p_det.get("cache_creation_tokens")
            if p_det.get("cache_creation_tokens") is not None
            else usage.get("cache_creation_tokens")
        )
        reason_tok = _opt_int(
            c_det.get("reasoning_tokens")
            if c_det.get("reasoning_tokens") is not None
            else usage.get("reasoning_tokens")
        )
        for ch in response_body.get("choices") or []:
            if not isinstance(ch, Mapping):
                continue
            if ch.get("finish_reason") in ("tool_calls", "function_call"):
                had_tool_call = True
            msg = ch.get("message") if isinstance(ch.get("message"), Mapping) else {}
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                had_tool_call = True
                for tc in tcs:
                    if isinstance(tc, Mapping):
                        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                        if fn.get("name"):
                            tool_names.append(str(fn["name"]))
            if isinstance(msg.get("function_call"), Mapping):
                had_tool_call = True
                if msg["function_call"].get("name"):
                    tool_names.append(str(msg["function_call"]["name"]))
            content = msg.get("content")
            if isinstance(content, str) and content:
                text_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                        text_parts.append(part["text"])

    return ResponseMetrics(
        model=model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_create,
        reasoning_tokens=reason_tok,
        had_tool_call=had_tool_call,
        tool_names=tuple(tool_names),
        assistant_text="\n".join(text_parts) if text_parts else None,
    )


def _extract_sse_metrics(
    protocol: str,
    sse_bytes: bytes,
    *,
    fallback_model: str | None = None,
) -> ResponseMetrics:
    """Parses token usage and tool-call signals from an SSE (`text/event-stream`) body."""
    model = fallback_model
    in_tok: int | None = None
    out_tok: int | None = None
    cache_read: int | None = None
    cache_create: int | None = None
    reason_tok: int | None = None
    had_tool_call = False
    tool_names: list[str] = []
    text_parts: list[str] = []

    for raw_line in sse_bytes.decode("utf-8", "replace").splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            ev = json.loads(data_str)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue

        if protocol == "messages":
            etype = ev.get("type")
            if etype == "message_start" and isinstance(ev.get("message"), dict):
                msg = ev["message"]
                model = _opt_str(msg.get("model")) or model
                m = extract_response_metrics("messages", msg, fallback_model=model)
                if m.input_tokens is not None:
                    in_tok = m.input_tokens
                if m.cache_read_tokens is not None:
                    cache_read = m.cache_read_tokens
                if m.cache_creation_tokens is not None:
                    cache_create = m.cache_creation_tokens
            elif etype == "content_block_start" and isinstance(ev.get("content_block"), dict):
                cb = ev["content_block"]
                if cb.get("type") in ("tool_use", "server_tool_use", "mcp_tool_use"):
                    had_tool_call = True
                    if cb.get("name"):
                        tool_names.append(str(cb["name"]))
            elif etype == "content_block_delta" and isinstance(ev.get("delta"), dict):
                if ev["delta"].get("type") == "text_delta" and isinstance(ev["delta"].get("text"), str):
                    text_parts.append(ev["delta"]["text"])
            elif etype == "message_delta":
                if isinstance(ev.get("delta"), dict) and ev["delta"].get("stop_reason") == "tool_use":
                    had_tool_call = True
                if isinstance(ev.get("usage"), dict):
                    u = ev["usage"]
                    if _opt_int(u.get("output_tokens")) is not None:
                        out_tok = _opt_int(u.get("output_tokens"))
        elif protocol == "responses":
            if ev.get("type") == "response.completed" and isinstance(ev.get("response"), dict):
                return extract_response_metrics("responses", ev["response"], fallback_model=model)
            if ev.get("type") == "response.output_item.added" and isinstance(ev.get("item"), dict):
                if ev["item"].get("type") in ("function_call", "custom_tool_call", "mcp_call"):
                    had_tool_call = True
                    if ev["item"].get("name"):
                        tool_names.append(str(ev["item"]["name"]))
        else:  # chat_completions SSE
            if ev.get("model"):
                model = str(ev["model"])
            if isinstance(ev.get("usage"), dict):
                m = extract_response_metrics("chat_completions", ev, fallback_model=model)
                if m.input_tokens is not None:
                    in_tok = m.input_tokens
                if m.output_tokens is not None:
                    out_tok = m.output_tokens
                if m.cache_read_tokens is not None:
                    cache_read = m.cache_read_tokens
                if m.cache_creation_tokens is not None:
                    cache_create = m.cache_creation_tokens
                if m.reasoning_tokens is not None:
                    reason_tok = m.reasoning_tokens
            for ch in ev.get("choices") or []:
                if not isinstance(ch, dict):
                    continue
                if ch.get("finish_reason") in ("tool_calls", "function_call"):
                    had_tool_call = True
                delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
                if delta.get("tool_calls"):
                    had_tool_call = True
                    for tc in delta["tool_calls"]:
                        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                            if tc["function"].get("name"):
                                tool_names.append(str(tc["function"]["name"]))
                if isinstance(delta.get("content"), str):
                    text_parts.append(delta["content"])

    return ResponseMetrics(
        model=model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_create,
        reasoning_tokens=reason_tok,
        had_tool_call=had_tool_call,
        tool_names=tuple(dict.fromkeys(tool_names)),
        assistant_text="".join(text_parts) if text_parts else None,
    )


def _extract_last_user_prompt(payload: Mapping[str, Any]) -> str | None:
    if isinstance(payload.get("input"), str):
        return _scrub_text(payload["input"])
    for key in ("messages", "input"):
        seq = payload.get(key)
        if not isinstance(seq, list):
            continue
        for item in reversed(seq):
            if not isinstance(item, Mapping):
                continue
            if item.get("role") == "user":
                content = item.get("content")
                if isinstance(content, str):
                    return _scrub_text(content)
                if isinstance(content, list):
                    texts = [
                        str(p["text"])
                        for p in content
                        if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                    ]
                    if texts:
                        return _scrub_text("\n".join(texts))
    return None


def build_llm_call_trace_event(
    *,
    frontend_path: str,
    route: UpstreamRoute,
    request_payload: Mapping[str, Any],
    metrics: ResponseMetrics,
    latency_ms: int,
    status_code: int,
    headers: Mapping[str, str],
    prefix_sha256: str,
    opaque_filter: OpaqueFilterResult,
    response_opaque: Sequence[OpaqueStateEnvelope] = (),
    reasoning_effort: str | None = None,
    reasoning_guarded: bool = False,
    is_stream: bool = False,
    error_detail: str | None = None,
    default_node_id: str = "local",
    default_silo: str = "default",
    default_harness: str = "cortex-wire",
) -> dict[str, Any]:
    """Builds a `CanonicalTraceEvent v2` (`event_type="llm-call"`) aligned with `#8/#9`."""
    ts = _utc_now_iso()
    session_id = (
        _header_get(headers, "x-cortex-session-id")
        or _opt_str(os.environ.get("CORTEX_SESSION_ID"))
        or f"wire:{route.name}"
    )
    node_id = (
        _header_get(headers, "x-cortex-node-id")
        or _opt_str(os.environ.get("CORTEX_NODE_ID"))
        or default_node_id
    )
    silo = (
        _header_get(headers, "x-cortex-silo")
        or _opt_str(os.environ.get("CORTEX_SILO"))
        or default_silo
    )
    harness = (
        _header_get(headers, "x-cortex-harness")
        or _opt_str(os.environ.get("CORTEX_HARNESS"))
        or default_harness
    )
    cwd = (
        _header_get(headers, "x-cortex-cwd")
        or _opt_str(os.environ.get("CORTEX_CWD"))
        or ""
    )
    objetivo_id = _header_get(headers, "x-cortex-objetivo-id") or _opt_str(
        os.environ.get("CORTEX_OBJETIVO_ID")
    )
    step_idx = _opt_int(
        _header_get(headers, "x-cortex-step-idx") or os.environ.get("CORTEX_STEP_IDX")
    )
    recipe_sha256 = _header_get(headers, "x-cortex-recipe-sha256") or _opt_str(
        os.environ.get("CORTEX_RECIPE_SHA256")
    )
    scaffold_level = _header_get(headers, "x-cortex-scaffold-level") or _opt_str(
        os.environ.get("CORTEX_SCAFFOLD_LEVEL")
    )

    is_error = bool(error_detail) or status_code >= 400
    turn_kind = "action" if metrics.had_tool_call else "no_action"
    trace_class = _header_get(headers, "x-cortex-trace-class") or (
        "llm_error" if is_error else ("llm_action" if metrics.had_tool_call else "llm_no_action")
    )

    id_basis = f"{session_id}\x00llm-call\x00{route.name}\x00{prefix_sha256}\x00{ts}\x00{time.monotonic_ns()}"
    event_id = "wire_" + hashlib.sha256(id_basis.encode("utf-8")).hexdigest()[:32]

    ev: dict[str, Any] = {
        "event_id": event_id,
        "ts": ts,
        "session_id": session_id,
        "event_type": "llm-call",
        "node_id": node_id,
        "silo": silo,
        "harness": harness,
        "cwd": cwd,
        "is_error": is_error,
        # CanonicalTraceEvent v2 fields (exact names & types aligned with #8/#9)
        "schema_version": 2,
        "provider": route.provider,
        "turn_kind": turn_kind,
        "latency_ms": max(0, int(latency_ms)),
        "trace_class": trace_class,
        "raw_payload": {
            "frontend_path": frontend_path,
            "upstream_route": route.name,
            "protocol": route.protocol,
            "status_code": int(status_code),
            "had_tool_call": metrics.had_tool_call,
            "prefix_sha256": prefix_sha256,
            "reasoning_guarded": reasoning_guarded,
            "stream": is_stream,
            "opaque_replayed": [e.telemetry_summary() for e in opaque_filter.replayed],
            "opaque_stripped": [e.telemetry_summary() for e in opaque_filter.stripped],
            "opaque_response": [e.telemetry_summary() for e in response_opaque],
            **({"error": _scrub_text(error_detail, max_chars=500)} if error_detail else {}),
        },
    }

    if metrics.model:
        ev["model"] = metrics.model
    if reasoning_effort:
        ev["effort"] = reasoning_effort
    if metrics.tool_names:
        ev["tool_name"] = ",".join(metrics.tool_names)
    prompt_txt = _extract_last_user_prompt(request_payload)
    if prompt_txt:
        ev["prompt_text"] = prompt_txt
    asst_txt = _scrub_text(metrics.assistant_text)
    if asst_txt:
        ev["assistant_text"] = asst_txt

    if objetivo_id is not None:
        ev["objetivo_id"] = objetivo_id
    if step_idx is not None:
        ev["step_idx"] = step_idx
    if recipe_sha256 is not None:
        ev["recipe_sha256"] = recipe_sha256
    if scaffold_level is not None:
        ev["scaffold_level"] = scaffold_level
    if metrics.input_tokens is not None:
        ev["input_tokens"] = metrics.input_tokens
    if metrics.output_tokens is not None:
        ev["output_tokens"] = metrics.output_tokens
    if metrics.cache_read_tokens is not None:
        ev["cache_read_tokens"] = metrics.cache_read_tokens
    if metrics.cache_creation_tokens is not None:
        ev["cache_creation_tokens"] = metrics.cache_creation_tokens
    if metrics.reasoning_tokens is not None:
        ev["reasoning_tokens"] = metrics.reasoning_tokens

    return ev


class AsyncTelemetryEmitter:
    """Non-blocking background POSTer to `cortex-muxd` (`/v1/event`).

    Never raises and never blocks or fails an LLM call when `cortex-muxd` is
    unreachable or slow.
    """

    def __init__(
        self,
        url: str = DEFAULT_MUXD_EVENT_URL,
        *,
        timeout_s: float = 1.5,
        max_queue: int = 1024,
        enabled: bool = True,
        sender: Callable[[str, dict[str, Any], float], None] | None = None,
    ) -> None:
        self.url = url
        self.timeout_s = max(0.1, float(timeout_s))
        self.enabled = bool(enabled)
        self._sender = sender or self._http_post
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max_queue)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False
        self.stats: dict[str, int] = {"enqueued": 0, "sent": 0, "failed": 0, "dropped": 0}

    @staticmethod
    def _http_post(url: str, event: dict[str, Any], timeout_s: float) -> None:
        req = urllib.request.Request(
            url,
            data=json.dumps(event, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()

    def _ensure_worker(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run, name="cortex-wire-telemetry", daemon=True
            )
            self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                try:
                    self._sender(self.url, item, self.timeout_s)
                    self.stats["sent"] += 1
                except Exception:  # noqa: BLE001 — passive telemetry must never crash proxy
                    self.stats["failed"] += 1
            finally:
                self._q.task_done()

    def emit(self, event: dict[str, Any]) -> bool:
        if not self.enabled or self._closed:
            return False
        self._ensure_worker()
        try:
            self._q.put_nowait(event)
            self.stats["enqueued"] += 1
            return True
        except queue.Full:
            self.stats["dropped"] += 1
            return False

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while self._q.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def close(self, timeout: float = 2.0) -> None:
        self._closed = True
        if self._thread is not None and self._thread.is_alive():
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=timeout)


# ---------------------------------------------------------------------------
# Core Wire Proxy Engine
# ---------------------------------------------------------------------------


@dataclass
class WireResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes
    route_name: str
    provider: str
    prefix_sha256: str
    telemetry_event: dict[str, Any] | None = None


class WireProxy:
    """Stateless-per-call local LLM wire proxy enforcing all 3 Layer 1 invariants."""

    def __init__(
        self,
        config: WireConfig | None = None,
        *,
        emitter: AsyncTelemetryEmitter | None = None,
    ) -> None:
        self.config = config or WireConfig()
        self.emitter = emitter or AsyncTelemetryEmitter(
            url=self.config.muxd_event_url,
            timeout_s=self.config.telemetry_timeout_s,
            enabled=self.config.telemetry_enabled,
        )

    def _prepare_upstream_headers(
        self,
        route: UpstreamRoute,
        incoming_headers: Mapping[str, str],
    ) -> dict[str, str]:
        out: dict[str, str] = {"Content-Type": "application/json"}
        # Start with route defaults
        for k, v in route.default_headers.items():
            out[k] = v

        # Forward non-hop-by-hop, non-internal client headers
        for k, v in incoming_headers.items():
            low = k.lower()
            if low in _HOP_BY_HOP_HEADERS or low == "accept-encoding":
                continue
            if low.startswith("x-cortex-"):
                continue
            out[k] = v

        # Inject API key from route config/env if client did not supply auth
        has_auth = any(k.lower() in ("authorization", "x-api-key") for k in out)
        if not has_auth:
            key = route.resolved_api_key()
            if key:
                if route.provider == "anthropic":
                    out["x-api-key"] = key
                else:
                    out["Authorization"] = f"Bearer {key}"
        return out

    def _send_upstream(
        self,
        url: str,
        body_bytes: bytes,
        headers: dict[str, str],
        timeout_s: float,
    ) -> tuple[int, dict[str, str], bytes]:
        req = urllib.request.Request(
            url, data=body_bytes, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = int(resp.status)
                resp_headers = dict(resp.headers.items())
                raw = resp.read()
        except urllib.error.HTTPError as err:
            status = int(err.code)
            resp_headers = dict(err.headers.items()) if err.headers else {}
            raw = err.read() if err.fp else str(err).encode("utf-8")

        enc = _header_get(resp_headers, "content-encoding")
        if enc and "gzip" in enc.lower():
            try:
                raw = gzip.decompress(raw)
                resp_headers = {
                    k: v
                    for k, v in resp_headers.items()
                    if k.lower() not in ("content-encoding", "content-length")
                }
            except OSError:
                pass
        return status, resp_headers, raw

    def handle_request(
        self,
        frontend_path: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str] | None = None,
    ) -> WireResponse:
        """Processes a request through Invariants 1, 2, 3 and forwards to upstream."""
        hdrs = dict(headers or {})
        if frontend_path not in SUPPORTED_FRONTENDS:
            err_body = json.dumps(
                {"error": {"message": f"Unsupported endpoint: {frontend_path}"}}
            ).encode("utf-8")
            return WireResponse(
                status_code=404,
                headers={"Content-Type": "application/json"},
                body=err_body,
                route_name="none",
                provider="unknown",
                prefix_sha256="",
            )

        frontend_proto = SUPPORTED_FRONTENDS[frontend_path]
        req_model = _opt_str(payload.get("model"))
        route = resolve_route(frontend_path, req_model, hdrs, self.config.routes)

        # Invariant 1: Typed Opaque-State Envelope filter (verbatim same-provider, strip cross-provider)
        filtered_payload, opaque_res = filter_opaque_state(
            payload,
            target_provider=route.provider,
            target_model=req_model,
        )

        # Invariant 2: Prefix-Stability Canonicalizer (deterministic tools[], immutable system, suffix dynamic ctx)
        dyn_ctx = _header_get(hdrs, "x-cortex-dynamic-context")
        canon = canonicalize_prefix(
            filtered_payload,
            dynamic_context=dyn_ctx,
            protocol=frontend_proto,
        )

        # Invariant 3a: muse-ember-1.1 Reasoning Guard
        role_hint = _header_get(hdrs, "x-cortex-role")
        guarded_payload, eff_reasoning, was_guarded = apply_reasoning_guard(
            canon.payload,
            model=req_model,
            route=route,
            route_role=role_hint,
            protocol=frontend_proto,
            judge_effort=self.config.ember_judge_effort,
            default_effort=self.config.ember_default_effort,
        )

        upstream_url = build_upstream_url(route, frontend_path)
        upstream_headers = self._prepare_upstream_headers(route, hdrs)
        body_bytes = json.dumps(guarded_payload, ensure_ascii=False).encode("utf-8")
        is_stream = bool(guarded_payload.get("stream", False))

        t0 = time.monotonic()
        error_detail: str | None = None
        try:
            status_code, resp_headers, resp_bytes = self._send_upstream(
                upstream_url, body_bytes, upstream_headers, route.timeout_s
            )
        except Exception as exc:  # noqa: BLE001 — return clean 502 and still record telemetry
            status_code = 502
            error_detail = f"upstream_error: {exc}"
            resp_headers = {"Content-Type": "application/json"}
            resp_bytes = json.dumps(
                {"error": {"type": "upstream_error", "message": str(exc)}}
            ).encode("utf-8")
        latency_ms = int((time.monotonic() - t0) * 1000)

        # Parse response metrics & opaque state envelopes
        ctype = (_header_get(resp_headers, "content-type") or "").lower()
        response_opaque: list[OpaqueStateEnvelope] = []
        if "text/event-stream" in ctype or (is_stream and resp_bytes.lstrip().startswith(b"data:")):
            metrics = _extract_sse_metrics(
                frontend_proto, resp_bytes, fallback_model=req_model
            )
        else:
            parsed_resp: dict[str, Any] | None = None
            try:
                raw_obj = json.loads(resp_bytes.decode("utf-8", "replace"))
                if isinstance(raw_obj, dict):
                    parsed_resp = raw_obj
            except ValueError:
                parsed_resp = None
            metrics = extract_response_metrics(
                frontend_proto, parsed_resp, fallback_model=req_model
            )
            if parsed_resp is not None and status_code < 400:
                response_opaque = extract_opaque_envelopes(
                    parsed_resp,
                    provider=route.provider,
                    model=metrics.model or req_model,
                )

        # Invariant 3b: Passive async CanonicalTraceEvent v2 (`llm-call`) emission
        trace_ev = build_llm_call_trace_event(
            frontend_path=frontend_path,
            route=route,
            request_payload=guarded_payload,
            metrics=metrics,
            latency_ms=latency_ms,
            status_code=status_code,
            headers=hdrs,
            prefix_sha256=canon.prefix_sha256,
            opaque_filter=opaque_res,
            response_opaque=response_opaque,
            reasoning_effort=eff_reasoning,
            reasoning_guarded=was_guarded,
            is_stream=is_stream,
            error_detail=error_detail,
            default_node_id=self.config.default_node_id,
            default_silo=self.config.default_silo,
            default_harness=self.config.default_harness,
        )
        self.emitter.emit(trace_ev)

        clean_resp_headers = {
            k: v
            for k, v in resp_headers.items()
            if k.lower() not in _HOP_BY_HOP_HEADERS
        }
        clean_resp_headers.setdefault("Content-Type", "application/json")
        clean_resp_headers["X-Cortex-Wire-Provider"] = route.provider
        clean_resp_headers["X-Cortex-Wire-Prefix-Sha256"] = canon.prefix_sha256

        return WireResponse(
            status_code=status_code,
            headers=clean_resp_headers,
            body=resp_bytes,
            route_name=route.name,
            provider=route.provider,
            prefix_sha256=canon.prefix_sha256,
            telemetry_event=trace_ev,
        )

    def routes_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "name": r.name,
                "provider": r.provider,
                "base_url": r.base_url,
                "protocol": r.protocol,
                "model_prefixes": list(r.model_prefixes),
                "role": r.role,
                "default_reasoning_effort": r.default_reasoning_effort,
                "has_api_key": bool(r.resolved_api_key()),
            }
            for r in self.config.routes
        ]

    def close(self) -> None:
        self.emitter.close()


# ---------------------------------------------------------------------------
# Stdlib ThreadingHTTPServer + Optional FastAPI Adapter
# ---------------------------------------------------------------------------


class WireHTTPServer(ThreadingHTTPServer):
    """Zero-dependency local HTTP/1.1 server for `cortex-wire`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        proxy: WireProxy,
    ) -> None:
        self.proxy = proxy
        super().__init__(server_address, _WireRequestHandler)

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


class _WireRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(
        self, status: int, body: bytes, headers: Mapping[str, str] | None = None
    ) -> None:
        self.send_response(status)
        hdrs = dict(headers or {"Content-Type": "application/json"})
        hdrs["Content-Length"] = str(len(body))
        for k, v in hdrs.items():
            if k.lower() == "transfer-encoding":
                continue
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        proxy: WireProxy = self.server.proxy  # type: ignore[attr-defined]
        if path == "/health":
            body = json.dumps(
                {
                    "ok": True,
                    "service": "cortex-wire",
                    "telemetry": dict(proxy.emitter.stats),
                }
            ).encode("utf-8")
            self._send_bytes(200, body)
            return
        if path == "/v1/routes":
            body = json.dumps({"routes": proxy.routes_summary()}).encode("utf-8")
            self._send_bytes(200, body)
            return
        self._send_bytes(404, b'{"error":{"message":"not found"}}')

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        proxy: WireProxy = self.server.proxy  # type: ignore[attr-defined]
        if path not in SUPPORTED_FRONTENDS:
            self._send_bytes(
                404,
                json.dumps({"error": {"message": f"unknown endpoint: {path}"}}).encode(
                    "utf-8"
                ),
            )
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send_bytes(400, b'{"error":{"message":"invalid Content-Length"}}')
            return
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
        except ValueError as exc:
            self._send_bytes(
                400,
                json.dumps({"error": {"message": f"invalid json: {exc}"}}).encode(
                    "utf-8"
                ),
            )
            return

        res = proxy.handle_request(path, payload, dict(self.headers.items()))
        self._send_bytes(res.status_code, res.body, res.headers)


class _RunningWireServer:
    """Context manager wrapper for a background-threaded `WireHTTPServer`."""

    def __init__(self, server: WireHTTPServer) -> None:
        self.server = server
        self.proxy = server.proxy
        self.base_url = server.base_url
        self._thread = threading.Thread(
            target=server.serve_forever, name="cortex-wire-http", daemon=True
        )

    def start(self) -> "_RunningWireServer":
        self._thread.start()
        return self

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self.proxy.close()

    def __enter__(self) -> "_RunningWireServer":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def start_wire_server(
    config: WireConfig | None = None,
    *,
    proxy: WireProxy | None = None,
) -> _RunningWireServer:
    """Creates a `WireHTTPServer` bound to `(config.host, config.port)` (use `port=0` in tests)."""
    p = proxy or WireProxy(config or WireConfig())
    srv = WireHTTPServer((p.config.host, p.config.port), p)
    return _RunningWireServer(srv)


def create_fastapi_app(proxy: WireProxy | None = None):
    """Returns a FastAPI ASGI app exposing the 3 native `cortex-wire` frontends."""
    from fastapi import FastAPI, Request
    from fastapi.responses import Response

    wire_proxy = proxy or WireProxy()
    app = FastAPI(title="cortex-wire")

    @app.get("/health")
    def _health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "cortex-wire",
            "telemetry": dict(wire_proxy.emitter.stats),
        }

    @app.get("/v1/routes")
    def _routes() -> dict[str, Any]:
        return {"routes": wire_proxy.routes_summary()}

    async def _dispatch(request: Any, frontend_path: str) -> Any:
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
        except Exception as exc:  # noqa: BLE001
            return Response(
                content=json.dumps({"error": {"message": f"invalid json: {exc}"}}),
                status_code=400,
                media_type="application/json",
            )
        res = wire_proxy.handle_request(
            frontend_path, payload, dict(request.headers.items())
        )
        safe_headers = {
            k: v for k, v in res.headers.items() if k.lower() != "content-length"
        }
        return Response(
            content=res.body,
            status_code=res.status_code,
            headers=safe_headers,
        )

    for frontend_path in (
        FRONTEND_MESSAGES,
        FRONTEND_RESPONSES,
        FRONTEND_CHAT_COMPLETIONS,
    ):
        def _make_handler(fpath: str):
            async def _handler(request):
                return await _dispatch(request, fpath)

            # Explicit runtime annotation required because of `from __future__ import annotations`
            # combined with lazy local import of `fastapi.Request`.
            _handler.__annotations__ = {"request": Request, "return": Response}
            _handler.__name__ = f"wire_{fpath.strip('/').replace('/', '_')}"
            return _handler

        app.add_api_route(frontend_path, _make_handler(frontend_path), methods=["POST"])

    return app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m eigen.wire",
        description="Local multi-protocol cortex-wire LLM proxy (127.0.0.1:8789).",
    )
    parser.add_argument("--host", default=DEFAULT_WIRE_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_WIRE_PORT)
    parser.add_argument("--muxd-url", default=DEFAULT_MUXD_EVENT_URL)
    parser.add_argument("--no-telemetry", action="store_true")
    args = parser.parse_args(argv)

    cfg = WireConfig(
        host=args.host,
        port=args.port,
        muxd_event_url=args.muxd_url,
        telemetry_enabled=not args.no_telemetry,
    )
    proxy = WireProxy(cfg)
    srv = WireHTTPServer((cfg.host, cfg.port), proxy)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        proxy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

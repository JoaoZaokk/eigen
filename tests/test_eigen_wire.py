"""Isolated unit & real local-socket HTTP integration tests for ``cortex.eigen.wire``.

All servers bind strictly to ``127.0.0.1:0`` (ephemeral loopback sockets) and any
SQLite verification uses ``tmp_path`` — never touching live ``data/control.db``
or external network endpoints.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from eigen import control_store as ctrlmod
from eigen import wire


# ---------------------------------------------------------------------------
# Helpers: Local mock upstream LLM server & mock cortex-muxd /v1/event sink
# ---------------------------------------------------------------------------


class _MockUpstreamServer:
    """Real loopback HTTP server recording forwarded requests and serving canned responses."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.requests.append(
                        {
                            "path": self.path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "body": body,
                        }
                    )

                if body.get("model") == "grok-error-test":
                    err_out = json.dumps(
                        {"error": {"type": "rate_limit_error", "message": "slow down"}}
                    ).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_out)))
                    self.end_headers()
                    self.wfile.write(err_out)
                    return

                if body.get("stream") and self.path.endswith("/chat/completions"):
                    sse = (
                        'data: {"id":"cmpl_s1","model":"lfm3-1.7b","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"execute_code","arguments":"{\\"code\\":\\"1+1\\"}"}}]}}]}\n\n'
                        'data: {"id":"cmpl_s1","model":"lfm3-1.7b","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":210,"completion_tokens":35,"prompt_tokens_details":{"cached_tokens":100}}}\n\n'
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return

                if self.path.endswith("/messages"):
                    resp = {
                        "id": "msg_test_1",
                        "type": "message",
                        "role": "assistant",
                        "model": body.get("model", "claude-opus-4-6"),
                        "stop_reason": "tool_use",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "checking repo state",
                                "signature": "sig_resp_anthropic_abc",
                            },
                            {"type": "text", "text": "Running pytest now."},
                            {
                                "type": "tool_use",
                                "id": "toolu_01",
                                "name": "Bash",
                                "input": {"command": "pytest -q"},
                            },
                        ],
                        "usage": {
                            "input_tokens": 1500,
                            "output_tokens": 220,
                            "cache_read_input_tokens": 1100,
                            "cache_creation_input_tokens": 120,
                            "output_tokens_details": {"thinking_tokens": 64},
                        },
                    }
                elif self.path.endswith("/responses"):
                    resp = {
                        "id": "resp_test_1",
                        "model": body.get("model", "gpt-5.4"),
                        "output": [
                            {
                                "type": "reasoning",
                                "id": "rs_resp_1",
                                "encrypted_content": "gAAAA_openai_resp_blob",
                                "summary": [{"type": "summary_text", "text": "plan"}],
                            },
                            {
                                "type": "function_call",
                                "id": "fc_1",
                                "call_id": "call_oai_1",
                                "name": "apply_patch",
                                "arguments": "{}",
                            },
                        ],
                        "usage": {
                            "input_tokens": 2400,
                            "output_tokens": 310,
                            "input_tokens_details": {"cached_tokens": 1800},
                            "output_tokens_details": {"reasoning_tokens": 95},
                        },
                    }
                else:
                    # /v1/chat/completions (e.g. muse-ember-1.1 or grok or local)
                    resp = {
                        "id": "chatcmpl_test_1",
                        "model": body.get("model", "muse-ember-1.1"),
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "VERDICT: PASS",
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 950,
                            "completion_tokens": 45,
                            "prompt_tokens_details": {"cached_tokens": 700},
                            "completion_tokens_details": {"reasoning_tokens": 18},
                        },
                    }

                out = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self.srv.server_address
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self._thread.join(timeout=3.0)


class _MockMuxdEventSink:
    """Real loopback HTTP server emulating `cortex-muxd` `POST /v1/event`."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                ev = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.events.append(ev)
                out = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self.srv.server_address
        self.event_url = f"http://{host}:{port}/v1/event"
        self._thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self._thread.join(timeout=3.0)


def _http_post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str] | None = None
) -> tuple[int, dict[str, str], bytes]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST"
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()


# ---------------------------------------------------------------------------
# Invariant 1: Typed Opaque-State Envelope (`OpaqueStateEnvelope`)
# ---------------------------------------------------------------------------


def test_opaque_envelope_same_provider_replays_verbatim():
    anth_sig_block = {
        "type": "thinking",
        "thinking": "internal plan",
        "signature": "EqoBCkYIAxgCKkD_EXACT_BYTES_123",
    }
    anth_redacted = {"type": "redacted_thinking", "data": "REDACTED_OPAQUE_XYZ"}
    anth_wrapped = wire.OpaqueStateEnvelope.wrap(
        kind=wire.OPAQUE_ANTHROPIC_SIGNATURE,
        provider="anthropic",
        model_family="claude-opus-4",
        payload=anth_sig_block,
    )

    payload_anth = {
        "model": "claude-opus-4-6",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    anth_wrapped.to_wire_tag(),
                    anth_redacted,
                    {"type": "text", "text": "Visible answer"},
                ],
            }
        ],
    }
    out_anth, res_anth = wire.filter_opaque_state(
        payload_anth, target_provider="anthropic", target_model="claude-opus-4-6"
    )
    assert out_anth["messages"][0]["content"][0] == anth_sig_block
    assert out_anth["messages"][0]["content"][1] == anth_redacted
    assert out_anth["messages"][0]["content"][2] == {"type": "text", "text": "Visible answer"}
    assert len(res_anth.replayed) == 2
    assert res_anth.stripped == []

    # OpenAI Responses encrypted_content same-provider replay verbatim
    oai_reasoning = {
        "type": "reasoning",
        "id": "rs_01",
        "encrypted_content": "gAAAAAB_EXACT_OPENAI_BLOB",
        "summary": [{"type": "summary_text", "text": "summary"}],
    }
    payload_oai = {
        "model": "gpt-5.4",
        "input": [oai_reasoning, {"role": "user", "content": "next"}],
    }
    out_oai, res_oai = wire.filter_opaque_state(
        payload_oai, target_provider="openai", target_model="gpt-5.4"
    )
    assert out_oai["input"][0] == oai_reasoning
    assert [e.kind for e in res_oai.replayed] == [wire.OPAQUE_OPENAI_ENCRYPTED]
    assert res_oai.stripped == []

    # Google thoughtSignature same-provider replay verbatim
    g_part = {"type": "text", "text": "step 1", "thoughtSignature": "g_sig_exact"}
    payload_g = {"model": "gemini-2.5-pro", "messages": [{"role": "assistant", "content": [g_part]}]}
    out_g, res_g = wire.filter_opaque_state(
        payload_g, target_provider="google", target_model="gemini-2.5-pro"
    )
    assert out_g["messages"][0]["content"][0] == g_part
    assert [e.kind for e in res_g.replayed] == [wire.OPAQUE_GOOGLE_THOUGHT_SIG]


def test_opaque_envelope_cross_provider_and_family_mismatch_strips_cleanly():
    anth_sig_wrapped = wire.OpaqueStateEnvelope.wrap(
        kind=wire.OPAQUE_ANTHROPIC_SIGNATURE,
        provider="anthropic",
        model_family="claude-opus-4",
        payload={"type": "thinking", "thinking": "opus thought", "signature": "sig_opus"},
    ).to_wire_tag()

    mixed_failover = {
        "model": "gpt-5.4",
        "messages": [
            # Assistant turn containing ONLY foreign redacted_thinking -> dropped cleanly (no invalid empty content[])
            {
                "role": "assistant",
                "content": [{"type": "redacted_thinking", "data": "foreign_blob"}],
            },
            # Assistant turn with foreign signature + Google thoughtSignature + visible text + tool_use
            {
                "role": "assistant",
                "content": [
                    anth_sig_wrapped,
                    {"type": "text", "text": "Keeping visible text", "thoughtSignature": "g_foreign"},
                    {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"path": "a.py"}},
                ],
            },
            # Tool result preserved 100%
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "file body"}],
            },
        ],
        "input": [
            {"type": "reasoning", "id": "rs_9", "encrypted_content": "oai_blob"},
            {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
        ],
    }

    # Failing over to Meta (`muse-ember-1.1`): ALL 4 foreign opaque types stripped!
    sanitized, res = wire.filter_opaque_state(
        mixed_failover, target_provider="meta", target_model="muse-ember-1.1"
    )
    assert res.replayed == []
    assert {e.kind for e in res.stripped} == wire.OPAQUE_KINDS

    # Empty opaque-only assistant message was removed; remaining 2 messages keep visible text & tool_result
    assert len(sanitized["messages"]) == 2
    asst_blocks = sanitized["messages"][0]["content"]
    assert asst_blocks == [
        {"type": "text", "text": "Keeping visible text"},
        {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"path": "a.py"}},
    ]
    assert sanitized["messages"][1]["content"] == [
        {"type": "tool_result", "tool_use_id": "tu_1", "content": "file body"}
    ]
    # OpenAI encrypted_content item stripped while function_call_output preserved
    assert sanitized["input"] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
    ]

    # Same provider (`anthropic`) but DIFFERENT model_family (`claude-sonnet-4` != `claude-opus-4`) -> stripped!
    family_payload = {
        "model": "claude-sonnet-4-5",
        "messages": [
            {
                "role": "assistant",
                "content": [anth_sig_wrapped, {"type": "text", "text": "visible"}],
            }
        ],
    }
    fam_out, fam_res = wire.filter_opaque_state(
        family_payload, target_provider="anthropic", target_model="claude-sonnet-4-5"
    )
    assert fam_out["messages"][0]["content"] == [{"type": "text", "text": "visible"}]
    assert [e.kind for e in fam_res.stripped] == [wire.OPAQUE_ANTHROPIC_SIGNATURE]


def test_extract_opaque_envelopes_hashes_only_in_telemetry():
    resp = {
        "content": [
            {"type": "thinking", "thinking": "secret", "signature": "RAW_SIGNATURE_DO_NOT_LEAK"},
            {"type": "redacted_thinking", "data": "RAW_REDACTED_DO_NOT_LEAK"},
            {"type": "text", "text": "ok"},
        ]
    }
    envs = wire.extract_opaque_envelopes(resp, provider="anthropic", model="claude-opus-4-6")
    assert len(envs) == 2
    assert envs[0].model_family == "claude-opus-4"
    summaries = json.dumps([e.telemetry_summary() for e in envs])
    assert "RAW_SIGNATURE_DO_NOT_LEAK" not in summaries
    assert "RAW_REDACTED_DO_NOT_LEAK" not in summaries
    assert all(len(e.sha256) == 64 and e.byte_len > 0 for e in envs)


# ---------------------------------------------------------------------------
# Invariant 2: Prefix-Stability Canonicalizer (`canonicalize_prefix`)
# ---------------------------------------------------------------------------


def test_canonicalize_prefix_sorts_tools_and_preserves_immutable_system_with_suffix():
    system_blocks = [
        {"type": "text", "text": "Strict immutable system prompt.  \n", "cache_control": {"type": "ephemeral"}}
    ]
    tools_order_a = [
        {"name": "Write", "description": "write file", "input_schema": {"type": "object"}},
        {"name": "Bash", "description": "run cmd", "input_schema": {"type": "object"}},
        {"name": "Read", "description": "read file", "input_schema": {"type": "object"}},
    ]
    tools_order_b = [tools_order_a[1], tools_order_a[2], tools_order_a[0]]

    req_a = {
        "model": "claude-opus-4-6",
        "system": system_blocks,
        "tools": tools_order_a,
        "messages": [
            {"role": "user", "content": "First turn"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "done"}]},
        ],
    }
    req_b = {
        **req_a,
        "tools": tools_order_b,
        "_cortex_dynamic_context": "[CORTEX GUARD] EROFS /mnt/ssd-sata",
    }

    c_a = wire.canonicalize_prefix(req_a, protocol="messages")
    c_b = wire.canonicalize_prefix(
        req_b,
        dynamic_context="[CORTEX MEMÓRIA] Nunca usar git add -A",
        protocol="messages",
    )

    # 1. Deterministic alphabetical tool sorting across permutations
    assert c_a.tools_sorted_names == ("Bash", "Read", "Write")
    assert c_b.tools_sorted_names == ("Bash", "Read", "Write")

    # 2. Byte-immutable system prefix & identical prefix_sha256 despite shuffled tools + dynamic context!
    assert c_a.payload["system"] == system_blocks
    assert c_b.payload["system"] == system_blocks
    assert c_a.prefix_sha256 == c_b.prefix_sha256

    # 3. Dynamic context stripped from top-level and appended strictly as suffix on LAST user/tool turn
    assert "_cortex_dynamic_context" not in c_b.payload
    assert c_b.payload["messages"][0]["content"] == "First turn"  # earlier turn untouched!
    last_content = c_b.payload["messages"][-1]["content"]
    assert last_content[0] == {"type": "tool_result", "tool_use_id": "tu_1", "content": "done"}
    assert last_content[-1]["type"] == "text"
    assert "[CORTEX GUARD] EROFS /mnt/ssd-sata" in last_content[-1]["text"]
    assert "[CORTEX MEMÓRIA] Nunca usar git add -A" in last_content[-1]["text"]

    # Also verify OpenAI Chat Completions tool sorting + leading system immutability + `role="tool"` suffix
    chat_req = {
        "model": "muse-ember-1.1",
        "tools": [
            {"type": "function", "function": {"name": "zebra", "parameters": {}}},
            {"type": "function", "function": {"name": "alpha", "parameters": {}}},
        ],
        "messages": [
            {"role": "system", "content": "Exact system prefix  "},
            {"role": "user", "content": "run check"},
            {"role": "tool", "tool_call_id": "tc_1", "content": "exit 0"},
        ],
    }
    c_chat = wire.canonicalize_prefix(
        chat_req, dynamic_context="[CORTEX MEMÓRIA] regra X", protocol="chat_completions"
    )
    assert c_chat.tools_sorted_names == ("alpha", "zebra")
    assert c_chat.payload["messages"][0]["content"] == "Exact system prefix  "
    assert c_chat.payload["messages"][-1]["content"] == "exit 0\n\n[CORTEX MEMÓRIA] regra X"

    # Also verify OpenAI Responses API `instructions` immutability + `function_call_output` suffix
    resp_req = {
        "model": "gpt-5.4",
        "instructions": "Exact instructions.",
        "tools": [
            {"type": "function", "name": "z_tool"},
            {"type": "function", "name": "a_tool"},
        ],
        "input": [
            {"role": "user", "content": "hello"},
            {"type": "function_call_output", "call_id": "c1", "output": "res"},
        ],
    }
    c_resp = wire.canonicalize_prefix(
        resp_req, dynamic_context="[CORTEX MEMÓRIA] tip", protocol="responses"
    )
    assert c_resp.tools_sorted_names == ("a_tool", "z_tool")
    assert c_resp.payload["instructions"] == "Exact instructions."
    assert c_resp.payload["input"][-1]["output"] == "res\n\n[CORTEX MEMÓRIA] tip"


# ---------------------------------------------------------------------------
# Invariant 3a: `muse-ember-1.1` Reasoning Guard
# ---------------------------------------------------------------------------


def test_muse_ember_reasoning_guard_defaults_and_preserves_explicit():
    judge_route = wire.UpstreamRoute(
        name="meta-judge",
        provider="meta",
        base_url="https://api.meta.ai/v1",
        protocol="chat_completions",
        model_prefixes=("muse-ember",),
        role="judge",
    )

    # 1. Judge/router route without reasoning_effort -> enforces "low" (never Meta's "max" default!)
    out_j, eff_j, guarded_j = wire.apply_reasoning_guard(
        {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": "grade diff"}]},
        route=judge_route,
        protocol="chat_completions",
    )
    assert guarded_j is True
    assert eff_j == "low"
    assert out_j["reasoning_effort"] == "low"

    # 2. General route without reasoning_effort -> enforces explicit "medium" (never unset "max")
    out_g, eff_g, guarded_g = wire.apply_reasoning_guard(
        {"model": "meta/muse-ember-1.1:free", "messages": []},
        route_role="general",
        protocol="chat_completions",
    )
    assert guarded_g is True
    assert eff_g == "medium"
    assert out_g["reasoning_effort"] == "medium"

    # 3. Explicit caller reasoning_effort="high" is respected untouched
    out_exp, eff_exp, guarded_exp = wire.apply_reasoning_guard(
        {"model": "muse-ember-1.1", "reasoning_effort": "high", "messages": []},
        route=judge_route,
        protocol="chat_completions",
    )
    assert guarded_exp is False
    assert eff_exp == "high"
    assert out_exp["reasoning_effort"] == "high"

    # 4. Responses protocol sets `reasoning.effort`
    out_r, eff_r, guarded_r = wire.apply_reasoning_guard(
        {"model": "muse-ember-1.1", "input": "route this"},
        route_role="router",
        protocol="responses",
    )
    assert guarded_r is True
    assert eff_r == "low"
    assert out_r["reasoning"] == {"effort": "low"}

    # 5. Non-Ember models are NOT modified
    out_cc, eff_cc, guarded_cc = wire.apply_reasoning_guard(
        {"model": "claude-opus-4-6", "messages": []},
        route_role="judge",
        protocol="messages",
    )
    assert guarded_cc is False
    assert eff_cc is None
    assert "reasoning_effort" not in out_cc


# ---------------------------------------------------------------------------
# Full Local-Socket HTTP Integration Tests (All 3 Frontends + Telemetry + DB)
# ---------------------------------------------------------------------------


def test_wire_http_all_3_frontends_end_to_end_and_control_db_ingest(tmp_path: Path):
    upstream = _MockUpstreamServer()
    muxd = _MockMuxdEventSink()

    routes = (
        wire.UpstreamRoute(
            name="anthropic",
            provider="anthropic",
            base_url=upstream.base_url,
            protocol="messages",
            model_prefixes=("claude-",),
            api_key="sk-ant-test-secret-00000000000000000000",
            default_headers={"anthropic-version": "2023-06-01"},
        ),
        wire.UpstreamRoute(
            name="openai",
            provider="openai",
            base_url=f"{upstream.base_url}/v1",
            protocol="responses",
            model_prefixes=("gpt-",),
            api_key="sk-proj-" + "test-secret-0000000000000000000",
        ),
        wire.UpstreamRoute(
            name="meta-judge",
            provider="meta",
            base_url=f"{upstream.base_url}/v1",
            protocol="chat_completions",
            model_prefixes=("muse-ember",),
            api_key="meta-secret-key",
            role="judge",
        ),
        wire.UpstreamRoute(
            name="local-vllm",
            provider="local",
            base_url=f"{upstream.base_url}/v1",
            protocol="chat_completions",
            model_prefixes=("lfm3",),
        ),
    )

    cfg = wire.WireConfig(
        host="127.0.0.1",
        port=0,
        routes=routes,
        muxd_event_url=muxd.event_url,
        telemetry_enabled=True,
    )

    try:
        with wire.start_wire_server(cfg) as srv:
            # 0. /health and /v1/routes never leak API keys
            with urllib.request.urlopen(f"{srv.base_url}/health", timeout=3.0) as r_h:
                assert json.loads(r_h.read())["ok"] is True
            with urllib.request.urlopen(f"{srv.base_url}/v1/routes", timeout=3.0) as r_rt:
                routes_raw = r_rt.read().decode("utf-8")
                assert "sk-ant-test-secret" not in routes_raw
                assert "meta-secret-key" not in routes_raw
                assert len(json.loads(routes_raw)["routes"]) == 4

            ctx_headers = {
                "X-Cortex-Session-Id": "sess-wire-e2e",
                "X-Cortex-Harness": "claude-code",
                "X-Cortex-Cwd": str(tmp_path),
                "X-Cortex-Objetivo-Id": "obj-wire-1",
                "X-Cortex-Step-Idx": "3",
                "X-Cortex-Recipe-Sha256": "a" * 64,
                "X-Cortex-Scaffold-Level": "L1",
                "X-Cortex-Dynamic-Context": "[CORTEX MEMÓRIA] Regra de teste",
            }

            # 1. Frontend 1: POST /v1/messages (Anthropic) — verbatim same-provider opaque + sorted tools + action
            status1, hdrs1, raw1 = _http_post_json(
                f"{srv.base_url}/v1/messages",
                {
                    "model": "claude-opus-4-6",
                    "system": "Exact immutable system.",
                    "tools": [{"name": "Write"}, {"name": "Bash"}],
                    "messages": [
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "t", "signature": "sig_same_prov"},
                                {"type": "text", "text": "prev"},
                            ],
                        },
                        {"role": "user", "content": "run tests"},
                    ],
                },
                headers=ctx_headers,
            )
            assert status1 == 200
            assert hdrs1["x-cortex-wire-provider"] == "anthropic"
            assert json.loads(raw1)["stop_reason"] == "tool_use"
            fwd1 = upstream.requests[0]
            assert fwd1["path"] == "/v1/messages"
            assert fwd1["headers"]["x-api-key"] == "sk-ant-test-secret-00000000000000000000"
            assert [t["name"] for t in fwd1["body"]["tools"]] == ["Bash", "Write"]
            assert fwd1["body"]["system"] == "Exact immutable system."
            assert fwd1["body"]["messages"][0]["content"][0]["signature"] == "sig_same_prov"
            assert fwd1["body"]["messages"][-1]["content"].endswith("[CORTEX MEMÓRIA] Regra de teste")

            # 2. Frontend 2: POST /v1/responses (OpenAI) — strips foreign Anthropic opaque, keeps OpenAI encrypted_content
            status2, hdrs2, raw2 = _http_post_json(
                f"{srv.base_url}/v1/responses",
                {
                    "model": "gpt-5.4",
                    "instructions": "Codex instructions.",
                    "input": [
                        {"type": "redacted_thinking", "data": "foreign_anth_blob"},
                        {"type": "reasoning", "id": "rs_keep", "encrypted_content": "oai_exact"},
                        {"role": "user", "content": "patch file"},
                    ],
                },
                headers={**ctx_headers, "X-Cortex-Harness": "codex"},
            )
            assert status2 == 200
            assert hdrs2["x-cortex-wire-provider"] == "openai"
            assert json.loads(raw2)["output"][1]["name"] == "apply_patch"
            fwd2 = upstream.requests[1]
            assert fwd2["path"] == "/v1/responses"
            assert len(fwd2["body"]["input"]) == 2  # foreign Anthropic redacted_thinking stripped!
            assert fwd2["body"]["input"][0]["encrypted_content"] == "oai_exact"

            # 3. Frontend 3: POST /v1/chat/completions (Meta muse-ember-1.1 judge) — enforces reasoning_effort="low", strips foreign opaque, no_action
            status3, hdrs3, raw3 = _http_post_json(
                f"{srv.base_url}/v1/chat/completions",
                {
                    "model": "muse-ember-1.1",
                    "messages": [
                        {"role": "system", "content": "Judge rubric."},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "anth", "signature": "sig_drop"},
                                {"type": "text", "text": "trace summary", "thoughtSignature": "g_drop"},
                            ],
                        },
                        {"role": "user", "content": "evaluate"},
                    ],
                },
                headers={**ctx_headers, "X-Cortex-Harness": "opencode"},
            )
            assert status3 == 200
            assert hdrs3["x-cortex-wire-provider"] == "meta"
            assert json.loads(raw3)["choices"][0]["message"]["content"] == "VERDICT: PASS"
            fwd3 = upstream.requests[2]
            assert fwd3["path"] == "/v1/chat/completions"
            assert fwd3["body"]["reasoning_effort"] == "low"
            assert fwd3["body"]["messages"][0]["content"] == "Judge rubric."
            assert fwd3["body"]["messages"][1]["content"] == [{"type": "text", "text": "trace summary"}]

            # 4. Streaming SSE passthrough + SSE telemetry extraction on local vLLM/LFM3 route
            status4, hdrs4, raw4 = _http_post_json(
                f"{srv.base_url}/v1/chat/completions",
                {
                    "model": "lfm3-1.7b",
                    "stream": True,
                    "messages": [{"role": "user", "content": "compute 1+1"}],
                },
                headers={**ctx_headers, "X-Cortex-Harness": "eigen-bwrap"},
            )
            assert status4 == 200
            assert "text/event-stream" in hdrs4["content-type"]
            assert b"execute_code" in raw4

            # Flush async telemetry worker and verify all 4 CanonicalTraceEvent v2 payloads arrived at /v1/event
            assert srv.proxy.emitter.flush(timeout=5.0)
            assert srv.proxy.emitter.stats["sent"] == 4
            assert len(muxd.events) == 4

            ev1, ev2, ev3, ev4 = muxd.events
            for ev in muxd.events:
                assert ev["event_type"] == "llm-call"
                assert ev["schema_version"] == 2
                assert ev["session_id"] == "sess-wire-e2e"
                assert ev["objetivo_id"] == "obj-wire-1"
                assert ev["step_idx"] == 3
                assert ev["recipe_sha256"] == "a" * 64
                assert ev["scaffold_level"] == "L1"
                assert isinstance(ev["latency_ms"], int) and ev["latency_ms"] >= 0
                assert ctrlmod.clean_event_id(ev["event_id"]) == ev["event_id"]

            # Anthropic action turn
            assert ev1["provider"] == "anthropic"
            assert ev1["turn_kind"] == "action"
            assert ev1["tool_name"] == "Bash"
            assert ev1["input_tokens"] == 1500
            assert ev1["output_tokens"] == 220
            assert ev1["cache_read_tokens"] == 1100
            assert ev1["cache_creation_tokens"] == 120
            assert ev1["reasoning_tokens"] == 64
            assert "sig_resp_anthropic_abc" not in json.dumps(ev1)

            # OpenAI action turn
            assert ev2["provider"] == "openai"
            assert ev2["turn_kind"] == "action"
            assert ev2["tool_name"] == "apply_patch"
            assert ev2["input_tokens"] == 2400
            assert ev2["cache_read_tokens"] == 1800
            assert ev2["reasoning_tokens"] == 95
            assert len(ev2["raw_payload"]["opaque_stripped"]) == 1
            assert len(ev2["raw_payload"]["opaque_replayed"]) == 1

            # Meta muse-ember-1.1 no_action turn with reasoning guard
            assert ev3["provider"] == "meta"
            assert ev3["turn_kind"] == "no_action"
            assert ev3["effort"] == "low"
            assert ev3["raw_payload"]["reasoning_guarded"] is True
            assert ev3["input_tokens"] == 950
            assert ev3["output_tokens"] == 45
            assert ev3["cache_read_tokens"] == 700
            assert ev3["reasoning_tokens"] == 18

            # Streaming SSE local LFM3 action turn
            assert ev4["provider"] == "local"
            assert ev4["turn_kind"] == "action"
            assert ev4["tool_name"] == "execute_code"
            assert ev4["input_tokens"] == 210
            assert ev4["output_tokens"] == 35
            assert ev4["cache_read_tokens"] == 100

            # Cross-layer compatibility: ingest every emitted v2 event into isolated tmp_path control.db!
            con = ctrlmod.connect_control(tmp_path / "control.db")
            try:
                for ev in muxd.events:
                    rec = ctrlmod.record_trace_event(
                        con,
                        session_id=ev["session_id"],
                        event_type=ev["event_type"],
                        silo=ev["silo"],
                        node_id=ev["node_id"],
                        harness=ev["harness"],
                        cwd=ev["cwd"],
                        model=ev.get("model"),
                        effort=ev.get("effort"),
                        tool_name=ev.get("tool_name"),
                        prompt_text=ev.get("prompt_text"),
                        assistant_text=ev.get("assistant_text"),
                        is_error=ev["is_error"],
                        raw_payload=ev["raw_payload"],
                        ts=ev["ts"],
                        event_id=ev["event_id"],
                        schema_version=ev["schema_version"],
                        provider=ev.get("provider"),
                        objetivo_id=ev.get("objetivo_id"),
                        step_idx=ev.get("step_idx"),
                        recipe_sha256=ev.get("recipe_sha256"),
                        scaffold_level=ev.get("scaffold_level"),
                        turn_kind=ev.get("turn_kind"),
                        input_tokens=ev.get("input_tokens"),
                        output_tokens=ev.get("output_tokens"),
                        cache_read_tokens=ev.get("cache_read_tokens"),
                        cache_creation_tokens=ev.get("cache_creation_tokens"),
                        reasoning_tokens=ev.get("reasoning_tokens"),
                        latency_ms=ev.get("latency_ms"),
                        trace_class=ev.get("trace_class"),
                    )
                    assert rec["inserted"] is True
                    assert rec["schema_version"] == 2
                n_stored = con.execute(
                    "SELECT COUNT(*) FROM trace_events WHERE event_type='llm-call' AND schema_version=2"
                ).fetchone()[0]
                assert n_stored == 4
            finally:
                con.close()
    finally:
        upstream.close()
        muxd.close()


def test_wire_never_fails_llm_call_when_muxd_unreachable():
    upstream = _MockUpstreamServer()
    cfg = wire.WireConfig(
        host="127.0.0.1",
        port=0,
        routes=(
            wire.UpstreamRoute(
                name="meta",
                provider="meta",
                base_url=f"{upstream.base_url}/v1",
                protocol="chat_completions",
                model_prefixes=("muse-ember",),
            ),
        ),
        # Port 1 on loopback is guaranteed closed -> connection refused
        muxd_event_url="http://127.0.0.1:1/v1/event",
        telemetry_enabled=True,
        telemetry_timeout_s=0.3,
    )
    try:
        with wire.start_wire_server(cfg) as srv:
            t0 = time.monotonic()
            status, _, raw = _http_post_json(
                f"{srv.base_url}/v1/chat/completions",
                {
                    "model": "muse-ember-1.1",
                    "messages": [{"role": "user", "content": "ping"}],
                },
            )
            elapsed = time.monotonic() - t0
            assert status == 200
            assert json.loads(raw)["choices"][0]["message"]["content"] == "VERDICT: PASS"
            assert elapsed < 1.5
            assert srv.proxy.emitter.flush(timeout=3.0)
            assert srv.proxy.emitter.stats["failed"] == 1
            assert srv.proxy.emitter.stats["sent"] == 0
    finally:
        upstream.close()


def test_wire_fastapi_adapter_smoke():
    from fastapi.testclient import TestClient

    upstream = _MockUpstreamServer()
    muxd = _MockMuxdEventSink()
    cfg = wire.WireConfig(
        routes=(
            wire.UpstreamRoute(
                name="anthropic",
                provider="anthropic",
                base_url=upstream.base_url,
                protocol="messages",
                model_prefixes=("claude-",),
            ),
        ),
        muxd_event_url=muxd.event_url,
        telemetry_enabled=True,
    )
    proxy = wire.WireProxy(cfg)
    try:
        app = wire.create_fastapi_app(proxy)
        client = TestClient(app)
        assert client.get("/health").json()["ok"] is True
        r = client.post(
            "/v1/messages",
            json={
                "model": "claude-opus-4-6",
                "system": "sys",
                "tools": [{"name": "Z"}, {"name": "A"}],
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.json()["stop_reason"] == "tool_use"
        assert [t["name"] for t in upstream.requests[0]["body"]["tools"]] == ["A", "Z"]
        assert proxy.emitter.flush(timeout=3.0)
        assert len(muxd.events) == 1
        assert muxd.events[0]["event_type"] == "llm-call"
    finally:
        proxy.close()
        upstream.close()
        muxd.close()


def test_wire_upstream_error_and_xai_routing_preserves_status_and_emits_error_telemetry():
    import urllib.error

    upstream = _MockUpstreamServer()
    muxd = _MockMuxdEventSink()
    cfg = wire.WireConfig(
        host="127.0.0.1",
        port=0,
        routes=(
            wire.UpstreamRoute(
                name="xai",
                provider="xai",
                base_url=f"{upstream.base_url}/v1",
                protocol="chat_completions",
                model_prefixes=("grok-",),
                api_key="xai-secret-test-key",
            ),
        ),
        muxd_event_url=muxd.event_url,
        telemetry_enabled=True,
    )
    try:
        with wire.start_wire_server(cfg) as srv:
            req = urllib.request.Request(
                f"{srv.base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "grok-error-test",
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5.0)
            assert exc_info.value.code == 429
            err_body = json.loads(exc_info.value.read().decode("utf-8"))
            assert err_body["error"]["type"] == "rate_limit_error"

            assert srv.proxy.emitter.flush(timeout=3.0)
            assert len(muxd.events) == 1
            ev = muxd.events[0]
            assert ev["provider"] == "xai"
            assert ev["event_type"] == "llm-call"
            assert ev["is_error"] is True
            assert ev["trace_class"] == "llm_error"
            assert ev["raw_payload"]["status_code"] == 429
            assert "xai-secret-test-key" not in json.dumps(ev)
    finally:
        upstream.close()
        muxd.close()


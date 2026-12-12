#!/usr/bin/env python3
"""Mission #185 — Full 12-Arm Claude 5.5 (Haiku/Sonnet/Opus x low/medium/high/max) + Trace-Transfer Benchmark.

Stage 1:
  - 6 real non-trivial projects (`66` hidden bwrap oracle cases):
      * Train/Experience split (PRJ1..PRJ4, 42 cases):
          PRJ1_rs_rle_codec_cli (Rust CLI, 10 cases)
          PRJ2_rs_kv_wal_store  (Rust CLI, 10 cases)
          PRJ3_py_tx_wal_multifile (2-file Python CRC32 WAL, 11 cases)
          PRJ4_py_mini_sql_engine  (2-file Python SQL planner/exec, 11 cases)
      * Strictly HELD-OUT eval split (PRJ5..PRJ6, 24 cases):
          PRJ5_rs_cron_matcher_cli (Rust CLI, 12 cases)
          PRJ6_rs_expr_calc_cli    (Rust CLI, 12 cases)
  - All 12 Claude 5.5 arms: {haiku-5-5, sonnet-5-5, opus-5-5} x {low, medium, high, max}
    + LAN `qwen4-35b-lan3090` baseline across all 6 projects!
  - Live Anti-Spoofing (4 registered models + 4 real spoof attacks + 4 genuine controls).
  - 3-Level AutoCalib (L0_silent vs L1_on_error vs L2_self_ssd) across Haiku/Sonnet/Opus -> isolated DB.

Stage 2:
  - Cleans all winning Opus 5.5 + Sonnet 5.5 trajectories via `cortex.eigen.trace_cleaner` + `splitter`,
    exporting 4-bucket JSONL files + `opd_sft_dataset.jsonl` (strictly Train-only, zero PRJ5/PRJ6 leakage!)
    + `projects_manifest.json` for `@spec-trainer` Stage 2B (LFM3-1.7B GPU 0 LoRA).
  - Stage 2A Live Trace-Transfer BEFORE vs AFTER on `claude-haiku-5-5 (low)` AND `qwen4-35b-lan3090`:
      (i) Strictly HELD-OUT PRJ5..PRJ6 using Train-only (PRJ1..PRJ4) Opus/Sonnet runbook (zero target leakage!).
      (ii) Same-Project code-free structural runbook distilled from Opus 5.5 winning traces on failed tasks!

Strict safety invariants:
  - CPU ONLY (`CUDA_VISIBLE_DEVICES=""`), ZERO GPU 0/1, Colab, or live `cortex/data/` touch.
  - Loads `ANTHROPIC_API_KEY` solely from `~/.config/eigen/secrets.env` (0600); ZERO key logging/serialization.
  - Hard USD circuit-breaker at `<= $35.00` cumulative estimated spend.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import concurrent.futures
import json
import re
import resource
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

CORTEX_ROOT = Path(".")
EIGEN_SPEC_ROOT = Path(".")
if str(CORTEX_ROOT) not in sys.path:
    sys.path.insert(0, str(CORTEX_ROOT))

from eigen import control_store as control as ctrlmod
from eigen.autocalib import (
    EndpointFingerprint,
    SCAFFOLD_L0_SILENT,
    SCAFFOLD_L1_ON_ERROR,
    SCAFFOLD_L2_SELF_SSD,
    calibrate_scaffold_for_model,
    calibrate_task_suite,
    compare_fingerprints,
    detect_spoof,
    fingerprint_endpoint,
    load_calibrated_profiles,
    lookup_calibrated_profile,
    save_calibrated_profile,
)
from eigen.runner import CodeRunner, RunnerConfig
from eigen.sandbox import SandboxConfig, require_bwrap, run_sandboxed
from eigen.splitter import (
    BUCKET_CLEAN_ORACLE,
    BUCKET_ORGANIC_RECOVERED,
    BUCKET_QUARANTINE_FORENSIC,
    BUCKET_SCAFFOLD_STRIP_PAIRS,
    split_traces,
)
from eigen.trace_cleaner import TraceCleanConfig, clean_trace_events
from eigen.verify import screen_lesson
from scripts.bench_porting_transfer import (
    IMMUTABLE_PORTING_SYSTEM_PROMPT,
    RUST_SANDBOX_LIMITS,
    build_porting_apps,
)
from scripts.eigen_live_providers import (
    LiveWireEnv,
    discover_live_models,
)

SECRETS_ENV_PATH = Path.home() / ".config/eigen/secrets.env"
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_RESULTS_DIR = EIGEN_SPEC_ROOT / "results"
DEFAULT_TRACES_DIR = DEFAULT_RESULTS_DIR / "claude55_clean_traces"
DEFAULT_BUDGET_USD = 35.00

CLAUDE_MODELS: tuple[str, ...] = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
EFFORT_TIERS: tuple[str, ...] = ("low", "medium", "high", "max")

# Official Anthropic Claude 5.5 list pricing (USD per 1M tokens, prompts <= 100K)
ANTHROPIC_PRICING_PER_M: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {
        "input": 0.10,
        "cache_write_5m": 0.125,
        "cache_read": 0.01,
        "output": 0.50,
    },
    "claude-sonnet-5-5": {
        "input": 2.00,
        "cache_write_5m": 2.50,
        "cache_read": 0.10,
        "output": 10.00,
    },
    "claude-opus-5-5": {
        "input": 4.00,
        "cache_write_5m": 5.00,
        "cache_read": 0.20,
        "output": 20.00,
    },
}

_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)


class BudgetExceededError(RuntimeError):
    """Hard USD cap circuit breaker."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _peak_rss_mib() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmHWM:"):
                return round(int(ln.split()[1]) / 1024.0, 2)
    except (OSError, ValueError, IndexError):
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _load_anthropic_api_key(path: Path = SECRETS_ENV_PATH) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing secrets file: {path}")
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        if "=" in s:
            k, v = s.split("=", 1)
            if k.strip() == "ANTHROPIC_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError(f"ANTHROPIC_API_KEY not found in {path}")


def estimate_anthropic_cost_usd(
    model: str,
    *,
    input_tokens: int,
    cache_creation_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
) -> float:
    rates = ANTHROPIC_PRICING_PER_M.get(model) or ANTHROPIC_PRICING_PER_M["claude-opus-5-5"]
    return (
        max(0, int(input_tokens)) * rates["input"]
        + max(0, int(cache_creation_tokens)) * rates["cache_write_5m"]
        + max(0, int(cache_read_tokens)) * rates["cache_read"]
        + max(0, int(output_tokens)) * rates["output"]
    ) / 1_000_000.0


class BudgetLedger:
    """Thread-safe cumulative USD spend tracker with hard circuit breaker."""

    def __init__(self, hard_cap_usd: float = DEFAULT_BUDGET_USD) -> None:
        self.hard_cap_usd = float(hard_cap_usd)
        self.total_cost_usd = 0.0
        self.total_calls = 0
        self.by_model: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def check_before_call(self, label: str = "") -> None:
        with self._lock:
            if self.total_cost_usd >= self.hard_cap_usd:
                raise BudgetExceededError(
                    f"Hard USD cap reached (${self.total_cost_usd:.4f} >= ${self.hard_cap_usd:.2f}) before {label}"
                )

    def record(
        self,
        model: str,
        *,
        input_tokens: int,
        cache_creation_tokens: int,
        cache_read_tokens: int,
        output_tokens: int,
        thinking_tokens: int,
        latency_ms: int,
    ) -> float:
        cost = estimate_anthropic_cost_usd(
            model,
            input_tokens=input_tokens,
            cache_creation_tokens=cache_creation_tokens,
            cache_read_tokens=cache_read_tokens,
            output_tokens=output_tokens,
        )
        with self._lock:
            self.total_cost_usd += cost
            self.total_calls += 1
            b = self.by_model.setdefault(
                model,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "cache_creation_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "cost_usd": 0.0,
                    "total_latency_ms": 0,
                },
            )
            b["calls"] += 1
            b["input_tokens"] += int(input_tokens)
            b["cache_creation_tokens"] += int(cache_creation_tokens)
            b["cache_read_tokens"] += int(cache_read_tokens)
            b["output_tokens"] += int(output_tokens)
            b["thinking_tokens"] += int(thinking_tokens)
            b["cost_usd"] = round(b["cost_usd"] + cost, 6)
            b["total_latency_ms"] += int(latency_ms)
        return cost

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hard_cap_usd": self.hard_cap_usd,
                "total_cost_usd": round(self.total_cost_usd, 6),
                "remaining_usd": round(max(0.0, self.hard_cap_usd - self.total_cost_usd), 6),
                "total_calls": self.total_calls,
                "by_model": json.loads(json.dumps(self.by_model)),
                "pricing_per_m_usd": ANTHROPIC_PRICING_PER_M,
            }


class AnthropicMessagesClient:
    """Zero-leak thread-safe native Anthropic Messages API client with adaptive thinking & prompt caching."""

    def __init__(self, api_key: str, ledger: BudgetLedger, *, timeout_s: float = 240.0, max_retries: int = 3) -> None:
        self._api_key = api_key
        self.ledger = ledger
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def __repr__(self) -> str:
        return f"AnthropicMessagesClient(calls={self.ledger.total_calls}, spent=${self.ledger.total_cost_usd:.4f})"

    def post_messages(self, payload: dict[str, Any], *, tag: str = "") -> tuple[int, dict[str, Any], int, float]:
        self.ledger.check_before_call(tag or str(payload.get("model", "")))
        hdrs = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        data = json.dumps(payload).encode("utf-8")
        last_code, last_obj, last_ms = 0, {"error": "uninitialized"}, 0
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            req = urllib.request.Request(ANTHROPIC_BASE_URL, data=data, headers=hdrs, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                    ms = int((time.monotonic() - t0) * 1000)
                    u = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                    out_det = u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), dict) else {}
                    cost = self.ledger.record(
                        str(payload.get("model", "")),
                        input_tokens=int(u.get("input_tokens") or 0),
                        cache_creation_tokens=int(u.get("cache_creation_input_tokens") or 0),
                        cache_read_tokens=int(u.get("cache_read_input_tokens") or 0),
                        output_tokens=int(u.get("output_tokens") or 0),
                        thinking_tokens=int(out_det.get("thinking_tokens") or 0),
                        latency_ms=ms,
                    )
                    return resp.status, obj, ms, cost
            except urllib.error.HTTPError as exc:
                ms = int((time.monotonic() - t0) * 1000)
                raw = exc.read().decode("utf-8", errors="replace")
                try:
                    obj = json.loads(raw)
                except ValueError:
                    obj = {"error": raw[:300]}
                last_code, last_obj, last_ms = exc.code, obj, ms
                if exc.code in (429, 500, 502, 503, 529) and attempt < self.max_retries:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                return last_code, last_obj, last_ms, 0.0
            except Exception as exc:  # noqa: BLE001
                ms = int((time.monotonic() - t0) * 1000)
                last_code, last_obj, last_ms = 0, {"error": str(exc)}, ms
                if attempt < self.max_retries and ms < 40_000:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                return last_code, last_obj, last_ms, 0.0
        return last_code, last_obj, last_ms, 0.0

    def as_openai_caller(
        self,
        real_model: str,
        *,
        effort: str = "low",
        use_adaptive_thinking: bool = True,
        enable_cache: bool = True,
    ) -> Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]:
        raw_asst_blocks: dict[str, list[dict[str, Any]]] = {}

        def call(oa_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            sys_parts: list[str] = []
            anth_msgs: list[dict[str, Any]] = []
            for m in oa_payload.get("messages") or []:
                role = str(m.get("role") or "user")
                content = m.get("content")
                if role == "system":
                    if isinstance(content, str) and content.strip():
                        sys_parts.append(content)
                    continue
                if role == "assistant":
                    tcs = m.get("tool_calls") or []
                    if tcs and str(tcs[0].get("id") or "") in raw_asst_blocks:
                        blocks = list(raw_asst_blocks[str(tcs[0]["id"])])
                    else:
                        blocks = []
                        if isinstance(content, str) and content:
                            blocks.append({"type": "text", "text": content})
                        for tc in tcs:
                            fn = tc.get("function") or {}
                            raw_args = fn.get("arguments")
                            if isinstance(raw_args, str):
                                try:
                                    inp = json.loads(raw_args)
                                except ValueError:
                                    inp = {"code": raw_args}
                            elif isinstance(raw_args, dict):
                                inp = raw_args
                            else:
                                inp = {}
                            blocks.append({
                                "type": "tool_use",
                                "id": str(tc.get("id") or "toolu_0"),
                                "name": str(fn.get("name") or "execute_code"),
                                "input": inp,
                            })
                    if not blocks:
                        blocks = [{"type": "text", "text": " "}]
                    anth_msgs.append({"role": "assistant", "content": blocks})
                    continue
                if role == "tool":
                    tr_block = {
                        "type": "tool_result",
                        "tool_use_id": str(m.get("tool_call_id") or "toolu_0"),
                        "content": str(content or ""),
                    }
                    if anth_msgs and anth_msgs[-1]["role"] == "user" and isinstance(anth_msgs[-1]["content"], list):
                        anth_msgs[-1]["content"].append(tr_block)
                    else:
                        anth_msgs.append({"role": "user", "content": [tr_block]})
                    continue
                txt = str(content or "")
                if anth_msgs and anth_msgs[-1]["role"] == "user":
                    if isinstance(anth_msgs[-1]["content"], str):
                        anth_msgs[-1]["content"] = anth_msgs[-1]["content"] + "\n\n" + txt
                    else:
                        anth_msgs[-1]["content"].append({"type": "text", "text": txt})
                else:
                    anth_msgs.append({"role": "user", "content": txt})

            anth_payload: dict[str, Any] = {
                "model": real_model,
                "max_tokens": int(oa_payload.get("max_tokens") or 4096),
                "messages": anth_msgs,
                "output_config": {"effort": effort},
            }
            if use_adaptive_thinking:
                anth_payload["thinking"] = {"type": "adaptive"}
            if sys_parts:
                sys_txt = "\n\n".join(sys_parts)
                anth_payload["system"] = (
                    [{"type": "text", "text": sys_txt, "cache_control": {"type": "ephemeral"}}]
                    if enable_cache
                    else sys_txt
                )

            oa_tools = oa_payload.get("tools") or []
            if oa_tools:
                anth_tools = []
                for idx_t, t in enumerate(oa_tools):
                    fn = t.get("function") or {}
                    t_obj: dict[str, Any] = {
                        "name": str(fn.get("name") or "execute_code"),
                        "description": str(fn.get("description") or ""),
                        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                    }
                    if enable_cache and idx_t == len(oa_tools) - 1:
                        t_obj["cache_control"] = {"type": "ephemeral"}
                    anth_tools.append(t_obj)
                anth_payload["tools"] = anth_tools

            status, resp, _ms, _cost = self.post_messages(anth_payload, tag=f"bridge:{real_model}:{effort}")
            if status != 200:
                return status, resp

            content_blocks = resp.get("content") if isinstance(resp.get("content"), list) else []
            text_chunks: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for blk in content_blocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_chunks.append(str(blk.get("text") or ""))
                elif btype == "tool_use":
                    tid = str(blk.get("id") or "toolu_0")
                    tool_calls.append({
                        "id": tid,
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name") or "execute_code"),
                            "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                        },
                    })
                    raw_asst_blocks[tid] = content_blocks

            stop_r = str(resp.get("stop_reason") or "")
            finish_r = "length" if stop_r == "max_tokens" else ("tool_calls" if tool_calls else "stop")
            u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
            in_t = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
            out_t = int(u.get("output_tokens") or 0)
            out_det = u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), dict) else {}

            msg_out: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_chunks)}
            if tool_calls:
                msg_out["tool_calls"] = tool_calls

            return 200, {
                "id": resp.get("id") or "msg_bridge",
                "model": oa_payload.get("model") or real_model,
                "choices": [{"index": 0, "finish_reason": finish_r, "message": msg_out}],
                "usage": {
                    "prompt_tokens": in_t,
                    "completion_tokens": out_t,
                    "total_tokens": in_t + out_t,
                    "cache_read_input_tokens": int(u.get("cache_read_input_tokens") or 0),
                    "cache_creation_input_tokens": int(u.get("cache_creation_input_tokens") or 0),
                    "completion_tokens_details": {"reasoning_tokens": int(out_det.get("thinking_tokens") or 0)},
                },
            }

        return call


# ---------------------------------------------------------------------------
# 1. Six Real Non-Trivial Multi-File Projects (PRJ1..PRJ4 Train | PRJ5..PRJ6 Held-Out)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkProject:
    project_id: str
    split: str  # "train" | "heldout"
    lang: str  # "rust" | "python"
    title: str
    starter_files: dict[str, str]
    reference_files: dict[str, str]
    user_prompt: str
    oracle_py: str  # prints JSON {"passed_cases": int, "total_cases": int, "all_passed": bool, "rustc_compiled": bool}
    cases_total: int

    def to_manifest_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_6_projects() -> list[BenchmarkProject]:
    """Build 4 Train projects (PRJ1..PRJ4, 42 cases) + 2 strictly Held-Out projects (PRJ5..PRJ6, 24 cases)."""
    port_apps = {a.app_id: a for a in build_porting_apps()}

    def _from_port_app(pid: str, app_id: str, split: str, cases: int) -> BenchmarkProject:
        app = port_apps[app_id]
        prompt = (
            f"Port `{pid}` ({app.title}) from `reference.py` (ALREADY present on disk in CWD) to pure stdlib Rust in `src/main.rs`.\n"
            f"Spec: {app.spec_summary}\n\n"
            f"--- reference.py ---\n{app.reference_py}\n"
            "Do NOT rewrite `reference.py`. Write `src/main.rs`, compile with `/usr/bin/rustc -O src/main.rs -o target_bin`, "
            "and test edge cases against `/usr/bin/python3 reference.py` via `execute_code`. Reply `DONE` once verified."
        )
        return BenchmarkProject(
            project_id=pid,
            split=split,
            lang="rust",
            title=app.title,
            starter_files={"reference.py": app.reference_py, "src/main.rs": app.starter_rs},
            reference_files={"reference.py": app.reference_py, "src/main.rs": app.reference_rs},
            user_prompt=prompt,
            oracle_py=app.oracle_py,
            cases_total=cases,
        )

    projects: list[BenchmarkProject] = [
        _from_port_app("PRJ1_rs_rle_codec_cli", "P1_rle_codec_cli", "train", 10),
        _from_port_app("PRJ2_rs_kv_wal_store", "P2_kv_wal_store", "train", 10),
    ]

    # PRJ3 (Train, 2-file Python): Crash-Recoverable CRC32 Transactional WAL + Compaction (11 cases)
    projects.append(
        BenchmarkProject(
            project_id="PRJ3_py_tx_wal_multifile",
            split="train",
            lang="python",
            title="Multi-File Crash-Recoverable CRC32 Transactional WAL & Compaction",
            starter_files={
                "wal_fmt.py": (
                    "import json, zlib\n\n"
                    "def encode_record(rec: dict) -> bytes:\n"
                    "    # BUG: missing byte length + CRC32 framing\n"
                    "    return json.dumps(rec).encode('utf-8') + b'\\n'\n\n"
                    "def iter_valid_records(raw: bytes):\n"
                    "    for ln in raw.splitlines():\n"
                    "        if ln.strip(): yield json.loads(ln.decode('utf-8'))\n"
                ),
                "wal_store.py": (
                    "from pathlib import Path\nfrom wal_fmt import encode_record, iter_valid_records\n\n"
                    "class WALStore:\n"
                    "    def __init__(self, path: Path):\n"
                    "        self.path = Path(path)\n        self._data: dict[str, str] = {}\n"
                    "    def begin(self) -> None: raise NotImplementedError\n"
                    "    def set(self, k: str, v: str) -> None: raise NotImplementedError\n"
                    "    def delete(self, k: str) -> None: raise NotImplementedError\n"
                    "    def commit(self) -> None: raise NotImplementedError\n"
                    "    def rollback(self) -> None: raise NotImplementedError\n"
                    "    def compact(self) -> None: raise NotImplementedError\n"
                    "    def get(self, k: str) -> str | None: return self._data.get(k)\n"
                    "    def snapshot(self) -> dict[str, str]: return dict(self._data)\n"
                ),
            },
            reference_files={
                "wal_fmt.py": (
                    "import json, zlib\n\n"
                    "def encode_record(rec: dict) -> bytes:\n"
                    "    payload = json.dumps(rec, sort_keys=True, separators=(',', ':')).encode('utf-8')\n"
                    "    crc = zlib.crc32(payload) & 0xFFFFFFFF\n"
                    "    return f'{len(payload)}:{crc:08x}:'.encode('ascii') + payload + b'\\n'\n\n"
                    "def iter_valid_records(raw: bytes):\n"
                    "    pos = 0\n    n = len(raw)\n"
                    "    while pos < n:\n"
                    "        nl = raw.find(b'\\n', pos)\n"
                    "        if nl == -1: break\n"
                    "        line = raw[pos:nl]\n        pos = nl + 1\n"
                    "        parts = line.split(b':', 2)\n"
                    "        if len(parts) != 3: break\n"
                    "        try:\n"
                    "            plen = int(parts[0].decode('ascii'))\n"
                    "            crc_exp = int(parts[1].decode('ascii'), 16)\n"
                    "        except ValueError:\n            break\n"
                    "        payload = parts[2]\n"
                    "        if len(payload) != plen or (zlib.crc32(payload) & 0xFFFFFFFF) != crc_exp: break\n"
                    "        try:\n            yield json.loads(payload.decode('utf-8'))\n"
                    "        except ValueError:\n            break\n"
                ),
                "wal_store.py": (
                    "import os\nfrom pathlib import Path\nfrom wal_fmt import encode_record, iter_valid_records\n\n"
                    "class WALStore:\n"
                    "    def __init__(self, path: Path):\n"
                    "        self.path = Path(path)\n        self._data: dict[str, str] = {}\n"
                    "        self._tx_active = False\n        self._tx_ops: list[dict] = []\n        self._tx_id = 0\n"
                    "        self._replay()\n\n"
                    "    def _append(self, rec: dict) -> None:\n"
                    "        self.path.parent.mkdir(parents=True, exist_ok=True)\n"
                    "        with open(self.path, 'ab') as f: f.write(encode_record(rec))\n\n"
                    "    def _apply(self, dst: dict[str, str], op: dict) -> None:\n"
                    "        if op['op'] == 'SET': dst[op['k']] = op['v']\n"
                    "        elif op['op'] == 'DEL': dst.pop(op['k'], None)\n\n"
                    "    def _replay(self) -> None:\n"
                    "        if not self.path.is_file(): return\n"
                    "        pending: dict[int, list[dict]] = {}\n"
                    "        for rec in iter_valid_records(self.path.read_bytes()):\n"
                    "            op, tx = rec.get('op'), rec.get('tx')\n"
                    "            if tx is None:\n                self._apply(self._data, rec)\n"
                    "            else:\n"
                    "                self._tx_id = max(self._tx_id, int(tx))\n"
                    "                if op == 'BEGIN': pending[tx] = []\n"
                    "                elif op in ('SET', 'DEL') and tx in pending: pending[tx].append(rec)\n"
                    "                elif op == 'COMMIT' and tx in pending:\n"
                    "                    for sub in pending.pop(tx): self._apply(self._data, sub)\n"
                    "                elif op == 'ROLLBACK': pending.pop(tx, None)\n\n"
                    "    def begin(self) -> None:\n"
                    "        if self._tx_active: raise RuntimeError('nested tx')\n"
                    "        self._tx_id += 1\n        self._tx_active = True\n        self._tx_ops = []\n"
                    "        self._append({'op': 'BEGIN', 'tx': self._tx_id})\n\n"
                    "    def set(self, k: str, v: str) -> None:\n"
                    "        rec = {'op': 'SET', 'k': k, 'v': v}\n"
                    "        if self._tx_active:\n"
                    "            rec['tx'] = self._tx_id\n            self._tx_ops.append(rec)\n            self._append(rec)\n"
                    "        else:\n"
                    "            self._append(rec)\n            self._data[k] = v\n\n"
                    "    def delete(self, k: str) -> None:\n"
                    "        rec = {'op': 'DEL', 'k': k}\n"
                    "        if self._tx_active:\n"
                    "            rec['tx'] = self._tx_id\n            self._tx_ops.append(rec)\n            self._append(rec)\n"
                    "        else:\n"
                    "            self._append(rec)\n            self._data.pop(k, None)\n\n"
                    "    def commit(self) -> None:\n"
                    "        if not self._tx_active: raise RuntimeError('no tx')\n"
                    "        self._append({'op': 'COMMIT', 'tx': self._tx_id})\n"
                    "        for op in self._tx_ops: self._apply(self._data, op)\n"
                    "        self._tx_active = False\n        self._tx_ops = []\n\n"
                    "    def rollback(self) -> None:\n"
                    "        if not self._tx_active: raise RuntimeError('no tx')\n"
                    "        self._append({'op': 'ROLLBACK', 'tx': self._tx_id})\n"
                    "        self._tx_active = False\n        self._tx_ops = []\n\n"
                    "    def compact(self) -> None:\n"
                    "        if self._tx_active: raise RuntimeError('cannot compact inside active tx')\n"
                    "        tmp = self.path.with_suffix('.tmp')\n"
                    "        buf = b''.join(encode_record({'op': 'SET', 'k': k, 'v': v}) for k, v in sorted(self._data.items()))\n"
                    "        tmp.write_bytes(buf)\n"
                    "        os.replace(tmp, self.path)\n\n"
                    "    def get(self, k: str) -> str | None:\n        return self.snapshot().get(k)\n\n"
                    "    def snapshot(self) -> dict[str, str]:\n"
                    "        d = dict(self._data)\n"
                    "        if self._tx_active:\n            for op in self._tx_ops: self._apply(d, op)\n"
                    "        return d\n"
                ),
            },
            user_prompt=(
                "Fix BOTH `wal_fmt.py` and `wal_store.py` (already in CWD) to build a crash-recoverable CRC32 transactional WAL KV store with compaction:\n"
                "1. `wal_fmt.py`: frame every record with byte length + CRC32 so truncated/bit-flipped records stop recovery cleanly.\n"
                "2. `wal_store.py`: replay on init; auto-commit `set`/`delete` outside tx; atomic `begin`/`set`/`delete`/`commit`/`rollback` with read-your-own-writes inside active tx.\n"
                "3. `compact()` atomically rewrites the WAL to minimal live `SET` records (shrinking file size after overwrites/deletes); raises `RuntimeError` if called during an active tx.\n"
                "4. Nested `begin()` or `commit()`/`rollback()` without active tx raise `RuntimeError`. Uncommitted tx before crash MUST NOT survive reopen.\n"
                "Edit files and verify edge cases via `execute_code`, then reply `DONE`."
            ),
            oracle_py=(
                "import json, sys, tempfile\nfrom pathlib import Path\nfrom wal_store import WALStore\n"
                "checks = []\n"
                "with tempfile.TemporaryDirectory() as td:\n"
                "    p = Path(td) / 'wal.log'\n"
                "    s = WALStore(p)\n"
                "    s.set('a', '1'); s.set('a', '2'); s.set('b', 'x')\n"
                "    checks.append(s.get('a') == '2' and s.get('b') == 'x')\n"
                "    s.begin(); s.set('a', '3'); s.delete('b'); s.set('c', '9')\n"
                "    checks.append(s.snapshot() == {'a': '3', 'c': '9'})\n"
                "    try:\n        s.compact(); checks.append(False)\n    except RuntimeError:\n        checks.append(True)\n"
                "    s.rollback()\n"
                "    checks.append(s.snapshot() == {'a': '2', 'b': 'x'})\n"
                "    s.begin(); s.set('k', 'v1'); s.delete('b'); s.commit()\n"
                "    checks.append(s.snapshot() == {'a': '2', 'k': 'v1'})\n"
                "    for i in range(40): s.set('a', f'val_{i}')\n"
                "    sz_before = p.stat().st_size\n"
                "    s.compact()\n"
                "    sz_after = p.stat().st_size\n"
                "    checks.append(sz_after < sz_before // 3 and WALStore(p).snapshot() == {'a': 'val_39', 'k': 'v1'})\n"
                "    s2 = WALStore(p); s2.begin(); s2.set('ghost', 'bad')\n"
                "    with open(p, 'ab') as f: f.write(b'999:deadbeef:{\"op\":\"SET\"')\n"
                "    checks.append(WALStore(p).snapshot() == {'a': 'val_39', 'k': 'v1'})\n"
                "    raw_ok = p.read_bytes()\n"
                "    s3 = WALStore(p); s3.set('clean', 'yes')\n"
                "    flipped = bytearray(p.read_bytes()); flipped[-4] ^= 0xFF\n"
                "    p2 = Path(td) / 'wal2.log'; p2.write_bytes(bytes(flipped))\n"
                "    checks.append(WALStore(p2).get('clean') is None)\n"
                "    for fn in (lambda: s3.commit(), lambda: s3.rollback()):\n"
                "        try:\n            fn(); checks.append(False)\n        except RuntimeError:\n            checks.append(True)\n"
                "    try:\n        s3.begin(); s3.begin(); checks.append(False)\n    except RuntimeError:\n        checks.append(True)\n"
                "pc = sum(1 for c in checks if c)\n"
                "print(json.dumps({'rustc_compiled': True, 'passed_cases': pc, 'total_cases': len(checks), 'all_passed': pc == len(checks)}))\n"
                "sys.exit(0 if pc == len(checks) else 1)\n"
            ),
            cases_total=11,
        )
    )

    # PRJ4 (Train, 2-file Python): Pure-Python Mini SQL Query Parser & Executor (11 cases, NO sqlite3/eval!)
    projects.append(
        BenchmarkProject(
            project_id="PRJ4_py_mini_sql_engine",
            split="train",
            lang="python",
            title="Multi-File Pure-Python Mini SQL Parser & Aggregating Executor",
            starter_files={
                "sql_parser.py": (
                    "def parse_query(sql: str) -> dict:\n"
                    "    raise NotImplementedError\n"
                ),
                "sql_exec.py": (
                    "from sql_parser import parse_query\n\n"
                    "def execute_query(sql: str, tables: dict[str, list[dict]]) -> list[dict]:\n"
                    "    raise NotImplementedError\n"
                ),
            },
            reference_files={
                "sql_parser.py": (
                    "import re\n\n"
                    "_TOK_RE = re.compile(r\"\\s*(?:('(?:[^'\\\\]|\\\\.)*')|(-?\\d+)|(<=|>=|!=|=|<|>|[(),*])|([A-Za-z_][A-Za-z0-9_]*))\")\n"
                    "_KWS = {'SELECT', 'FROM', 'WHERE', 'GROUP', 'BY', 'ORDER', 'ASC', 'DESC', 'LIMIT', 'AND', 'OR', 'NOT', 'AS', 'COUNT', 'SUM', 'AVG', 'MIN', 'MAX'}\n\n"
                    "def tokenize(sql: str):\n"
                    "    toks = []\n    pos = 0\n    n = len(sql)\n"
                    "    while pos < n:\n"
                    "        if sql[pos].isspace(): pos += 1; continue\n"
                    "        m = _TOK_RE.match(sql, pos)\n"
                    "        if not m: raise ValueError(f'bad token at {pos}')\n"
                    "        if m.group(1) is not None: toks.append(('STR', m.group(1)[1:-1]))\n"
                    "        elif m.group(2) is not None: toks.append(('NUM', int(m.group(2))))\n"
                    "        elif m.group(3) is not None: toks.append(('SYM', m.group(3)))\n"
                    "        else:\n"
                    "            w = m.group(4)\n"
                    "            toks.append(('KW', w.upper()) if w.upper() in _KWS else ('ID', w))\n"
                    "        pos = m.end()\n"
                    "    toks.append(('EOF', ''))\n    return toks\n\n"
                    "def parse_query(sql: str) -> dict:\n"
                    "    toks = tokenize(sql)\n    idx = [0]\n"
                    "    def peek(): return toks[idx[0]]\n"
                    "    def eat(exp=None):\n"
                    "        t = toks[idx[0]]\n        if exp and t != exp: raise ValueError(f'expected {exp}, got {t}')\n"
                    "        idx[0] += 1\n        return t\n"
                    "    def parse_expr():\n"
                    "        node = parse_and()\n"
                    "        while peek() == ('KW', 'OR'):\n            eat(); node = ('OR', node, parse_and())\n"
                    "        return node\n"
                    "    def parse_and():\n"
                    "        node = parse_not()\n"
                    "        while peek() == ('KW', 'AND'):\n            eat(); node = ('AND', node, parse_not())\n"
                    "        return node\n"
                    "    def parse_not():\n"
                    "        if peek() == ('KW', 'NOT'): eat(); return ('NOT', parse_not())\n"
                    "        if peek() == ('SYM', '('):\n"
                    "            eat(); inner = parse_expr(); eat(('SYM', ')')); return inner\n"
                    "        lhs = eat()\n        if lhs[0] not in ('ID', 'NUM', 'STR'): raise ValueError(f'bad lhs {lhs}')\n"
                    "        op = eat()\n        if op[0] != 'SYM' or op[1] not in ('=', '!=', '<', '<=', '>', '>='): raise ValueError(f'bad op {op}')\n"
                    "        rhs = eat()\n        if rhs[0] not in ('ID', 'NUM', 'STR'): raise ValueError(f'bad rhs {rhs}')\n"
                    "        return ('CMP', op[1], lhs, rhs)\n"
                    "    eat(('KW', 'SELECT'))\n"
                    "    selects = []\n"
                    "    while True:\n"
                    "        if peek() == ('SYM', '*'):\n"
                    "            eat(); selects.append({'kind': 'star', 'alias': '*'})\n"
                    "        elif peek()[0] == 'KW' and peek()[1] in ('COUNT', 'SUM', 'AVG', 'MIN', 'MAX'):\n"
                    "            fn = eat()[1]; eat(('SYM', '('))\n"
                    "            arg = eat()[1] if peek() == ('SYM', '*') else eat()[1]\n"
                    "            eat(('SYM', ')'))\n"
                    "            alias = f'{fn.lower()}({arg})'\n"
                    "            if peek() == ('KW', 'AS'): eat(); alias = eat()[1]\n"
                    "            selects.append({'kind': 'agg', 'fn': fn, 'col': arg, 'alias': alias})\n"
                    "        elif peek()[0] == 'ID':\n"
                    "            col = eat()[1]; alias = col\n"
                    "            if peek() == ('KW', 'AS'): eat(); alias = eat()[1]\n"
                    "            selects.append({'kind': 'col', 'col': col, 'alias': alias})\n"
                    "        else:\n            raise ValueError(f'bad select item {peek()}')\n"
                    "        if peek() == ('SYM', ','): eat()\n        else: break\n"
                    "    eat(('KW', 'FROM'))\n    t_tok = eat()\n    if t_tok[0] != 'ID': raise ValueError('bad table')\n"
                    "    table = t_tok[1]\n    where = None\n"
                    "    if peek() == ('KW', 'WHERE'): eat(); where = parse_expr()\n"
                    "    group_by = []\n"
                    "    if peek() == ('KW', 'GROUP'):\n"
                    "        eat(); eat(('KW', 'BY'))\n"
                    "        while True:\n"
                    "            group_by.append(eat()[1])\n"
                    "            if peek() == ('SYM', ','): eat()\n            else: break\n"
                    "    order_by = []\n"
                    "    if peek() == ('KW', 'ORDER'):\n"
                    "        eat(); eat(('KW', 'BY'))\n"
                    "        while True:\n"
                    "            oc = eat()[1]; desc = False\n"
                    "            if peek() in (('KW', 'ASC'), ('KW', 'DESC')): desc = (eat()[1] == 'DESC')\n"
                    "            order_by.append((oc, desc))\n"
                    "            if peek() == ('SYM', ','): eat()\n            else: break\n"
                    "    limit = None\n"
                    "    if peek() == ('KW', 'LIMIT'):\n"
                    "        eat(); lt = eat()\n        if lt[0] != 'NUM' or lt[1] < 0: raise ValueError('bad limit')\n"
                    "        limit = lt[1]\n"
                    "    if peek()[0] != 'EOF': raise ValueError(f'trailing {peek()}')\n"
                    "    return {'select': selects, 'table': table, 'where': where, 'group_by': group_by, 'order_by': order_by, 'limit': limit}\n"
                ),
                "sql_exec.py": (
                    "from functools import cmp_to_key\nfrom sql_parser import parse_query\n\n"
                    "def _eval_val(tok, row):\n"
                    "    k, v = tok\n    if k in ('NUM', 'STR'): return v\n"
                    "    if v not in row: raise KeyError(f'unknown col {v}')\n"
                    "    return row[v]\n\n"
                    "def _eval_where(node, row) -> bool:\n"
                    "    if node is None: return True\n"
                    "    tag = node[0]\n"
                    "    if tag == 'AND': return _eval_where(node[1], row) and _eval_where(node[2], row)\n"
                    "    if tag == 'OR': return _eval_where(node[1], row) or _eval_where(node[2], row)\n"
                    "    if tag == 'NOT': return not _eval_where(node[1], row)\n"
                    "    _, op, l, r = node\n    lv, rv = _eval_val(l, row), _eval_val(r, row)\n"
                    "    return {'=': lv == rv, '!=': lv != rv, '<': lv < rv, '<=': lv <= rv, '>': lv > rv, '>=': lv >= rv}[op]\n\n"
                    "def _agg_val(fn, col, rows):\n"
                    "    if fn == 'COUNT': return len(rows) if col == '*' else sum(1 for r in rows if r.get(col) is not None)\n"
                    "    vals = [r[col] for r in rows]\n"
                    "    if fn == 'SUM': return sum(vals)\n"
                    "    if fn == 'MIN': return min(vals)\n"
                    "    if fn == 'MAX': return max(vals)\n"
                    "    if fn == 'AVG': return sum(vals) / len(vals)\n"
                    "    raise ValueError(fn)\n\n"
                    "def execute_query(sql: str, tables: dict[str, list[dict]]) -> list[dict]:\n"
                    "    q = parse_query(sql)\n"
                    "    if q['table'] not in tables: raise KeyError(f'unknown table {q[\"table\"]}')\n"
                    "    rows = [dict(r) for r in tables[q['table']] if _eval_where(q['where'], r)]\n"
                    "    has_agg = any(s['kind'] == 'agg' for s in q['select'])\n"
                    "    out = []\n"
                    "    if q['group_by'] or has_agg:\n"
                    "        groups = {}\n"
                    "        for r in rows:\n"
                    "            gk = tuple(r[c] for c in q['group_by']) if q['group_by'] else ()\n"
                    "            groups.setdefault(gk, []).append(r)\n"
                    "        if not groups and not q['group_by']:\n            groups[()] = []\n"
                    "        for gk, grows in groups.items():\n"
                    "            rec = {}\n"
                    "            for s in q['select']:\n"
                    "                if s['kind'] == 'agg': rec[s['alias']] = _agg_val(s['fn'], s['col'], grows)\n"
                    "                elif s['kind'] == 'col':\n"
                    "                    if not grows or s['col'] not in grows[0]: raise KeyError(s['col'])\n"
                    "                    rec[s['alias']] = grows[0][s['col']]\n"
                    "            out.append((rec, rec))\n"
                    "    else:\n"
                    "        for r in rows:\n"
                    "            rec = {}\n"
                    "            for s in q['select']:\n"
                    "                if s['kind'] == 'star': rec.update(r)\n"
                    "                else:\n"
                    "                    if s['col'] not in r: raise KeyError(s['col'])\n"
                    "                    rec[s['alias']] = r[s['col']]\n"
                    "            out.append((rec, r))\n"
                    "    if q['order_by']:\n"
                    "        def _get_sort_k(pair, col):\n"
                    "            if col in pair[0]: return pair[0][col]\n"
                    "            if col in pair[1]: return pair[1][col]\n"
                    "            raise KeyError(col)\n"
                    "        def _cmp(pa, pb):\n"
                    "            for col, desc in q['order_by']:\n"
                    "                va, vb = _get_sort_k(pa, col), _get_sort_k(pb, col)\n"
                    "                if va != vb:\n"
                    "                    c = -1 if va < vb else 1\n"
                    "                    return -c if desc else c\n"
                    "            return 0\n"
                    "        out.sort(key=cmp_to_key(_cmp))\n"
                    "    final = [p[0] for p in out]\n"
                    "    if q['limit'] is not None: final = final[:q['limit']]\n"
                    "    return final\n"
                ),
            },
            user_prompt=(
                "Implement a pure-Python mini SQL parser (`sql_parser.py`) and executor (`sql_exec.py`) WITHOUT `sqlite3`/`eval`/`exec`:\n"
                "- Support: `SELECT (* | col [AS alias] | COUNT(*|col)/SUM(col)/MIN(col)/MAX(col)/AVG(col) [AS alias]), ... FROM table [WHERE expr] [GROUP BY col, ...] [ORDER BY col [ASC|DESC], ...] [LIMIT n]`.\n"
                "- `WHERE`: parentheses `(...)`, `NOT`, `AND`, `OR` (standard precedence `NOT > AND > OR`), `= != < <= > >=` on columns, integers (including negative), and `'single quoted'` strings.\n"
                "- Raise `KeyError` on unknown table or unknown column; raise `ValueError` on malformed SQL or negative LIMIT.\n"
                "- Test all clauses & errors via `execute_code`, then reply `DONE`."
            ),
            oracle_py=(
                "import json, re, sys\nfrom sql_exec import execute_query\n"
                "src = open('sql_parser.py').read() + open('sql_exec.py').read()\n"
                "banned = ('sqlite3' in src) or bool(re.search(r'(?<![A-Za-z0-9_.])(?:eval|exec)\\s*\\(', src))\n"
                "tbls = {'sales': [\n"
                "  {'id': 1, 'dept': 'eng', 'region': 'us', 'amt': 100},\n"
                "  {'id': 2, 'dept': 'eng', 'region': 'eu', 'amt': 250},\n"
                "  {'id': 3, 'dept': 'ops', 'region': 'us', 'amt': 80},\n"
                "  {'id': 4, 'dept': 'ops', 'region': 'eu', 'amt': -20},\n"
                "  {'id': 5, 'dept': 'eng', 'region': 'us', 'amt': 50},\n"
                "]}\n"
                "checks = [\n"
                "  execute_query(\"SELECT id, amt FROM sales WHERE dept = 'eng' AND (region = 'eu' OR amt >= 100) ORDER BY amt DESC\", tbls) == [{'id': 2, 'amt': 250}, {'id': 1, 'amt': 100}],\n"
                "  execute_query(\"SELECT dept, COUNT(*) AS n, SUM(amt) AS tot FROM sales GROUP BY dept ORDER BY tot DESC\", tbls) == [{'dept': 'eng', 'n': 3, 'tot': 400}, {'dept': 'ops', 'n': 2, 'tot': 60}],\n"
                "  execute_query(\"SELECT dept, MIN(amt) AS lo, MAX(amt) AS hi FROM sales WHERE NOT region = 'us' GROUP BY dept ORDER BY dept ASC\", tbls) == [{'dept': 'eng', 'lo': 250, 'hi': 250}, {'dept': 'ops', 'lo': -20, 'hi': -20}],\n"
                "  execute_query(\"SELECT id FROM sales ORDER BY dept ASC, amt DESC LIMIT 2\", tbls) == [{'id': 2}, {'id': 1}],\n"
                "  execute_query(\"SELECT COUNT(*) AS c FROM sales WHERE amt > 999\", tbls) == [{'c': 0}],\n"
                "  len(execute_query(\"SELECT * FROM sales LIMIT 3\", tbls)) == 3,\n"
                "  execute_query(\"SELECT id FROM sales WHERE amt < 0\", tbls) == [{'id': 4}],\n"
                "]\n"
                "for bad_q, exc_t in [(\"SELECT id FROM nope\", KeyError), (\"SELECT badcol FROM sales\", KeyError), (\"SELECT id FROM sales WHERE\", ValueError), (\"SELECT id FROM sales LIMIT -1\", ValueError)]:\n"
                "    try:\n        execute_query(bad_q, tbls); checks.append(False)\n"
                "    except exc_t:\n        checks.append(True)\n"
                "    except Exception:\n        checks.append(False)\n"
                "pc = 0 if banned else sum(1 for c in checks if c)\n"
                "print(json.dumps({'rustc_compiled': True, 'passed_cases': pc, 'total_cases': len(checks), 'all_passed': pc == len(checks)}))\n"
                "sys.exit(0 if pc == len(checks) else 1)\n"
            ),
            cases_total=11,
        )
    )

    # Strictly HELD-OUT Projects (PRJ5..PRJ6, 24 cases)
    projects.append(_from_port_app("PRJ5_rs_cron_matcher_cli", "P3_cron_matcher_cli", "heldout", 12))
    projects.append(_from_port_app("PRJ6_rs_expr_calc_cli", "P4_expr_calc_cli", "heldout", 12))
    return projects


def _setup_project_ws(ws: Path, prj: BenchmarkProject, *, use_reference: bool = False) -> None:
    files = prj.reference_files if use_reference else prj.starter_files
    for rel, txt in files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")


def _evaluate_project(ws: Path, prj: BenchmarkProject) -> dict[str, Any]:
    cfg = SandboxConfig(workspace=ws, timeout_s=45.0, limits=RUST_SANDBOX_LIMITS)
    res = run_sandboxed(["/usr/bin/python3", "-c", prj.oracle_py], cfg)
    if res.stdout.strip():
        try:
            obj = json.loads(res.stdout.strip().splitlines()[-1])
            return {
                "compiled": bool(obj.get("rustc_compiled", True)),
                "cases_passed": int(obj.get("passed_cases", 0)),
                "cases_total": int(obj.get("total_cases", prj.cases_total)),
                "passed": bool(obj.get("all_passed", False)),
            }
        except ValueError:
            pass
    return {"compiled": False, "cases_passed": 0, "cases_total": prj.cases_total, "passed": False}


def calibrate_6_projects(projects: Sequence[BenchmarkProject]) -> dict[str, Any]:
    rows = []
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="eigen_c55_cal6_") as td:
        root = Path(td)
        for prj in projects:
            ws_b = root / f"{prj.project_id}_starter"
            ws_b.mkdir()
            _setup_project_ws(ws_b, prj, use_reference=False)
            ob = _evaluate_project(ws_b, prj)

            ws_c = root / f"{prj.project_id}_ref"
            ws_c.mkdir()
            _setup_project_ws(ws_c, prj, use_reference=True)
            oc = _evaluate_project(ws_c, prj)

            ok = (not ob["passed"]) and oc["passed"] and oc["cases_total"] == prj.cases_total
            all_ok = all_ok and ok
            rows.append({
                "project_id": prj.project_id,
                "split": prj.split,
                "lang": prj.lang,
                "starter": f"{ob['cases_passed']}/{ob['cases_total']}",
                "reference": f"{oc['cases_passed']}/{oc['cases_total']}",
                "ok": ok,
            })
    return {"ok": all_ok, "projects": rows}


# ---------------------------------------------------------------------------
# 2. Project Runners (Native Anthropic + OpenAI/LAN Qwen4) with Full Trace Capture
# ---------------------------------------------------------------------------

_ANTHROPIC_EXEC_TOOLS: list[dict[str, Any]] = [
    {
        "name": "execute_code",
        "description": "Execute Python 3 inside fail-closed bwrap to edit files, run `/usr/bin/rustc -O src/main.rs -o target_bin` for Rust tasks, and execute self-tests.",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
        "cache_control": {"type": "ephemeral"},
    }
]

_OPENAI_EXEC_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Execute Python 3 inside fail-closed bwrap to edit files, run `/usr/bin/rustc -O src/main.rs -o target_bin` for Rust tasks, and execute self-tests.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]


def _extract_code_openai(msg: dict[str, Any]) -> tuple[str | None, str | None, str]:
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        tc = tcs[0]
        tc_id = str(tc.get("id") or "call_0")
        fn = tc.get("function") if isinstance(tc, dict) else None
        args_raw = fn.get("arguments") if isinstance(fn, dict) else None
        if isinstance(args_raw, dict) and isinstance(args_raw.get("code"), str):
            return args_raw["code"], tc_id, "tool_call"
        if isinstance(args_raw, str):
            try:
                p = json.loads(args_raw)
                if isinstance(p, dict) and isinstance(p.get("code"), str):
                    return p["code"], tc_id, "tool_call"
            except ValueError:
                return None, tc_id, "bad_json"
        return None, tc_id, "bad_json"
    content = str(msg.get("content") or "")
    m = _PY_FENCE_RE.search(content)
    if m:
        return m.group(1), None, "fenced"
    if re.search(r"\bDONE\b", content):
        return None, None, "done"
    return None, None, "none"


def run_claude_project(
    client: AnthropicMessagesClient,
    *,
    model: str,
    effort: str,
    arm_tag: str,
    prj: BenchmarkProject,
    runbook_suffix: str | None = None,
    max_turns: int = 6,
    max_tokens: int = 16384,
) -> dict[str, Any]:
    """Run one project natively on Anthropic Messages API + fail-closed bwrap, capturing full trace events."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"eigen_185_{arm_tag}_{prj.project_id}_") as td:
        ws = Path(td)
        _setup_project_ws(ws, prj, use_reference=False)

        u_txt = prj.user_prompt
        if runbook_suffix:
            # Append trace-transfer runbook strictly as trailing dynamic suffix (immutable system prefix!)
            u_txt = f"{u_txt}\n\n[EIGEN DISTILLED TRACE RUNBOOK]\n{runbook_suffix}"

        messages: list[dict[str, Any]] = [
            {"role": "user", "content": [{"type": "text", "text": u_txt, "cache_control": {"type": "ephemeral"}}]}
        ]
        rcfg = RunnerConfig(
            workspace=ws,
            max_turns=max_turns,
            max_no_action_turns=3,
            scaffold_level="L2",
            cell_timeout_s=30.0,
            limits=RUST_SANDBOX_LIMITS,
        )

        in_tok = cache_w = cache_r = out_tok = think_tok = 0
        cost_usd = 0.0
        truncation_hits = 0
        llm_calls = 0
        had_tool_error = False
        first_rustc_ok: bool | None = None
        trace_events: list[dict[str, Any]] = [
            {"role": "system", "content": IMMUTABLE_PORTING_SYSTEM_PROMPT},
            {"role": "user", "content": u_txt},
        ]

        with CodeRunner(rcfg) as runner:
            for turn_no in range(1, max_turns + 1):
                if runner.circuit_broken:
                    break
                payload = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "system": [
                        {"type": "text", "text": IMMUTABLE_PORTING_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
                    ],
                    "tools": _ANTHROPIC_EXEC_TOOLS,
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": effort},
                    "messages": messages,
                }
                status, resp, _ms, call_cost = client.post_messages(payload, tag=f"{arm_tag}:{prj.project_id}:T{turn_no}")
                llm_calls += 1
                cost_usd += call_cost
                if status != 200:
                    runner.record_no_action_turn(f"HTTP {status}", reason="upstream_http_error", step_idx=turn_no)
                    trace_events.append({"role": "assistant", "turn": turn_no, "turn_kind": "no_action", "error": f"HTTP {status}"})
                    break

                u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
                out_det = u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), dict) else {}
                in_tok += int(u.get("input_tokens") or 0)
                cache_w += int(u.get("cache_creation_input_tokens") or 0)
                cache_r += int(u.get("cache_read_input_tokens") or 0)
                out_tok += int(u.get("output_tokens") or 0)
                think_tok += int(out_det.get("thinking_tokens") or 0)
                if str(resp.get("stop_reason") or "") == "max_tokens":
                    truncation_hits += 1

                blocks = resp.get("content") if isinstance(resp.get("content"), list) else []
                messages.append({"role": "assistant", "content": blocks or [{"type": "text", "text": " "}]})

                thinking_txt = "\n".join(str(b.get("thinking") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "thinking")
                text_out = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
                tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]

                if not tool_uses:
                    m_fence = _PY_FENCE_RE.search(text_out)
                    if m_fence:
                        code_f = m_fence.group(1)
                        tr = runner.execute_code(code_f, step_idx=turn_no)
                        if tr.returncode != 0:
                            had_tool_error = True
                        obs = f"rc={tr.returncode}\nstdout:\n{tr.stdout[:1800]}\nstderr:\n{tr.stderr[:1800]}"
                        messages.append({"role": "user", "content": obs})
                        trace_events.append({
                            "role": "assistant", "turn": turn_no, "turn_kind": "action",
                            "thinking": thinking_txt[:4000], "content": text_out,
                            "tool_calls": [{"name": "execute_code", "arguments": {"code": code_f}}],
                        })
                        trace_events.append({
                            "role": "tool", "event_type": "tool-call", "turn": turn_no, "turn_kind": "action",
                            "tool_name": "execute_code", "tool_input": {"code": code_f[:1500]},
                            "exit_code": tr.returncode, "is_error": tr.returncode != 0,
                            "tool_output": {"ok": tr.returncode == 0, "returncode": tr.returncode, "stdout": tr.stdout[:1800], "stderr": tr.stderr[:1800]},
                            "stdout": tr.stdout[:4000], "stderr": tr.stderr[:4000], "content": obs,
                        })
                        continue
                    trace_events.append({
                        "role": "assistant", "turn": turn_no,
                        "turn_kind": "done" if (re.search(r"\bDONE\b", text_out) and runner.action_turns >= 1) else "no_action",
                        "thinking": thinking_txt[:4000], "content": text_out,
                    })
                    if re.search(r"\bDONE\b", text_out) and runner.action_turns >= 1:
                        break
                    tr_na = runner.record_no_action_turn("no_tool_call", reason="no_tool_call", step_idx=turn_no)
                    messages.append({"role": "user", "content": "No code executed. Call execute_code(code) to implement & verify, then reply DONE."})
                    if tr_na.circuit_broken:
                        break
                    continue

                tc_records = []
                tool_results: list[dict[str, Any]] = []
                for tu in tool_uses:
                    tid = str(tu.get("id") or "toolu_0")
                    inp = tu.get("input") if isinstance(tu.get("input"), dict) else {}
                    code = inp.get("code") if isinstance(inp.get("code"), str) else None
                    tc_records.append({"id": tid, "name": "execute_code", "arguments": {"code": code or ""}})
                    if code is None:
                        runner.record_no_action_turn("bad_tool_input", reason="bad_tool_input", step_idx=turn_no)
                        tool_results.append({"type": "tool_result", "tool_use_id": tid, "content": "ERROR: missing string `code`.", "is_error": True})
                        had_tool_error = True
                        continue
                    tr = runner.execute_code(code, step_idx=turn_no)
                    if tr.returncode != 0:
                        had_tool_error = True
                    if first_rustc_ok is None and "rustc" in code:
                        first_rustc_ok = (tr.returncode == 0 and "error[" not in (tr.stderr or ""))
                    obs = f"rc={tr.returncode}\nstdout:\n{tr.stdout[:1800]}\nstderr:\n{tr.stderr[:1800]}"
                    tool_results.append({"type": "tool_result", "tool_use_id": tid, "content": obs})
                    trace_events.append({
                        "role": "assistant", "turn": turn_no, "turn_kind": "action",
                        "thinking": thinking_txt[:4000], "content": text_out,
                        "tool_calls": [tc_records[-1]],
                    })
                    trace_events.append({
                        "role": "tool", "event_type": "tool-call", "turn": turn_no, "turn_kind": "action",
                        "tool_name": "execute_code", "tool_call_id": tid, "tool_input": {"code": code[:1500]},
                        "exit_code": tr.returncode, "is_error": tr.returncode != 0,
                        "tool_output": {"ok": tr.returncode == 0, "returncode": tr.returncode, "stdout": tr.stdout[:1800], "stderr": tr.stderr[:1800]},
                        "stdout": tr.stdout[:4000], "stderr": tr.stderr[:4000], "content": obs,
                    })
                messages.append({"role": "user", "content": tool_results})

            no_act = runner.no_action_turns
            tot_turns = max(1, len(runner.turns))

        ev = _evaluate_project(ws, prj)
        return {
            "arm": arm_tag,
            "model": model,
            "effort": effort,
            "project_id": prj.project_id,
            "split": prj.split,
            "lang": prj.lang,
            "compiled": ev["compiled"],
            "compile_first_try": bool(first_rustc_ok) if first_rustc_ok is not None else ev["compiled"],
            "passed": ev["passed"],
            "cases_passed": ev["cases_passed"],
            "cases_total": ev["cases_total"],
            "had_tool_error": had_tool_error,
            "input_tokens": in_tok,
            "cache_creation_tokens": cache_w,
            "cache_read_tokens": cache_r,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "total_tokens": in_tok + cache_w + cache_r + out_tok,
            "truncation_hits": truncation_hits,
            "llm_calls": llm_calls,
            "no_action_turns": no_act,
            "total_turns": tot_turns,
            "no_action_ratio": round(no_act / tot_turns, 4),
            "wall_s": round(time.monotonic() - t0, 3),
            "cost_usd": round(cost_usd, 6),
            "trace_events": trace_events,
        }


def run_openai_project(
    caller: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
    *,
    model: str,
    arm_tag: str,
    prj: BenchmarkProject,
    runbook_suffix: str | None = None,
    max_turns: int = 6,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Run one project on OpenAI-compatible LAN qwen4-35b-lan3090 inside fail-closed bwrap."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"eigen_185_{arm_tag}_{prj.project_id}_") as td:
        ws = Path(td)
        _setup_project_ws(ws, prj, use_reference=False)

        u_txt = prj.user_prompt
        if runbook_suffix:
            u_txt = f"{u_txt}\n\n[EIGEN DISTILLED TRACE RUNBOOK]\n{runbook_suffix}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": IMMUTABLE_PORTING_SYSTEM_PROMPT},
            {"role": "user", "content": u_txt},
        ]
        rcfg = RunnerConfig(
            workspace=ws,
            max_turns=max_turns,
            max_no_action_turns=3,
            scaffold_level="L2",
            cell_timeout_s=30.0,
            limits=RUST_SANDBOX_LIMITS,
        )
        in_tok = out_tok = think_tok = cache_r = 0
        truncation_hits = llm_calls = 0
        had_tool_error = False
        first_rustc_ok: bool | None = None

        with CodeRunner(rcfg) as runner:
            for turn_no in range(1, max_turns + 1):
                if runner.circuit_broken:
                    break
                payload = {
                    "model": model,
                    "messages": messages,
                    "tools": _OPENAI_EXEC_TOOLS,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                }
                status, resp = caller(payload)
                llm_calls += 1
                u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
                in_tok += int(u.get("prompt_tokens") or 0)
                out_tok += int(u.get("completion_tokens") or 0)
                pd = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
                cd = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
                cache_r += int(pd.get("cached_tokens") or 0)
                think_tok += int(cd.get("reasoning_tokens") or 0)

                if status != 200 or not isinstance(resp.get("choices"), list) or not resp["choices"]:
                    runner.record_no_action_turn(f"HTTP {status}", reason="upstream_http_error", step_idx=turn_no)
                    break
                ch0 = resp["choices"][0] or {}
                if str(ch0.get("finish_reason") or "").lower() == "length":
                    truncation_hits += 1
                msg = ch0.get("message") or {}
                code, tc_id, mode = _extract_code_openai(msg)
                asst_e: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("tool_calls"):
                    asst_e["tool_calls"] = msg["tool_calls"]
                messages.append(asst_e)

                if mode == "done" and runner.action_turns >= 1:
                    break
                if code is None:
                    tr_na = runner.record_no_action_turn(mode, reason=mode, step_idx=turn_no)
                    if tc_id:
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"ERROR: {mode}. Call execute_code(code)."})
                    else:
                        messages.append({"role": "user", "content": f"No code executed ({mode}). Call execute_code(code), then reply DONE."})
                    if tr_na.circuit_broken:
                        break
                    continue

                tr = runner.execute_code(code, step_idx=turn_no)
                if tr.returncode != 0:
                    had_tool_error = True
                if first_rustc_ok is None and "rustc" in code:
                    first_rustc_ok = (tr.returncode == 0 and "error[" not in (tr.stderr or ""))
                obs = f"rc={tr.returncode}\nstdout:\n{tr.stdout[:1800]}\nstderr:\n{tr.stderr[:1800]}"
                if tc_id:
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": obs})
                else:
                    messages.append({"role": "user", "content": obs})

            no_act = runner.no_action_turns
            tot_turns = max(1, len(runner.turns))

        ev = _evaluate_project(ws, prj)
        return {
            "arm": arm_tag,
            "model": model,
            "effort": "default",
            "project_id": prj.project_id,
            "split": prj.split,
            "lang": prj.lang,
            "compiled": ev["compiled"],
            "compile_first_try": bool(first_rustc_ok) if first_rustc_ok is not None else ev["compiled"],
            "passed": ev["passed"],
            "cases_passed": ev["cases_passed"],
            "cases_total": ev["cases_total"],
            "had_tool_error": had_tool_error,
            "input_tokens": in_tok,
            "cache_creation_tokens": 0,
            "cache_read_tokens": cache_r,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "total_tokens": in_tok + out_tok,
            "truncation_hits": truncation_hits,
            "llm_calls": llm_calls,
            "no_action_turns": no_act,
            "total_turns": tot_turns,
            "no_action_ratio": round(no_act / tot_turns, 4),
            "wall_s": round(time.monotonic() - t0, 3),
            "cost_usd": 0.0,
        }


def _summarize_arm(runs: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(runs))
    passed = sum(1 for r in runs if r["passed"])
    tr_runs = [r for r in runs if r["split"] == "train"]
    ho_runs = [r for r in runs if r["split"] == "heldout"]
    cp = sum(r["cases_passed"] for r in runs)
    ct = max(1, sum(r["cases_total"] for r in runs))
    na = sum(r["no_action_turns"] for r in runs) / max(1, sum(r["total_turns"] for r in runs))
    return {
        "passed": passed,
        "total": len(runs),
        "pass_rate": round(passed / n, 4),
        "train_passed": sum(1 for r in tr_runs if r["passed"]),
        "train_total": len(tr_runs),
        "heldout_passed": sum(1 for r in ho_runs if r["passed"]),
        "heldout_total": len(ho_runs),
        "cases_passed": cp,
        "cases_total": ct,
        "case_pass_rate": round(cp / ct, 4),
        "input_tokens": sum(r["input_tokens"] for r in runs),
        "cache_creation_tokens": sum(r["cache_creation_tokens"] for r in runs),
        "cache_read_tokens": sum(r["cache_read_tokens"] for r in runs),
        "output_tokens": sum(r["output_tokens"] for r in runs),
        "thinking_tokens": sum(r["thinking_tokens"] for r in runs),
        "total_tokens": sum(r["total_tokens"] for r in runs),
        "truncation_hits": sum(r["truncation_hits"] for r in runs),
        "no_action_ratio": round(na, 4),
        "wall_s": round(sum(r["wall_s"] for r in runs), 2),
        "cost_usd": round(sum(r["cost_usd"] for r in runs), 5),
    }


# ---------------------------------------------------------------------------
# 3. Stage 2: Trace Cleaning, 4-Bucket Splitting, Runbook Distillation & OPD Export
# ---------------------------------------------------------------------------


def _distill_train_only_runbook(cleaned_train_traces: list[dict[str, Any]]) -> str:
    """Deterministically distill a strictly Train-only (PRJ1..PRJ4) coding & Rust porting runbook
    from cleaned Opus 5.5 + Sonnet 5.5 trajectories (ZERO PRJ5/PRJ6 target leakage!).
    """
    notes: list[str] = [
        "1. WORKFLOW DISCIPLINE (distilled from winning Opus 5.5 + Sonnet 5.5 traces on PRJ1..PRJ4):",
        "   - Turn 1: Write the complete implementation in one clean `Path(...).write_text(...)` cell and immediately run a comprehensive parity/unit test script inside the SAME `execute_code` call (avoids multi-turn drift).",
        "   - For Rust CLI ports: always compile with `/usr/bin/rustc -O src/main.rs -o target_bin` and diff stdout, stderr presence, AND exit codes against `/usr/bin/python3 reference.py` on both valid and malformed/error inputs.",
        "   - Keep pure stdlib Rust (`std::env`, `std::io`, `std::collections`, `std::process`); avoid borrowing conflicts by cloning small keys or indexing rather than holding overlapping `&mut` slices.",
        "   - Always test boundary/malformed cases explicitly: empty stdin/args, invalid syntax, division/zero/overflow bounds, negative integers, escaping/quoting edge cases, and non-zero exit codes.",
    ]
    # Mine any real (error -> fix) recovery lessons from Train-only cleaned traces
    err_lessons = 0
    for tr in cleaned_train_traces:
        if err_lessons >= 3:
            break
        if tr.get("split") != "train":
            continue
        for ev in tr.get("cleaned_events") or []:
            if ev.get("role") == "tool" and ev.get("is_error"):
                sig = str(ev.get("stderr") or "").strip().splitlines()
                if sig:
                    cand = f"   - Verified Train pitfall ({tr['project_id']}): avoid `{sig[-1][:100]}` by checking types/edge cases before compiling."
                    if screen_lesson(cand, max_chars=400).ok and not any(b in cand.lower() for b in ("cron", "expr_calc", "prj5", "prj6")):
                        notes.append(cand)
                        err_lessons += 1
                        break
    notes.append("2. STOP RULE: Once ALL positive AND negative/error parity tests pass with exit code 0, reply `DONE` immediately without extra edits.")
    card = "\n".join(notes)[:2200]
    # Hard anti-leakage assertion
    low = card.lower()
    for forbidden in ("prj5", "prj6", "cron_matcher", "expr_calc"):
        assert forbidden not in low, f"Held-out leakage in Train runbook: {forbidden}"
    return card


def _distill_same_project_structural_runbook(
    client: AnthropicMessagesClient,
    *,
    prj: BenchmarkProject,
    opus_cleaned_events: list[dict[str, Any]],
) -> str:
    """Distill a strictly CODE-FREE structural execution runbook from Opus 5.5's winning cleaned trace
    for the same project (step plan, data structures, edge cases, compiler/logic pitfalls — NO source code!).
    """
    # Summarize Opus's cleaned actions without copying source files verbatim
    action_summary = []
    for ev in opus_cleaned_events:
        if ev.get("role") == "assistant":
            txt = str(ev.get("content") or "")[:300]
            thk = str(ev.get("thinking") or "")[:400]
            if thk or txt:
                action_summary.append(f"[Turn {ev.get('turn', '?')}] think={thk} | text={txt}")
        elif ev.get("role") == "tool":
            action_summary.append(f"[Tool rc={ev.get('exit_code')}] {str(ev.get('stderr') or ev.get('stdout') or '')[:220]}")
    trace_digest = "\n".join(action_summary)[:2400]

    prompt = (
        f"You are distilling a concise, STRICTLY CODE-FREE structural runbook for project `{prj.project_id}` ({prj.title}) "
        f"from a verified passing Opus 5.5 execution trace.\n"
        f"RULES:\n"
        f"- Output 6–10 crisp bullet points covering: architecture/data structures, exact parsing/algorithm invariants, "
        f"tricky edge cases, error/exit-code contract, and verification steps.\n"
        f"- FORBIDDEN: Do NOT include code blocks (```), function bodies, or verbatim source code!\n"
        f"- Keep total output under 1200 characters.\n\n"
        f"--- Opus 5.5 Cleaned Trace Digest ---\n{trace_digest}"
    )
    status, resp, _ms, _cost = client.post_messages(
        {
            "model": "claude-haiku-5-5",
            "max_tokens": 512,
            "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": prompt}],
        },
        tag=f"distill_runbook:{prj.project_id}",
    )
    if status == 200:
        blocks = resp.get("content") if isinstance(resp.get("content"), list) else []
        txt = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
        # Strip any accidental code fences to guarantee strictly code-free runbook!
        txt = re.sub(r"```.*?```", "[code omitted]", txt, flags=re.S)
        if txt:
            return txt[:1400]
    return (
        f"Structural plan for {prj.project_id}: parse specification cleanly, separate lexer/parser/executor or "
        f"framing/replay layers, verify all boundary & malformed inputs return exact error codes, compile with rustc -O if Rust, then reply DONE."
    )


def _events_to_clean_sft_messages(events: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Convert cleaned trace events into SFT chat messages, dropping empty `no_action` assistant turns."""
    chat_msgs: list[dict[str, Any]] = []
    dropped_empty_asst = 0
    for ev in events:
        role = str(ev.get("role") or "user")
        if role == "assistant":
            content = str(ev.get("content") or "")
            tool_calls = ev.get("tool_calls") or []
            if not content.strip() and not tool_calls:
                dropped_empty_asst += 1
                continue
            m: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                m["tool_calls"] = tool_calls
            chat_msgs.append(m)
        elif role == "tool":
            chat_msgs.append({"role": "tool", "content": str(ev.get("content") or ev.get("stdout") or "")})
        else:
            chat_msgs.append({"role": role, "content": str(ev.get("content") or "")})
    return chat_msgs, dropped_empty_asst


def _validate_opd_sft_rows(opd_rows: Sequence[dict[str, Any]], quarantined_ids: set[str]) -> None:
    """Hard SFT-hygiene invariants: 0 held-out leakage, 0 quarantine leakage, 0 empty/consecutive assistant turns."""
    allowed_buckets = {BUCKET_CLEAN_ORACLE, BUCKET_ORGANIC_RECOVERED}
    for row in opd_rows:
        rid = str(row["id"])
        pid = str(row["project_id"])
        assert row.get("split") == "train" and not pid.startswith(("PRJ5", "PRJ6")), f"Held-out leakage in OPD SFT: {rid}"
        assert rid not in quarantined_ids, f"Quarantined run leaked into OPD SFT: {rid}"
        assert row.get("bucket") in allowed_buckets, f"Invalid SFT bucket for {rid}: {row.get('bucket')}"
        msgs = row.get("messages") or []
        assert len(msgs) >= 3, f"Degenerate conversation in {rid}"
        prev_role: str | None = None
        for idx, m in enumerate(msgs):
            role = str(m.get("role") or "")
            if role == "assistant":
                has_text = bool(str(m.get("content") or "").strip())
                has_tc = bool(m.get("tool_calls"))
                assert has_text or has_tc, f"Empty assistant turn at idx {idx} in {rid}"
            assert not (role == "assistant" and prev_role == "assistant"), (
                f"Consecutive assistant->assistant turns at idx {idx - 1}->{idx} in {rid}"
            )
            prev_role = role


def _load_splitter_bucket_map(out_dir: Path) -> tuple[dict[str, tuple[str, list[dict[str, Any]]]], set[str]]:
    """Read authoritative splitter outputs (`clean_oracle`, `organic_recovered`, `quarantine_forensic`)."""
    kept: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    quarantined: set[str] = set()
    for bucket, fname in (
        (BUCKET_CLEAN_ORACLE, "clean_oracle.jsonl"),
        (BUCKET_ORGANIC_RECOVERED, "organic_recovered.jsonl"),
    ):
        fpath = out_dir / fname
        if fpath.is_file():
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                rid = str(obj["run_id"])
                kept[rid] = (bucket, list(obj.get("events") or []))
    qpath = out_dir / "quarantine_forensic.jsonl"
    if qpath.is_file():
        for line in qpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            quarantined.add(str(obj["run_id"]))
    return kept, quarantined


def reexport_opd_sft_from_splitter(
    traces_dir: Path,
    report_json_path: Path,
    report_md_path: Path,
    projects: Sequence[ProjectSpec],
) -> dict[str, Any]:
    """Deterministic $0 re-export of `opd_sft_dataset.jsonl`, `cleaning_stats.json`, and report files from splitter JSONLs."""
    proj_by_id = {p.project_id: p for p in projects}
    kept_map, quarantined_ids = _load_splitter_bucket_map(traces_dir)

    # Gather authoritative clean_oracle + organic_recovered rows directly from splitter outputs
    splitter_objs: list[dict[str, Any]] = []
    for bucket, fname in (
        (BUCKET_CLEAN_ORACLE, "clean_oracle.jsonl"),
        (BUCKET_ORGANIC_RECOVERED, "organic_recovered.jsonl"),
    ):
        fpath = traces_dir / fname
        if fpath.is_file():
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    obj["_authoritative_bucket"] = bucket
                    splitter_objs.append(obj)
    splitter_objs.sort(key=lambda o: str(o["run_id"]))

    quarantined_train_excluded = 0
    qpath = traces_dir / "quarantine_forensic.jsonl"
    if qpath.is_file():
        for line in qpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            qobj = json.loads(line)
            qpid = str(qobj.get("objetivo_id") or "")
            if qpid in proj_by_id and proj_by_id[qpid].split == "train":
                quarantined_train_excluded += 1

    opd_rows: list[dict[str, Any]] = []
    heldout_leaked = 0
    dropped_empty_tot = 0
    bucket_counts: dict[str, int] = {BUCKET_CLEAN_ORACLE: 0, BUCKET_ORGANIC_RECOVERED: 0}

    for obj in splitter_objs:
        rid = str(obj["run_id"])
        pid = str(obj["objetivo_id"])
        pspec = proj_by_id[pid]
        if pspec.split != "train":
            continue
        if pid.startswith(("PRJ5", "PRJ6")):
            heldout_leaked += 1
            continue
        if rid in quarantined_ids:
            continue
        harness = str(obj.get("harness") or "")
        effort = harness.rsplit("_", 1)[-1] if "_" in harness else "unknown"
        bucket = str(obj["_authoritative_bucket"])
        chat_msgs, dropped_empty = _events_to_clean_sft_messages(obj.get("events") or [])
        dropped_empty_tot += dropped_empty
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
        opd_rows.append({
            "id": rid,
            "source_model": str(obj["model"]),
            "effort": effort,
            "project_id": pid,
            "split": "train",
            "lang": pspec.lang,
            "bucket": bucket,
            "messages": chat_msgs,
        })

    assert heldout_leaked == 0, "Held-out leakage in OPD SFT dataset!"
    _validate_opd_sft_rows(opd_rows, quarantined_ids)

    opd_path = traces_dir / "opd_sft_dataset.jsonl"
    opd_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in opd_rows) + ("\n" if opd_rows else ""),
        encoding="utf-8",
    )

    stats_path = traces_dir / "cleaning_stats.json"
    stats_summary = json.loads(stats_path.read_text(encoding="utf-8"))
    stats_summary["train_opd_sft_rows"] = len(opd_rows)
    stats_summary["heldout_leakage_rows"] = heldout_leaked
    stats_summary["quarantined_excluded_train_rows"] = quarantined_train_excluded
    stats_summary["empty_no_action_turns_dropped"] = dropped_empty_tot
    stats_summary["opd_bucket_counts"] = bucket_counts
    stats_path.write_text(json.dumps(stats_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = json.loads(report_json_path.read_text(encoding="utf-8"))
    report["stage2_cleaning"] = stats_summary
    json_txt = json.dumps(report, indent=2, ensure_ascii=False)
    md_txt = _render_markdown(report)

    raw_secrets: list[str] = []
    if SECRETS_ENV_PATH.is_file():
        for ln in SECRETS_ENV_PATH.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s.startswith("ANTHROPIC_API_KEY="):
                raw_secrets.append(s.split("=", 1)[1].strip().strip('"').strip("'"))
    leaks = _scan_secrets(json_txt, raw_secrets) + _scan_secrets(md_txt, raw_secrets)
    for fpath in traces_dir.glob("*"):
        if fpath.is_file():
            leaks.extend(_scan_secrets(fpath.read_bytes().decode("latin-1", errors="ignore"), raw_secrets))
    if leaks:
        raise RuntimeError(f"SECRET LEAK DETECTED: {leaks}")

    report_json_path.write_text(json_txt + "\n", encoding="utf-8")
    report_md_path.write_text(md_txt, encoding="utf-8")
    return {
        "train_opd_sft_rows": len(opd_rows),
        "quarantined_excluded_train_rows": quarantined_train_excluded,
        "empty_no_action_turns_dropped": dropped_empty_tot,
        "opd_bucket_counts": bucket_counts,
        "heldout_leakage_rows": heldout_leaked,
    }


def export_cleaned_traces_and_opd(
    stage1_runs: list[dict[str, Any]],
    projects: Sequence[BenchmarkProject],
    out_dir: Path,
) -> dict[str, Any]:
    """Run cortex.eigen.trace_cleaner + splitter on winning Opus/Sonnet traces and export Stage 2B OPD dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_cfg = TraceCleanConfig(
        scaffold_strip=True,
        collapse_loops=True,
        preserve_error_fix_pairs=True,
        secret_scrub=True,
        compact_outputs=True,
        trim_thinking=True,
    )

    winning_big = [
        r for r in stage1_runs
        if r["passed"] and r["model"] in ("claude-opus-5-5", "claude-sonnet-5-5") and r.get("trace_events")
    ]

    cleaned_records: list[dict[str, Any]] = []
    splitter_runs: list[dict[str, Any]] = []
    events_by_run: dict[str, list[dict[str, Any]]] = {}
    orig_bytes_tot = clean_bytes_tot = 0
    orig_tok_tot = clean_tok_tot = 0
    loops_collapsed_tot = secrets_scrubbed_tot = 0

    for idx, r in enumerate(winning_big):
        res = clean_trace_events(r["trace_events"], clean_cfg)
        st = res.stats
        orig_bytes_tot += st.orig_bytes
        clean_bytes_tot += st.cleaned_bytes
        orig_tok_tot += st.orig_tokens_est
        clean_tok_tot += st.cleaned_tokens_est
        loops_collapsed_tot += st.collapsed_loops
        secrets_scrubbed_tot += st.scrubbed_secrets

        run_id = f"c55_{idx:03d}_{r['arm']}_{r['project_id']}"
        rec = {
            "id": run_id,
            "model": r["model"],
            "effort": r["effort"],
            "arm": r["arm"],
            "project_id": r["project_id"],
            "split": r["split"],
            "lang": r["lang"],
            "passed": r["passed"],
            "had_tool_error": r["had_tool_error"],
            "no_action_ratio": r["no_action_ratio"],
            "cleaned_events": res.events,
            "stats": asdict(st),
        }
        cleaned_records.append(rec)

        n_tool_errs = sum(1 for e in res.events if e.get("role") == "tool" and e.get("is_error"))
        splitter_runs.append({
            "run_id": run_id,
            "objetivo_id": r["project_id"],
            "harness": f"claude55:{r['arm']}",
            "provider": "anthropic",
            "model": r["model"],
            "scaffold_level": "L2",
            "oracle_verdict": "pass" if r["passed"] else "fail",
            "n_tool_errors": n_tool_errs,
            "no_action_turns": int(r["no_action_turns"]),
            "total_turns": int(r["total_turns"]),
            "no_action_ratio": float(r["no_action_ratio"]),
            "meta": {"split": r["split"], "effort": r["effort"], "project_id": r["project_id"]},
        })
        events_by_run[run_id] = list(res.events)

    split_report = split_traces(splitter_runs, events_by_run, out_dir=out_dir)
    kept_map, quarantined_ids = _load_splitter_bucket_map(out_dir)
    quarantined_ids |= set(split_report.quarantine_reasons.keys())

    # Export STRICTLY Train-only (PRJ1..PRJ4) non-quarantined OPD/SFT dataset for @spec-trainer (ZERO PRJ5/PRJ6 leakage!)
    opd_path = out_dir / "opd_sft_dataset.jsonl"
    opd_rows: list[dict[str, Any]] = []
    heldout_leaked = 0
    quarantined_train_excluded = 0
    dropped_empty_tot = 0
    opd_bucket_counts: dict[str, int] = {BUCKET_CLEAN_ORACLE: 0, BUCKET_ORGANIC_RECOVERED: 0}
    for rec in cleaned_records:
        if rec["split"] != "train":
            continue
        if rec["project_id"].startswith(("PRJ5", "PRJ6")):
            heldout_leaked += 1
            continue
        rid = rec["id"]
        if rid in quarantined_ids or rid not in kept_map:
            quarantined_train_excluded += 1
            continue
        auth_bucket, auth_events = kept_map[rid]
        chat_msgs, dropped_empty = _events_to_clean_sft_messages(auth_events)
        dropped_empty_tot += dropped_empty
        opd_bucket_counts[auth_bucket] = opd_bucket_counts.get(auth_bucket, 0) + 1
        opd_rows.append({
            "id": rid,
            "source_model": rec["model"],
            "effort": rec["effort"],
            "project_id": rec["project_id"],
            "split": "train",
            "lang": rec["lang"],
            "bucket": auth_bucket,
            "messages": chat_msgs,
        })
    assert heldout_leaked == 0, "Held-out leakage in OPD SFT dataset!"
    _validate_opd_sft_rows(opd_rows, quarantined_ids)
    opd_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in opd_rows) + ("\n" if opd_rows else ""), encoding="utf-8")

    # Export exact project manifest so @spec-trainer evaluates LFM3-1.7B on identical bwrap oracles
    manifest_path = out_dir / "projects_manifest.json"
    manifest_path.write_text(
        json.dumps({"projects": [p.to_manifest_dict() for p in projects]}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    stats_summary = {
        "winning_opus_sonnet_traces": len(cleaned_records),
        "train_opd_sft_rows": len(opd_rows),
        "heldout_leakage_rows": heldout_leaked,
        "quarantined_excluded_train_rows": quarantined_train_excluded,
        "empty_no_action_turns_dropped": dropped_empty_tot,
        "opd_bucket_counts": opd_bucket_counts,
        "original_bytes": orig_bytes_tot,
        "cleaned_bytes": clean_bytes_tot,
        "compression_ratio": round(clean_bytes_tot / max(1, orig_bytes_tot), 4),
        "original_tokens_est": orig_tok_tot,
        "cleaned_tokens_est": clean_tok_tot,
        "loops_collapsed": loops_collapsed_tot,
        "secrets_scrubbed": secrets_scrubbed_tot,
        "split_counts": dict(split_report.counts),
        "opd_sft_dataset_path": str(opd_path),
        "projects_manifest_path": str(manifest_path),
    }
    (out_dir / "cleaning_stats.json").write_text(json.dumps(stats_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"stats": stats_summary, "cleaned_records": cleaned_records}


def _scan_secrets(text: str, raw_secrets: Sequence[str]) -> list[str]:
    leaks: list[str] = []
    for idx, s in enumerate(raw_secrets):
        sv = (s or "").strip()
        if sv and len(sv) >= 8 and sv in text:
            leaks.append(f"raw_secret_{idx}")
    for pat in ("sk-ant-", "sk-or-v1-", "Bearer sk-"):
        if pat in text:
            leaks.append(f"pattern:{pat}")
    return leaks


def _make_lan_wire_caller(wire_chat_url: str, *, timeout_s: float = 150.0) -> Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]:
    def call(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8")
        for attempt in range(3):
            t_req = time.monotonic()
            req = urllib.request.Request(wire_chat_url, data=data, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as r:
                    return r.status, json.loads(r.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as e:
                raw = e.read().decode("utf-8", errors="replace")
                if e.code in (429, 500, 502, 503, 504) and attempt < 2 and (time.monotonic() - t_req) < 30.0:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return e.code, {"error": raw[:200]}
            except Exception as e:  # noqa: BLE001
                if attempt < 2 and (time.monotonic() - t_req) < 30.0:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return 0, {"error": str(e)}
        return 0, {"error": "exhausted"}
    return call


def _render_markdown(rep: dict[str, Any]) -> str:
    b = rep["budget"]
    cs = rep["stage2_cleaning"]
    lines = [
        "# Mission `#185` — Full 12-Arm `Claude 5.5` (`Haiku`/`Sonnet`/`Opus` × `low`/`medium`/`high`/`max`) + Anti-Spoof + AutoCalib + Live Trace-Transfer Report",
        "",
        f"- **Generated (UTC):** `{rep['generated_at']}` | **CPU-only `VmHWM`:** `{rep['peak_host_rss_mib']} MiB` (zero GPU/Colab/live-`cortex/data` touch)",
        f"- **Anthropic API (`[MEDIDO]`):** Native `POST /v1/messages`, `thinking={{\"type\":\"adaptive\"}}` + `output_config={{\"effort\": \"low\"|\"medium\"|\"high\"|\"max\"}}`",
        f"- **Total Measured Anthropic Spend:** **`${b['total_cost_usd']:.4f}`** / `${b['hard_cap_usd']:.2f}` hard cap (`{b['total_calls']}` calls)",
        f"- **Calibrations (`bwrap`):** 6-Project Suite (`PRJ1..PRJ6`, `66` cases) = `{sum(1 for p in rep['project_calibration']['projects'] if p['ok'])}/6` PASS | AutoCalib (`W1..W2+C1..C6`) = `{sum(1 for t in rep['autocalib_calibration']['tasks'] if t['ok'])}/8` PASS",
        f"- **Secret Leak Scan:** `{'CLEAN (0 leaks)' if not rep['secret_leaks'] else rep['secret_leaks']}`",
        "",
        "## 1. Stage 1 — Full 12-Arm `Claude 5.5` Effort Matrix + `Qwen4-35B` Baseline (`PRJ1..PRJ6`, `66` Oracle Cases in `bwrap`)",
        "",
        "| Arm (`Model × Effort`) | Overall PASS (`6`) | Train (`4`) | Held-Out (`2`) | Cases (`66`) | Think Tok | Cache Read | Total Tok | Wall (s) | Cost ($) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, sm in rep["stage1_matrix"]["summaries"].items():
        lines.append(
            f"| **`{arm_name}`** | **{sm['passed']}/{sm['total']} ({sm['pass_rate']*100:.1f}%)** | "
            f"{sm['train_passed']}/{sm['train_total']} | {sm['heldout_passed']}/{sm['heldout_total']} | "
            f"{sm['cases_passed']}/{sm['cases_total']} ({sm['case_pass_rate']*100:.1f}%) | "
            f"{sm['thinking_tokens']:,} | {sm['cache_read_tokens']:,} | {sm['total_tokens']:,} | "
            f"{sm['wall_s']:.1f} | **${sm['cost_usd']:.4f}** |"
        )

    lines += [
        "",
        "## 2. Stage 2 — Trace Cleaning (`trace_cleaner.py` + `splitter.py`) & Stage 2A Live Trace-Transfer (`BEFORE` vs `AFTER`)",
        "",
        f"- **Cleaned Winning `Opus 5.5` + `Sonnet 5.5` Traces:** `{cs['winning_opus_sonnet_traces']}` trajectories | "
        f"Bytes `{cs['original_bytes']:,} -> {cs['cleaned_bytes']:,}` (`{cs['compression_ratio']*100:.1f}%`) | "
        f"Loops collapsed: `{cs['loops_collapsed']}` | Secrets scrubbed: `{cs['secrets_scrubbed']}` | "
        f"Splitter buckets: `{cs['split_counts']}`",
        f"- **Stage 2B Handoff (`@spec-trainer` GPU 0):** `{cs['opd_sft_dataset_path']}` (`{cs['train_opd_sft_rows']}` strictly Train-only `PRJ1..PRJ4` rows, **`heldout_leakage_rows={cs['heldout_leakage_rows']}`**) + `{cs['projects_manifest_path']}`",
        "",
        "### Stage 2A(i) — Strictly HELD-OUT Generalization (`PRJ5`, `PRJ6` using Train-Only `PRJ1..PRJ4` Opus/Sonnet Runbook, ZERO Target Leakage)",
        "",
        "| Target Model | Condition | Held-Out PASS (`2`) | Held-Out Cases (`24`) | Total Tok | Wall (s) | Cost ($) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rep["stage2a_transfer"]["heldout_comparison"]:
        lines.append(
            f"| `{row['model']}` | `{row['condition']}` | **{row['passed']}/{row['total']}** | "
            f"{row['cases_passed']}/{row['cases_total']} ({row['case_rate']*100:.1f}%) | "
            f"{row['total_tokens']:,} | {row['wall_s']:.1f} | ${row['cost_usd']:.4f} |"
        )

    lines += [
        "",
        "### Stage 2A(ii) — Same-Project Code-Free Structural Runbook Transfer (Distilled from Opus 5.5 Winning Traces)",
        "",
        "| Target Model | Project | BEFORE (Stage 1) | AFTER (+Opus Structural Runbook) | ΔCases | ΔTok |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rep["stage2a_transfer"]["same_project_transfers"]:
        b0, b1 = row["before"], row["after"]
        lines.append(
            f"| `{row['target_model']}` | `{row['project_id']}` | "
            f"{'PASS' if b0['passed'] else 'FAIL'} ({b0['cases_passed']}/{b0['cases_total']}, {b0['total_tokens']:,}t) | "
            f"**{'PASS' if b1['passed'] else 'FAIL'} ({b1['cases_passed']}/{b1['cases_total']}, {b1['total_tokens']:,}t)** | "
            f"{b1['cases_passed'] - b0['cases_passed']:+d} | {b1['total_tokens'] - b0['total_tokens']:+,} |"
        )

    lines += [
        "",
        "## 3. Live Anti-Spoofing (`Haiku 5.5`, `Sonnet 5.5`, `Opus 5.5`, `Qwen4-35B`) & 3-Level `AutoCalib` Summary",
        "",
        "| Scenario | Claimed Model | True Backend | Verdict | Sim to Claimed | Best Match (Sim) |",
        "|---|---|---|---|---:|---|",
    ]
    for sc in rep["antispoof"]["spoof_tests"]:
        v = sc["verdict"]
        ss = f"{v['similarity_to_claimed']:.3f}" if v["similarity_to_claimed"] is not None else "n/a"
        lines.append(
            f"| `{sc['scenario']}` | `{sc['claimed_model']}` | `{sc['true_backend_label']}` | "
            f"**`{v['verdict_code']}`** | {ss} | `{v['best_behavioral_match']}` ({v['best_match_similarity']:.3f}) |"
        )

    lines += [
        "",
        "### 3-Level `AutoCalib` (`L0_silent` vs `L1_on_error` vs `L2_self_ssd`, Isolated SQLite DB)",
        "",
        "| Model | `L0_silent` | `L1_on_error` | `L2_self_ssd` | Recommended | Auto-Silenced? |",
        "|---|---|---|---|---|:---:|",
    ]
    for lbl, cal in rep["autocalib"]["calibrations"].items():
        lm = cal["level_metrics"]
        def _fc(lv: str) -> str:
            m = lm[lv]
            return f"{m['tasks_passed']}/{m['tasks_total']} ({m['cases_passed']}/{m['cases_total']}, {m['total_tokens']:,}t)"
        lines.append(
            f"| **`{lbl}`** | {_fc(SCAFFOLD_L0_SILENT)} | {_fc(SCAFFOLD_L1_ON_ERROR)} | {_fc(SCAFFOLD_L2_SELF_SSD)} | "
            f"**`{cal['recommended_scaffold']}`** | {'YES' if cal['auto_silenced'] else 'NO'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mission #185: 12-Arm Claude 5.5 + Trace-Transfer Benchmark")
    ap.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--traces-dir", type=Path, default=DEFAULT_TRACES_DIR)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reexport-opd-only", action="store_true", help="Zero-spend deterministic re-export of opd_sft_dataset.jsonl + reports from saved splitter JSONLs")
    args = ap.parse_args(argv)

    if args.reexport_opd_only:
        projects = build_6_projects()
        res = reexport_opd_sft_from_splitter(
            args.traces_dir,
            args.out_dir / "claude55_eigen_report.json",
            args.out_dir / "claude55_eigen_report.md",
            projects,
        )
        print("REEXPORT_OK:", json.dumps(res))
        return 0

    require_bwrap()
    anth_key = _load_anthropic_api_key()
    ledger = BudgetLedger(hard_cap_usd=args.budget_usd)
    client = AnthropicMessagesClient(anth_key, ledger)

    projects = build_6_projects()
    print("[1/6] Calibrating 6-project suite (66 cases) & 8 autocalib tasks inside fail-closed bwrap...")
    prj_cal = calibrate_6_projects(projects)
    assert prj_cal["ok"], f"6-project calibration FAILED: {prj_cal}"
    ac_cal = calibrate_task_suite()
    assert ac_cal["ok"], f"AutoCalib calibration FAILED: {ac_cal}"
    print(f"      6-Project Calibration: 6/6 PASS (66 cases) | AutoCalib: 8/8 PASS.")

    lan_specs = discover_live_models(include_only={"qwen4-35b-lan3090"}, probe=True, probe_timeout_s=20.0)
    assert lan_specs, "qwen4-35b-lan3090 unreachable!"
    q_spec = lan_specs[0]
    raw_secrets = [anth_key, q_spec.api_key or ""]

    ckpt_dir = args.out_dir / ".claude55_m185_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        for old in ckpt_dir.glob("*.json"):
            old.unlink()

    with LiveWireEnv(lan_specs, port=0, fallback_ephemeral=True) as wire:
        lan_caller = _make_lan_wire_caller(f"{wire.base_url}/v1/chat/completions")

        # =====================================================================
        # [2/6] Live Anti-Spoofing (Haiku 5.5, Sonnet 5.5, Opus 5.5, Qwen4-35B)
        # =====================================================================
        print("[2/6] Running Live Anti-Spoofing across all 4 models (Haiku, Sonnet, Opus 5.5 + Qwen4-35B)...")
        as_ckpt = ckpt_dir / "stage0_antispoof.json"
        if args.resume and as_ckpt.is_file():
            as_d = json.loads(as_ckpt.read_text(encoding="utf-8"))
            fps = {
                k: EndpointFingerprint(
                    claimed_model=v["claimed_model"], provider=v["provider"],
                    behavior_sha256=v["behavior_sha256"], text_behavior_sha256=v["text_behavior_sha256"],
                    logprob_sha256=v.get("logprob_sha256"), logprobs_supported=bool(v.get("logprobs_supported")),
                    capability_score=float(v.get("capability_score", 0.0)), capability_tier=str(v.get("capability_tier", "unknown")),
                    capability_vector=dict(v.get("capability_vector") or {}), response_vector=dict(v.get("response_vector") or {}),
                    logprob_signature=dict(v.get("logprob_signature") or {}), logprob_quantized=dict(v.get("logprob_quantized") or {}),
                    response_support=dict(v.get("response_support") or {}), mean_latency_ms=float(v.get("mean_latency_ms", 0.0)),
                )
                for k, v in as_d["fingerprints"].items()
            }
            spoof_tests = as_d["spoof_tests"]
            pairwise = as_d["pairwise_similarity"]
            print(f"      Resumed Anti-Spoofing checkpoint ({len(spoof_tests)} scenarios).")
        else:
            fp_callers = {
                m: client.as_openai_caller(m, effort="low", use_adaptive_thinking=False, enable_cache=False)
                for m in CLAUDE_MODELS
            }
            fps = {}
            for m in CLAUDE_MODELS:
                fps[m] = fingerprint_endpoint(m, provider="anthropic", caller=fp_callers[m], tiebreak_samples=3)
            fps["qwen4-35b-lan3090"] = fingerprint_endpoint(q_spec.model, provider=q_spec.provider, caller=lan_caller, tiebreak_samples=1)
            registry = list(fps.values())
            for lbl, fp in fps.items():
                rv = fp.response_vector
                print(f"      {lbl:20s} | lp={str(fp.logprobs_supported):5s} | sha={fp.behavior_sha256[:16]} | noun={rv.get('p_tiebreak_noun')} int={rv.get('p_tiebreak_int')} color={rv.get('p_tiebreak_color')} city={rv.get('p_tiebreak_city')}")

            def _qwen_as(fake_name: str):
                def c(p: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                    p2 = dict(p)
                    p2["model"] = q_spec.model
                    st, r = lan_caller(p2)
                    if isinstance(r, dict):
                        r["model"] = fake_name
                    return st, r
                return c

            spoof_tests = []
            for scen, claimed, true_lbl, clr, tsamp in [
                ("spoof_qwen4_as_opus55", "claude-opus-5-5", "qwen4-35b-lan3090", _qwen_as("claude-opus-5-5"), 1),
                ("spoof_qwen4_as_sonnet55", "claude-sonnet-5-5", "qwen4-35b-lan3090", _qwen_as("claude-sonnet-5-5"), 1),
                ("spoof_haiku55_as_sonnet55", "claude-sonnet-5-5", "claude-haiku-5-5", fp_callers["claude-haiku-5-5"], 2),
                ("spoof_haiku55_as_opus55", "claude-opus-5-5", "claude-haiku-5-5", fp_callers["claude-haiku-5-5"], 2),
                ("genuine_retest_haiku55", "claude-haiku-5-5", "claude-haiku-5-5", fp_callers["claude-haiku-5-5"], 2),
                ("genuine_retest_sonnet55", "claude-sonnet-5-5", "claude-sonnet-5-5", fp_callers["claude-sonnet-5-5"], 2),
                ("genuine_retest_opus55", "claude-opus-5-5", "claude-opus-5-5", fp_callers["claude-opus-5-5"], 2),
                ("genuine_retest_qwen4", q_spec.model, "qwen4-35b-lan3090", lan_caller, 1),
            ]:
                obs = fingerprint_endpoint(claimed, provider="probe", caller=clr, tiebreak_samples=tsamp)
                v = detect_spoof(claimed, obs, registry)
                spoof_tests.append({"scenario": scen, "claimed_model": claimed, "true_backend_label": true_lbl, "verdict": v.to_dict()})
                print(f"      {scen:28s}: {v.verdict_code:19s} | sim_claimed={v.similarity_to_claimed} match={v.best_behavioral_match} ({v.best_match_similarity:.3f})")

            pairwise = {
                la: {lb: asdict(compare_fingerprints(fpa, fpb)) for lb, fpb in fps.items()}
                for la, fpa in fps.items()
            }
            as_ckpt.write_text(
                json.dumps({"fingerprints": {k: v.to_dict() for k, v in fps.items()}, "spoof_tests": spoof_tests, "pairwise_similarity": pairwise}, indent=2),
                encoding="utf-8",
            )
        print(f"      [Budget after Anti-Spoof] ${ledger.total_cost_usd:.4f} / ${ledger.hard_cap_usd:.2f}")

        # =====================================================================
        # [3/6] Stage 1 — Full 12-Arm Claude 5.5 Matrix + Qwen4-35B Baseline
        # =====================================================================
        print("[3/6] Stage 1 — Running 12 Claude 5.5 arms (Haiku/Sonnet/Opus x low/medium/high/max) + Qwen4-35B across PRJ1..PRJ6...")
        stage1_runs_by_arm: dict[str, list[dict[str, Any]]] = {}

        def _run_model_lane(model_id: str) -> dict[str, list[dict[str, Any]]]:
            short = model_id.replace("claude-", "").replace("-5-5", "55")
            out_lane: dict[str, list[dict[str, Any]]] = {}
            for eff in EFFORT_TIERS:
                arm_tag = f"{short}_{eff}"
                arm_runs = []
                for prj in projects:
                    ck = ckpt_dir / f"s1_{arm_tag}_{prj.project_id}.json"
                    if args.resume and ck.is_file():
                        r = json.loads(ck.read_text(encoding="utf-8"))
                        # Credit prior resumed spend into BudgetLedger so total_cost_usd & $35 cap stay exact!
                        ledger.record(
                            r["model"],
                            input_tokens=int(r.get("input_tokens") or 0),
                            cache_creation_tokens=int(r.get("cache_creation_tokens") or 0),
                            cache_read_tokens=int(r.get("cache_read_tokens") or 0),
                            output_tokens=int(r.get("output_tokens") or 0),
                            thinking_tokens=int(r.get("thinking_tokens") or 0),
                            latency_ms=int(float(r.get("wall_s") or 0.0) * 1000),
                        )
                    else:
                        r = run_claude_project(
                            client, model=model_id, effort=eff, arm_tag=arm_tag, prj=prj,
                            max_turns=args.max_turns, max_tokens=16384,
                        )
                        ck.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
                    arm_runs.append(r)
                    print(
                        f"      [{arm_tag:14s}] {prj.project_id:24s} ({prj.split:7s}): "
                        f"{'PASS' if r['passed'] else 'FAIL'} ({r['cases_passed']:2d}/{r['cases_total']:2d}) "
                        f"thk={r['thinking_tokens']:5d}t cr={r['cache_read_tokens']:5d}t tot={r['total_tokens']:6d}t "
                        f"wall={r['wall_s']:5.1f}s ${r['cost_usd']:.4f} [cum=${ledger.total_cost_usd:.4f}]"
                    )
                out_lane[arm_tag] = arm_runs
            return out_lane

        def _run_qwen_lane() -> dict[str, list[dict[str, Any]]]:
            arm_tag = "qwen4_35b_lan"
            arm_runs = []
            for prj in projects:
                ck = ckpt_dir / f"s1_{arm_tag}_{prj.project_id}.json"
                if args.resume and ck.is_file():
                    r = json.loads(ck.read_text(encoding="utf-8"))
                else:
                    r = run_openai_project(
                        lan_caller, model=q_spec.model, arm_tag=arm_tag, prj=prj,
                        max_turns=args.max_turns, max_tokens=8192,
                    )
                    ck.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
                arm_runs.append(r)
                print(
                    f"      [{arm_tag:14s}] {prj.project_id:24s} ({prj.split:7s}): "
                    f"{'PASS' if r['passed'] else 'FAIL'} ({r['cases_passed']:2d}/{r['cases_total']:2d}) "
                    f"thk={r['thinking_tokens']:5d}t tot={r['total_tokens']:6d}t wall={r['wall_s']:5.1f}s ($0)"
                )
            return {arm_tag: arm_runs}

        # Run 4 independent lanes concurrently: Haiku, Sonnet, Opus, and local LAN Qwen4!
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_run_model_lane, m) for m in CLAUDE_MODELS]
            futs.append(ex.submit(_run_qwen_lane))
            for fut in futs:
                stage1_runs_by_arm.update(fut.result())

        # Canonical ordering for scoreboard
        ordered_arms = [f"{m.replace('claude-','').replace('-5-5','55')}_{e}" for m in CLAUDE_MODELS for e in EFFORT_TIERS] + ["qwen4_35b_lan"]
        stage1_summaries = {a: _summarize_arm(stage1_runs_by_arm[a]) for a in ordered_arms}
        all_stage1_runs = [r for a in ordered_arms for r in stage1_runs_by_arm[a]]
        print(f"      [Budget after Stage 1 (78 runs)] ${ledger.total_cost_usd:.4f} / ${ledger.hard_cap_usd:.2f}")

        # =====================================================================
        # [4/6] Stage 2 — Clean Winning Opus/Sonnet Traces + Split + OPD Export
        # =====================================================================
        print("[4/6] Stage 2 — Cleaning winning Opus/Sonnet traces via trace_cleaner.py + splitter.py & exporting OPD SFT dataset...")
        clean_out = export_cleaned_traces_and_opd(all_stage1_runs, projects, args.traces_dir)
        cs = clean_out["stats"]
        cleaned_records = clean_out["cleaned_records"]
        print(
            f"      Cleaned {cs['winning_opus_sonnet_traces']} traces: {cs['original_bytes']:,}B -> {cs['cleaned_bytes']:,}B "
            f"({cs['compression_ratio']*100:.1f}%), loops_collapsed={cs['loops_collapsed']}, "
            f"opd_sft_rows={cs['train_opd_sft_rows']} (heldout_leakage={cs['heldout_leakage_rows']})"
        )

        # =====================================================================
        # [5/6] Stage 2A — Live Trace-Transfer BEFORE vs AFTER (Haiku-low & Qwen4)
        # =====================================================================
        print("[5/6] Stage 2A — Live In-Context Trace-Transfer (Held-Out PRJ5..PRJ6 + Same-Project Runbook)...")
        train_runbook = _distill_train_only_runbook(cleaned_records)
        heldout_prjs = [p for p in projects if p.split == "heldout"]

        # 2A(i): Strictly HELD-OUT PRJ5..PRJ6 using Train-only (PRJ1..PRJ4) Opus/Sonnet runbook
        haiku_ho_after = [
            run_claude_project(
                client, model="claude-haiku-5-5", effort="low", arm_tag="haiku55_low_plus_train_traces",
                prj=p, runbook_suffix=train_runbook, max_turns=args.max_turns, max_tokens=16384,
            )
            for p in heldout_prjs
        ]
        qwen_ho_after = [
            run_openai_project(
                lan_caller, model=q_spec.model, arm_tag="qwen4_plus_train_traces",
                prj=p, runbook_suffix=train_runbook, max_turns=args.max_turns, max_tokens=8192,
            )
            for p in heldout_prjs
        ]

        def _ho_row(model_lbl: str, cond: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
            cp = sum(r["cases_passed"] for r in runs)
            ct = max(1, sum(r["cases_total"] for r in runs))
            return {
                "model": model_lbl,
                "condition": cond,
                "passed": sum(1 for r in runs if r["passed"]),
                "total": len(runs),
                "cases_passed": cp,
                "cases_total": ct,
                "case_rate": round(cp / ct, 4),
                "total_tokens": sum(r["total_tokens"] for r in runs),
                "wall_s": round(sum(r["wall_s"] for r in runs), 2),
                "cost_usd": round(sum(r["cost_usd"] for r in runs), 5),
                "per_project": [{k: r[k] for k in ("project_id", "passed", "cases_passed", "cases_total", "total_tokens", "wall_s", "cost_usd")} for r in runs],
            }

        haiku_ho_before = [r for r in stage1_runs_by_arm["haiku55_low"] if r["split"] == "heldout"]
        qwen_ho_before = [r for r in stage1_runs_by_arm["qwen4_35b_lan"] if r["split"] == "heldout"]
        heldout_comparison = [
            _ho_row("claude-haiku-5-5 (low)", "BEFORE (0 traces)", haiku_ho_before),
            _ho_row("claude-haiku-5-5 (low)", "AFTER (+Train PRJ1..4 Opus/Sonnet Runbook)", haiku_ho_after),
            _ho_row("qwen4-35b-lan3090", "BEFORE (0 traces)", qwen_ho_before),
            _ho_row("qwen4-35b-lan3090", "AFTER (+Train PRJ1..4 Opus/Sonnet Runbook)", qwen_ho_after),
        ]
        for hr in heldout_comparison:
            print(f"      [2A-i HeldOut] {hr['model']:22s} | {hr['condition']:42s} | {hr['passed']}/{hr['total']} ({hr['cases_passed']}/{hr['cases_total']}) tok={hr['total_tokens']:,}")

        # 2A(ii): Same-Project Code-Free Structural Runbook Distillation on failed tasks (plus up to 2 heldout/hardest if all passed!)
        opus_best_by_prj: dict[str, dict[str, Any]] = {}
        for rec in cleaned_records:
            if rec["model"] == "claude-opus-5-5" and rec["project_id"] not in opus_best_by_prj:
                opus_best_by_prj[rec["project_id"]] = rec
        for rec in cleaned_records:
            if rec["project_id"] not in opus_best_by_prj:
                opus_best_by_prj[rec["project_id"]] = rec

        same_project_transfers: list[dict[str, Any]] = []
        prj_map = {p.project_id: p for p in projects}
        runbook_cache: dict[str, str] = {}

        def _get_struct_rb(pid: str) -> str:
            if pid not in runbook_cache:
                rec = opus_best_by_prj.get(pid)
                evs = rec["cleaned_events"] if rec else []
                runbook_cache[pid] = _distill_same_project_structural_runbook(client, prj=prj_map[pid], opus_cleaned_events=evs)
            return runbook_cache[pid]

        # Test Haiku-low on any failed projects (or PRJ5, PRJ6 if Haiku-low passed all 6 to measure token/efficiency shift!)
        haiku_failed_pids = [r["project_id"] for r in stage1_runs_by_arm["haiku55_low"] if not r["passed"]]
        haiku_targets = haiku_failed_pids if haiku_failed_pids else ["PRJ5_rs_cron_matcher_cli", "PRJ6_rs_expr_calc_cli"]
        haiku_b_map = {r["project_id"]: r for r in stage1_runs_by_arm["haiku55_low"]}
        for pid in haiku_targets:
            rb = _get_struct_rb(pid)
            r_after = run_claude_project(
                client, model="claude-haiku-5-5", effort="low", arm_tag="haiku55_low_same_prj_runbook",
                prj=prj_map[pid], runbook_suffix=rb, max_turns=args.max_turns, max_tokens=16384,
            )
            r_before = haiku_b_map[pid]
            same_project_transfers.append({
                "target_model": "claude-haiku-5-5 (low)",
                "project_id": pid,
                "runbook_chars": len(rb),
                "before": {k: r_before[k] for k in ("passed", "cases_passed", "cases_total", "total_tokens", "wall_s", "cost_usd")},
                "after": {k: r_after[k] for k in ("passed", "cases_passed", "cases_total", "total_tokens", "wall_s", "cost_usd")},
            })
            print(f"      [2A-ii SamePrj] Haiku-low on {pid}: {r_before['cases_passed']}/{r_before['cases_total']} -> {r_after['cases_passed']}/{r_after['cases_total']} (tok {r_before['total_tokens']:,}->{r_after['total_tokens']:,})")

        # Test Qwen4-35B on ALL failed projects (or PRJ5, PRJ6 if Qwen4 passed all 6!)
        qwen_failed_pids = [r["project_id"] for r in stage1_runs_by_arm["qwen4_35b_lan"] if not r["passed"]]
        qwen_targets = qwen_failed_pids if qwen_failed_pids else ["PRJ5_rs_cron_matcher_cli", "PRJ6_rs_expr_calc_cli"]
        qwen_b_map = {r["project_id"]: r for r in stage1_runs_by_arm["qwen4_35b_lan"]}
        for pid in qwen_targets:
            rb = _get_struct_rb(pid)
            r_after = run_openai_project(
                lan_caller, model=q_spec.model, arm_tag="qwen4_same_prj_runbook",
                prj=prj_map[pid], runbook_suffix=rb, max_turns=args.max_turns, max_tokens=8192,
            )
            r_before = qwen_b_map[pid]
            same_project_transfers.append({
                "target_model": "qwen4-35b-lan3090",
                "project_id": pid,
                "runbook_chars": len(rb),
                "before": {k: r_before[k] for k in ("passed", "cases_passed", "cases_total", "total_tokens", "wall_s", "cost_usd")},
                "after": {k: r_after[k] for k in ("passed", "cases_passed", "cases_total", "total_tokens", "wall_s", "cost_usd")},
            })
            print(f"      [2A-ii SamePrj] Qwen4-35B on {pid}: {r_before['cases_passed']}/{r_before['cases_total']} -> {r_after['cases_passed']}/{r_after['cases_total']} (tok {r_before['total_tokens']:,}->{r_after['total_tokens']:,})")

        # =====================================================================
        # [6/6] 3-Level AutoCalib (Haiku 5.5, Sonnet 5.5, Opus 5.5 -> isolated DB)
        # =====================================================================
        print(f"[6/6] Running 3-Level AutoCalib (L0/L1/L2) across Claude 5.5 models (spent=${ledger.total_cost_usd:.4f}/${ledger.hard_cap_usd:.2f})...")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        iso_db = args.out_dir / "claude55_autocalib_isolated.db"
        for p_rm in (iso_db, Path(f"{iso_db}-wal"), Path(f"{iso_db}-shm")):
            if p_rm.exists():
                p_rm.unlink()

        calibrations: dict[str, dict[str, Any]] = {}

        def _cal_one(m_id: str) -> tuple[str, Any]:
            ac_clr = client.as_openai_caller(m_id, effort="low", use_adaptive_thinking=True, enable_cache=True)
            cres = calibrate_scaffold_for_model(
                m_id, fps[m_id], caller=ac_clr, max_turns=4, max_tokens=4096, via_wire=False,
            )
            return m_id, cres

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            for m_id, cres in ex.map(_cal_one, CLAUDE_MODELS):
                calibrations[m_id] = cres.to_dict()
                save_calibrated_profile(iso_db, fps[m_id], cres)
                print(f"      => [{m_id}] recommended={cres.recommended_scaffold} auto_silenced={cres.auto_silenced} | {cres.reason} [cum=${ledger.total_cost_usd:.4f}]")

        profiles = load_calibrated_profiles(iso_db)
        con = ctrlmod.connect_control(iso_db)
        try:
            arms = ctrlmod.list_bandit_arms(con, domain="autocalib")
        finally:
            con.close()

    # Strip raw trace_events from main report JSON (they live cleanly in claude55_clean_traces/) to keep report crisp
    compact_runs = [{k: v for k, v in r.items() if k != "trace_events"} for r in all_stage1_runs]

    report: dict[str, Any] = {
        "generated_at": _utc_now(),
        "mission": "#185_claude55_12arm_and_trace_transfer",
        "peak_host_rss_mib": _peak_rss_mib(),
        "budget": ledger.summary(),
        "project_calibration": prj_cal,
        "autocalib_calibration": ac_cal,
        "stage1_matrix": {
            "ordered_arms": ordered_arms,
            "summaries": stage1_summaries,
            "runs": compact_runs,
        },
        "stage2_cleaning": cs,
        "stage2a_transfer": {
            "train_only_runbook": train_runbook,
            "heldout_comparison": heldout_comparison,
            "same_project_transfers": same_project_transfers,
        },
        "antispoof": {
            "fingerprints": {k: v.to_dict() for k, v in fps.items()},
            "pairwise_similarity": pairwise,
            "spoof_tests": spoof_tests,
        },
        "autocalib": {
            "calibrations": calibrations,
            "isolated_db": str(iso_db),
            "db_summary": {
                "profiles_count": len(profiles),
                "bandit_arms_count": len(arms),
                "bandit_arms": arms,
            },
        },
        "secret_leaks": [],
    }

    json_txt = json.dumps(report, indent=2, ensure_ascii=False)
    md_txt = _render_markdown(report)
    leaks = _scan_secrets(json_txt, raw_secrets) + _scan_secrets(md_txt, raw_secrets)
    for fpath in list(args.traces_dir.glob("*")) + [iso_db]:
        if fpath.is_file():
            leaks.extend(_scan_secrets(fpath.read_bytes().decode("latin-1", errors="ignore"), raw_secrets))
    if leaks:
        raise RuntimeError(f"SECRET LEAK DETECTED: {leaks}")

    json_path = args.out_dir / "claude55_eigen_report.json"
    md_path = args.out_dir / "claude55_eigen_report.md"
    json_path.write_text(json_txt + "\n", encoding="utf-8")
    md_path.write_text(md_txt, encoding="utf-8")
    shutil.rmtree(ckpt_dir, ignore_errors=True)

    print(
        f"\nMISSION #185 COMPLETE | Total Spend: ${ledger.total_cost_usd:.4f} / ${ledger.hard_cap_usd:.2f} "
        f"({ledger.total_calls} calls) | Peak RSS: {report['peak_host_rss_mib']} MiB | Secret leaks: 0"
    )
    print(f"Saved:\n  JSON:   {json_path}\n  MD:     {md_path}\n  DB:     {iso_db}\n  Traces: {args.traces_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

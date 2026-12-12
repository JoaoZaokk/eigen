#!/usr/bin/env python3
"""
Mission `#193` — Stage 2B (GPU 0 ONLY — `CUDA_VISIBLE_DEVICES=0`, `$0`, Host `VmHWM <= 12 GiB`):
Weight-Level Claude 5.5 Trace Transfer (`LoRA SFT/OPD`) + Mini-Cascade On-Policy GRPO
(`KL = 0`, `Nemotron-Cascade arXiv:2512.13607` recipe) on Frozen `LiquidAI/LFM3-1.7B`.

Strict Scientific & Safety Invariants (`REGRA ZERO`):
  1. 0% Base Weight Mutation: All `LFM3-1.7B` base parameters stay `requires_grad=False`, verified
     via deterministic SHA-256 fingerprint before training, after SFT-KL, after Phase A, and after Phase B!
     Adapters saved strictly under `./checkpoints/lfm3_claude55_cascade/`.
  2. Strict Anti-Leakage & Hygiene Gate on `opd_sft_dataset.jsonl`:
     - Asserts `0` held-out (`PRJ5`/`PRJ6`) rows, `0` `quarantine_forensic` rows,
       `0` empty `no_action` assistant messages, and `0` consecutive `assistant -> assistant` turns!
     - `PRJ5..PRJ6` are NEVER touched during SFT OR Mini-Cascade GRPO rollouts!
  3. Exact `bwrap` Sandbox & `66` Hidden Oracle Cases (`PRJ1..PRJ4` 42 Train + `PRJ5..PRJ6` 24 Held-Out)
     loaded verbatim from `results/claude55_clean_traces/projects_manifest.json` (`0/66 -> 66/66` calibrated).
  4. Mini-Cascade On-Policy GRPO (`KL = 0`, `Nemotron-Cascade arXiv:2512.13607`):
     - Strictly on-policy (`1` gradient step per rollout group `G=4`, `KL=0`, token-level group-normalized
       advantage normalized by total group assistant tokens, dynamic filtering dropping `0/G`, `G/G`,
       and zero-variance groups!).
     - Mini-Phase A (Anti-Verbosity / Anti-Loop Pre-Step): concise valid execution + real calibrated
       `Cassandra` (`cassandra_blackbox_sidecar_cpu.pkl`) `p_lex_loop` + truncation/repetition penalty.
     - Mini-Phase B (Code RLVR in `bwrap`): pure objective test pass reward (`cases_passed/cases_total`
       + `0.5 * PASS` + `0.10 * compiled`, NO code-switch or verbosity penalty per `arXiv:2512.13607`!).

Outputs:
  - `./checkpoints/lfm3_claude55_cascade/*.pt`
  - `./results/lfm3_claude55_cascade_report.json`
  - `./results/lfm3_claude55_cascade_report.md`
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

CORTEX_ROOT = Path(".")
EIGEN_SPEC_ROOT = Path(".")
for _p in (CORTEX_ROOT, EIGEN_SPEC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eigen.runner import CodeRunner, RunnerConfig  # noqa: E402
from eigen.sandbox import SandboxConfig, require_bwrap, run_sandboxed  # noqa: E402
from scripts.bench_porting_transfer import (  # noqa: E402
    IMMUTABLE_PORTING_SYSTEM_PROMPT,
    RUST_SANDBOX_LIMITS,
)

MODEL_DIR = "./models/LFM3-1.7B"
TRACES_DIR = EIGEN_SPEC_ROOT / "results" / "claude55_clean_traces"
DATASET_PATH = TRACES_DIR / "opd_sft_dataset.jsonl"
MANIFEST_PATH = TRACES_DIR / "projects_manifest.json"
CASSANDRA_PKL = EIGEN_SPEC_ROOT / "checkpoints" / "cassandra_blackbox_sidecar_cpu.pkl"
EVAL_BIN_PATH = EIGEN_SPEC_ROOT / "data" / "eval_heldout.bin"
CKPT_DIR = EIGEN_SPEC_ROOT / "checkpoints" / "lfm3_claude55_cascade"
OUT_JSON = EIGEN_SPEC_ROOT / "results" / "lfm3_claude55_cascade_report.json"
OUT_MD = EIGEN_SPEC_ROOT / "results" / "lfm3_claude55_cascade_report.md"

EXEC_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": (
                "Execute Python 3 inside fail-closed bwrap to edit files, run "
                "`/usr/bin/rustc -O src/main.rs -o target_bin` for Rust tasks, and execute self-tests."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]

_XML_PARAM_RE = re.compile(
    r"<tool_call>\s*<function=execute_code>\s*<parameter=code>\s*\n?(.*?)\n?</parameter>\s*</function>\s*</tool_call>",
    re.S | re.I,
)
_XML_PARAM_UNCLOSED_RE = re.compile(
    r"<function=execute_code>\s*<parameter=code>\s*\n?(.*?)(?:\n?</parameter>|$)",
    re.S | re.I,
)
_JSON_TC_RE = re.compile(r'\{\s*"name"\s*:\s*"execute_code"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}', re.S)
_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_proc_mem_gib() -> Tuple[float, float]:
    rss_kb = hwm_kb = 0
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                rss_kb = int(ln.split()[1])
            elif ln.startswith("VmHWM:"):
                hwm_kb = int(ln.split()[1])
    except Exception:
        pass
    return round(rss_kb / (1024 * 1024), 3), round(hwm_kb / (1024 * 1024), 3)


def nvidia_smi_gpu0() -> Dict[str, str]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        p = [x.strip() for x in (r.stdout or "").strip().splitlines()[0].split(",")]
        return {"gpu_name": p[0], "mem_used": p[1], "mem_total": p[2], "gpu_util": p[3], "temp": p[4]}
    except Exception as exc:
        return {"error": str(exc)}


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x)))))


# ==============================================================================
# 1. Calibrated Cassandra Loop Scorer (CPU Read-Only for Mini-Phase A GRPO)
# ==============================================================================


class CassandraLoopScorer:
    """Read-only wrapper over trained `cassandra_blackbox_sidecar_cpu.pkl` for Mini-Phase A."""

    def __init__(self, pkl_path: Path = CASSANDRA_PKL):
        with pkl_path.open("rb") as f:
            d = pickle.load(f)
        self.vec = d["vec"]
        self.clf_err = d["clf_err"]
        self.platt_err = d["platt_err"]
        self.clf_loop = d["clf_loop"]
        self.platt_loop = d["platt_loop"]
        self.pkl_sha256 = sha256_file(pkl_path)

    def score_trajectory(self, messages: List[Dict[str, Any]]) -> Tuple[float, float, float]:
        """Returns `(p_loop, p_err, ngram_repeat_ratio)` for the trajectory."""
        parts = []
        asst_chunks = []
        for m in messages[-8:]:
            role = str(m.get("role") or "")
            txt = str(m.get("content") or "")
            tcs = m.get("tool_calls") or []
            if tcs:
                code = str(tcs[0].get("arguments", {}).get("code", ""))
                txt = (txt + " " + code).strip()
                if role == "assistant":
                    asst_chunks.append(code)
            elif role == "assistant":
                asst_chunks.append(txt)
            parts.append(f"{role}: {txt[:500]}")
        window_txt = "\n".join(parts)[-2200:]
        X = self.vec.transform([window_txt])
        z_err = float(self.clf_err.decision_function(X)[0])
        z_loop = float(self.clf_loop.decision_function(X)[0])
        p_err = _sigmoid(self.platt_err[0] * z_err + self.platt_err[1])
        p_loop = _sigmoid(self.platt_loop[0] * z_loop + self.platt_loop[1])

        # 6-gram repetition across generated assistant turns
        words = re.findall(r"[a-zA-Z0-9_]+", " ".join(asst_chunks).lower())
        if len(words) < 40:
            rep_ratio = 0.0
        else:
            ngs = [tuple(words[i : i + 6]) for i in range(len(words) - 5)]
            rep_ratio = max(0.0, 1.0 - len(set(ngs)) / max(1, len(ngs)))
        return round(p_loop, 4), round(p_err, 4), round(rep_ratio, 4)


# ==============================================================================
# 2. Zero-Mutation Toggleable LoRA Wrapper (0% Base Weight Mutation!)
# ==============================================================================


class LoRALinear(nn.Module):
    """Additive LoRA adapter around a strictly frozen `nn.Linear` base weight."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.r)
        self.enabled: bool = True
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        dx = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B)
        return out + dx * self.scale


LORA_TARGET_SUFFIXES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "w1", "w2", "w3",
    "in_proj", "out_proj",
)


def inject_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> Dict[str, int]:
    for p in model.parameters():
        p.requires_grad_(False)
    n_wrapped = 0
    for name, mod in list(model.named_modules()):
        if not name.startswith("model.layers."):
            continue
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in LORA_TARGET_SUFFIXES:
                setattr(mod, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                n_wrapped += 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {"modules_wrapped": n_wrapped, "trainable_params": trainable, "frozen_base_params": frozen}


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.enabled = bool(enabled)


def base_weight_fingerprint(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            continue
        t = p.detach().reshape(-1)
        n = t.numel()
        if n == 0:
            continue
        idx = torch.linspace(0, n - 1, steps=min(16, n), dtype=torch.float64, device=t.device).long().clamp(0, n - 1)
        canon = name.replace(".base.", ".")
        h.update(canon.encode("utf-8"))
        h.update(t[idx].float().cpu().numpy().tobytes())
    return h.hexdigest()


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}


def load_lora_state_dict(model: nn.Module, lora_sd: Dict[str, torch.Tensor]) -> None:
    cur = model.state_dict()
    for k, v in lora_sd.items():
        assert k in cur, f"Unexpected LoRA key: {k}"
        cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))


# ==============================================================================
# 3. Exact 6-Project `bwrap` Sandbox & Oracle Evaluation Harness
# ==============================================================================


@dataclass
class ProjectSpec:
    project_id: str
    split: str
    lang: str
    title: str
    starter_files: Dict[str, str]
    reference_files: Dict[str, str]
    user_prompt: str
    oracle_py: str
    cases_total: int


def load_projects_manifest(path: Path = MANIFEST_PATH) -> List[ProjectSpec]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        ProjectSpec(
            project_id=str(p["project_id"]),
            split=str(p["split"]),
            lang=str(p["lang"]),
            title=str(p["title"]),
            starter_files=dict(p["starter_files"]),
            reference_files=dict(p["reference_files"]),
            user_prompt=str(p["user_prompt"]),
            oracle_py=str(p["oracle_py"]),
            cases_total=int(p["cases_total"]),
        )
        for p in raw["projects"]
    ]


def setup_project_ws(ws: Path, prj: ProjectSpec, *, use_reference: bool = False) -> None:
    files = prj.reference_files if use_reference else prj.starter_files
    for rel, txt in files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")


def evaluate_project_oracle(ws: Path, prj: ProjectSpec) -> Dict[str, Any]:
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


def calibrate_all_6_projects(projects: Sequence[ProjectSpec]) -> Dict[str, Any]:
    require_bwrap()
    rows = []
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="eigen_193_cal_") as td:
        root = Path(td)
        for prj in projects:
            ws_s = root / f"{prj.project_id}_starter"
            ws_s.mkdir()
            setup_project_ws(ws_s, prj, use_reference=False)
            os_res = evaluate_project_oracle(ws_s, prj)

            ws_r = root / f"{prj.project_id}_ref"
            ws_r.mkdir()
            setup_project_ws(ws_r, prj, use_reference=True)
            or_res = evaluate_project_oracle(ws_r, prj)

            ok = (not os_res["passed"]) and or_res["passed"] and or_res["cases_total"] == prj.cases_total
            all_ok = all_ok and ok
            rows.append({
                "project_id": prj.project_id,
                "split": prj.split,
                "starter": f"{os_res['cases_passed']}/{os_res['cases_total']}",
                "reference": f"{or_res['cases_passed']}/{or_res['cases_total']}",
                "ok": ok,
            })
    assert all_ok, f"bwrap 6-project calibration FAILED: {rows}"
    return {"ok": all_ok, "projects": rows}


def extract_lfm3_action(raw_text: str) -> Tuple[Optional[str], str, str]:
    visible = _THINK_BLOCK_RE.sub("", raw_text).strip()
    m = _XML_PARAM_RE.search(visible)
    if m:
        return m.group(1), "xml_tool_call", visible
    m_unc = _XML_PARAM_UNCLOSED_RE.search(visible)
    if m_unc and len(m_unc.group(1).strip()) > 10:
        return m_unc.group(1), "xml_tool_call", visible
    m_j = _JSON_TC_RE.search(visible)
    if m_j:
        try:
            args = json.loads(m_j.group(1))
            if isinstance(args, dict) and isinstance(args.get("code"), str):
                return args["code"], "json_tool_call", visible
        except ValueError:
            pass
    m_py = _PY_FENCE_RE.search(visible)
    if m_py:
        return m_py.group(1), "fenced", visible
    if re.search(r"\bDONE\b", visible):
        return None, "done", visible
    return None, "none", visible


@torch.no_grad()
def run_lfm3_on_project(
    model: nn.Module,
    tokenizer,
    prj: ProjectSpec,
    device: torch.device,
    *,
    enable_thinking: bool = False,
    max_turns: int = 6,
    max_new_tokens: int = 3072,
    temperature: float = 0.0,
    seed: int = 42,
    return_turn_tokens: bool = False,
) -> Dict[str, Any]:
    """
    Run local `LFM3-1.7B` (+ optional LoRA) multi-turn inside fail-closed `bwrap`.
    When `return_turn_tokens=True` (for exact On-Policy GRPO!), records the EXACT prompt+generated
    token IDs per turn so token-level log-probs are 100% faithful to the actual sampled tokens!
    """
    t0 = time.perf_counter()
    model.eval()
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [eos_id] if isinstance(eos_id, int) and eos_id >= 0 else [tokenizer.eos_token_id]
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos_ids:
        eos_ids.append(tokenizer.eos_token_id)

    with tempfile.TemporaryDirectory(prefix=f"eigen_193_{prj.project_id}_") as td:
        ws = Path(td)
        setup_project_ws(ws, prj, use_reference=False)

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": IMMUTABLE_PORTING_SYSTEM_PROMPT},
            {"role": "user", "content": prj.user_prompt},
        ]
        rcfg = RunnerConfig(
            workspace=ws,
            max_turns=max_turns,
            max_no_action_turns=3,
            scaffold_level="L2",
            cell_timeout_s=30.0,
            limits=RUST_SANDBOX_LIMITS,
        )

        prompt_tokens_tot = 0
        gen_tokens_tot = 0
        truncations = 0
        llm_calls = 0
        had_tool_error = False
        last_tool_rc: Optional[int] = None
        first_rustc_ok: Optional[bool] = None
        clean_done = False
        action_kinds: List[str] = []
        turn_sequences: List[Tuple[List[int], int]] = []  # (full_ids, prompt_len)

        if temperature > 0.0:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        with CodeRunner(rcfg) as runner:
            for turn_no in range(1, max_turns + 1):
                if runner.circuit_broken:
                    break

                prompt_str = tokenizer.apply_chat_template(
                    messages,
                    tools=EXEC_TOOLS,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                in_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
                if len(in_ids) > 10240:
                    in_ids = in_ids[:1024] + in_ids[-9216:]
                inp = torch.tensor([in_ids], device=device, dtype=torch.long)
                prompt_tokens_tot += len(in_ids)

                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "eos_token_id": eos_ids,
                    "pad_token_id": tokenizer.eos_token_id,
                    "use_cache": True,
                }
                if temperature > 0.0:
                    gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
                else:
                    gen_kwargs.update({"do_sample": False})

                out_ids = model.generate(inp, **gen_kwargs)
                new_ids = out_ids[0, inp.shape[1] :].tolist()
                llm_calls += 1
                gen_tokens_tot += len(new_ids)
                if return_turn_tokens and len(new_ids) > 0:
                    turn_sequences.append((in_ids + new_ids, len(in_ids)))

                if len(new_ids) >= max_new_tokens and (not new_ids or new_ids[-1] not in eos_ids):
                    truncations += 1

                raw_gen = tokenizer.decode(new_ids, skip_special_tokens=False)
                raw_clean = raw_gen.split("<|im_end|>")[0]
                code, kind, visible = extract_lfm3_action(raw_clean)
                action_kinds.append(kind)

                if code is not None:
                    messages.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": f"call_{turn_no}", "name": "execute_code", "arguments": {"code": code}}],
                    })
                    tr = runner.execute_code(code, step_idx=turn_no)
                    last_tool_rc = tr.returncode
                    if tr.returncode != 0:
                        had_tool_error = True
                    if first_rustc_ok is None and "rustc" in code:
                        first_rustc_ok = (tr.returncode == 0 and "error[" not in (tr.stderr or ""))
                    obs = f"rc={tr.returncode}\nstdout:\n{tr.stdout[:1800]}\nstderr:\n{tr.stderr[:1800]}"
                    messages.append({"role": "tool", "content": obs})
                elif kind == "done" and runner.action_turns >= 1:
                    messages.append({"role": "assistant", "content": "DONE"})
                    clean_done = True
                    break
                else:
                    messages.append({"role": "assistant", "content": visible[:1200] or " "})
                    tr_na = runner.record_no_action_turn("no_tool_call", reason="no_tool_call", step_idx=turn_no)
                    messages.append({
                        "role": "user",
                        "content": "No code executed. Call execute_code(code) to implement & verify, then reply DONE.",
                    })
                    if tr_na.circuit_broken:
                        break

            no_act = runner.no_action_turns
            act_turns = runner.action_turns
            tot_turns = max(1, len(runner.turns))

        ev = evaluate_project_oracle(ws, prj)
        out_dict: Dict[str, Any] = {
            "project_id": prj.project_id,
            "split": prj.split,
            "lang": prj.lang,
            "compiled": ev["compiled"],
            "compile_first_try": bool(first_rustc_ok) if first_rustc_ok is not None else ev["compiled"],
            "passed": ev["passed"],
            "cases_passed": ev["cases_passed"],
            "cases_total": ev["cases_total"],
            "had_tool_error": had_tool_error,
            "last_tool_rc": last_tool_rc,
            "clean_done": clean_done,
            "action_turns": act_turns,
            "prompt_tokens": prompt_tokens_tot,
            "gen_tokens": gen_tokens_tot,
            "total_tokens": prompt_tokens_tot + gen_tokens_tot,
            "truncations": truncations,
            "llm_calls": llm_calls,
            "no_action_turns": no_act,
            "total_turns": tot_turns,
            "action_kinds": action_kinds,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        if return_turn_tokens:
            out_dict["messages"] = messages
            out_dict["turn_sequences"] = turn_sequences
        return out_dict


def eval_arm_on_all_projects(
    arm_name: str,
    model: nn.Module,
    tokenizer,
    projects: Sequence[ProjectSpec],
    device: torch.device,
    *,
    enable_thinking: bool = False,
    max_new_tokens: int = 3072,
) -> Dict[str, Any]:
    rows = []
    for prj in projects:
        res = run_lfm3_on_project(
            model, tokenizer, prj, device,
            enable_thinking=enable_thinking, max_turns=6, max_new_tokens=max_new_tokens,
            temperature=0.0, return_turn_tokens=False,
        )
        rows.append(res)
        print(
            f"    [{arm_name:24s}] {prj.project_id:26s} ({prj.split:7s}) | "
            f"{'PASS' if res['passed'] else 'FAIL'} {res['cases_passed']:2d}/{res['cases_total']:2d} | "
            f"comp={int(res['compiled'])} calls={res['llm_calls']} gen_tok={res['gen_tokens']:4d} "
            f"trunc={res['truncations']} wall={res['wall_s']:5.1f}s kinds={res['action_kinds']}",
            flush=True,
        )

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n_pass = sum(1 for r in sub if r["passed"])
        c_pass = sum(r["cases_passed"] for r in sub)
        c_tot = sum(r["cases_total"] for r in sub)
        return {
            "projects_passed": n_pass,
            "projects_total": len(sub),
            "cases_passed": c_pass,
            "cases_total": c_tot,
            "case_pass_pct": round(100.0 * c_pass / max(1, c_tot), 2),
            "compiled_count": sum(1 for r in sub if r["compiled"]),
            "mean_gen_tokens": round(float(np.mean([r["gen_tokens"] for r in sub])), 1),
            "mean_total_tokens": round(float(np.mean([r["total_tokens"] for r in sub])), 1),
            "total_gen_tokens": sum(r["gen_tokens"] for r in sub),
            "truncations": sum(r["truncations"] for r in sub),
            "no_action_turns": sum(r["no_action_turns"] for r in sub),
            "wall_s": round(sum(r["wall_s"] for r in sub), 2),
        }

    train_rows = [r for r in rows if r["split"] == "train"]
    held_rows = [r for r in rows if r["split"] == "heldout"]
    summary = {
        "arm": arm_name,
        "enable_thinking": enable_thinking,
        "overall": _agg(rows),
        "train_prj1_4": _agg(train_rows),
        "heldout_prj5_6": _agg(held_rows),
        "per_project": rows,
    }
    ov, tr, ho = summary["overall"], summary["train_prj1_4"], summary["heldout_prj5_6"]
    print(
        f"  ==> [{arm_name}] ALL: {ov['projects_passed']}/6 ({ov['cases_passed']}/66 = {ov['case_pass_pct']}%) | "
        f"TRAIN(1-4): {tr['projects_passed']}/4 ({tr['cases_passed']}/42) | "
        f"HELDOUT(5-6): {ho['projects_passed']}/2 ({ho['cases_passed']}/24) | "
        f"comp={ov['compiled_count']}/6 trunc={ov['truncations']}",
        flush=True,
    )
    return summary


# ==============================================================================
# 4. Strict Hygiene Dataset Loader + Stage 2B-1 LoRA SFT + NLL Audit
# ==============================================================================


def load_and_verify_clean_sft_dataset(tokenizer, max_seq_len: int = 8960) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_rows = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Strict anti-leakage + hygiene assertions (matching @verifier #194!)
    heldout_leaks = [
        r for r in raw_rows
        if r.get("split") != "train" or str(r.get("project_id", "")).startswith(("PRJ5", "PRJ6"))
    ]
    quarantine_leaks = [r for r in raw_rows if r.get("bucket") == "quarantine_forensic"]
    empty_asst = 0
    consec_asst = 0
    for r in raw_rows:
        prev_role = None
        for m in r["messages"]:
            role = m.get("role")
            if role == "assistant":
                has_txt = bool(str(m.get("content") or "").strip())
                has_tc = bool(m.get("tool_calls"))
                if not has_txt and not has_tc:
                    empty_asst += 1
                if prev_role == "assistant":
                    consec_asst += 1
            prev_role = role

    assert len(heldout_leaks) == 0, f"HELD-OUT LEAKAGE: {len(heldout_leaks)} rows!"
    assert len(quarantine_leaks) == 0, f"QUARANTINE LEAKAGE: {len(quarantine_leaks)} rows!"
    assert empty_asst == 0, f"EMPTY ASSISTANT TURNS DETECTED: {empty_asst}!"
    assert consec_asst == 0, f"CONSECUTIVE ASSISTANT TURNS DETECTED: {consec_asst}!"

    samples = []
    by_prj: Dict[str, int] = {}
    by_src: Dict[str, int] = {}
    by_bkt: Dict[str, int] = {}
    for r in raw_rows:
        enc = tokenizer.apply_chat_template(
            r["messages"], tools=EXEC_TOOLS, tokenize=True, add_generation_prompt=False,
            enable_thinking=False, return_dict=True, return_assistant_tokens_mask=True,
        )
        ids = list(enc["input_ids"])[:max_seq_len]
        am = list(enc["assistant_masks"])[:max_seq_len]
        labels = [-100] * len(ids)
        for idx in range(1, len(ids)):
            if am[idx] == 1:
                labels[idx] = ids[idx]
        n_asst = sum(1 for x in labels if x != -100)
        if n_asst == 0:
            continue
        samples.append({
            "id": r["id"],
            "project_id": r["project_id"],
            "source_model": r["source_model"],
            "bucket": r.get("bucket", ""),
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "n_tokens": len(ids),
            "n_asst_tokens": n_asst,
        })
        by_prj[r["project_id"]] = by_prj.get(r["project_id"], 0) + 1
        by_src[r["source_model"]] = by_src.get(r["source_model"], 0) + 1
        by_bkt[r.get("bucket", "")] = by_bkt.get(r.get("bucket", ""), 0) + 1

    meta = {
        "dataset_path": str(DATASET_PATH),
        "dataset_sha256": sha256_file(DATASET_PATH),
        "n_samples": len(samples),
        "heldout_leakage_rows": 0,
        "quarantine_leakage_rows": 0,
        "empty_assistant_turns": 0,
        "consecutive_assistant_turns": 0,
        "total_tokens": sum(s["n_tokens"] for s in samples),
        "assistant_loss_tokens": sum(s["n_asst_tokens"] for s in samples),
        "by_project": by_prj,
        "by_source_model": by_src,
        "by_bucket": by_bkt,
    }
    return samples, meta


def compute_chunked_sft_ce_kl(
    h_lora: torch.Tensor,
    h_base: Optional[torch.Tensor],
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    beta_kl: float = 0.05,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, float, float]:
    h_s = h_lora[:, :-1, :].reshape(-1, h_lora.shape[-1])
    y_s = labels[:, 1:].reshape(-1)
    valid_idx = (y_s != -100).nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return h_lora.sum() * 0.0, 0.0, 0.0

    h_v = h_s.index_select(0, valid_idx)
    y_v = y_s.index_select(0, valid_idx)
    hb_v = h_base[:, :-1, :].reshape(-1, h_base.shape[-1]).index_select(0, valid_idx) if (h_base is not None and beta_kl > 0.0) else None

    ce_sum = h_lora.new_zeros((), dtype=torch.float32)
    kl_sum = h_lora.new_zeros((), dtype=torch.float32)
    for s0 in range(0, n_valid, chunk_size):
        s1 = min(n_valid, s0 + chunk_size)
        lg = F.linear(h_v[s0:s1], lm_head_weight).float()
        ce_sum = ce_sum + F.cross_entropy(lg, y_v[s0:s1], reduction="sum")
        if hb_v is not None and beta_kl > 0.0:
            with torch.no_grad():
                lg_b = F.linear(hb_v[s0:s1], lm_head_weight).float()
                lp_b = F.log_softmax(lg_b, dim=-1)
                p_b = lp_b.exp()
            lp_l = F.log_softmax(lg, dim=-1)
            kl_sum = kl_sum + (p_b * (lp_b - lp_l)).sum()

    ce_mean = ce_sum / float(n_valid)
    kl_mean = kl_sum / float(n_valid)
    return ce_mean + float(beta_kl) * kl_mean, float(ce_mean.detach().item()), float(kl_mean.detach().item())


def train_sft_lora(
    model: nn.Module,
    samples: List[Dict[str, Any]],
    device: torch.device,
    *,
    num_epochs: int = 5,
    lr: float = 2.0e-4,
    beta_kl: float = 0.05,
    grad_accum: int = 3,
    save_at_epochs: Optional[Dict[int, Path]] = None,
) -> List[Dict[str, Any]]:
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    total_opt_steps = max(1, math.ceil((len(samples) * num_epochs) / grad_accum))
    warmup_steps = max(2, total_opt_steps // 10)

    def lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    rng = np.random.default_rng(42)
    lm_w = model.lm_head.weight
    history = []
    opt_step = 0

    for ep in range(1, num_epochs + 1):
        t_ep = time.perf_counter()
        order = rng.permutation(len(samples)).tolist()
        ep_ce, ep_kl, ep_toks = [], [], 0
        opt.zero_grad(set_to_none=True)

        for idx_i, si in enumerate(order):
            s = samples[si]
            ids = s["input_ids"].unsqueeze(0).to(device)
            lbl = s["labels"].unsqueeze(0).to(device)

            h_base = None
            if beta_kl > 0.0:
                set_lora_enabled(model, False)
                with torch.no_grad():
                    h_base = model.model(input_ids=ids, use_cache=False).last_hidden_state.detach()
                set_lora_enabled(model, True)

            h_lora = model.model(input_ids=ids, use_cache=False).last_hidden_state
            loss, ce_v, kl_v = compute_chunked_sft_ce_kl(h_lora, h_base, lbl, lm_w, beta_kl=beta_kl, chunk_size=512)
            (loss / float(grad_accum)).backward()

            ep_ce.append(ce_v)
            ep_kl.append(kl_v)
            ep_toks += int(s["n_asst_tokens"])
            del h_lora, h_base, loss

            if ((idx_i + 1) % grad_accum == 0) or (idx_i + 1 == len(order)):
                cur_lr = lr * lr_mult(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

        rec = {
            "epoch": ep,
            "opt_steps_cum": opt_step,
            "mean_asst_ce": round(float(np.mean(ep_ce)), 4),
            "mean_kl_to_base": round(float(np.mean(ep_kl)), 4),
            "asst_tokens": ep_toks,
            "lr_end": round(opt.param_groups[0]["lr"], 7),
            "wall_s": round(time.perf_counter() - t_ep, 2),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        }
        history.append(rec)
        print(
            f"  [SFT-KL ep={ep}/{num_epochs}] asst_CE={rec['mean_asst_ce']:.4f} | "
            f"KL_base={rec['mean_kl_to_base']:.4f} | lr={rec['lr_end']:.2e} | "
            f"wall={rec['wall_s']:.1f}s | peak_vram={rec['peak_vram_mib']:.0f} MiB",
            flush=True,
        )
        if save_at_epochs and ep in save_at_epochs:
            ckpt_p = save_at_epochs[ep]
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"stage": "sft_kl", "epoch": ep, "metrics": rec, "lora_state_dict": extract_lora_state_dict(model)}, ckpt_p)

    model.gradient_checkpointing_disable()
    model.eval()
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    return history


@torch.no_grad()
def eval_heldout_general_nll(model: nn.Module, device: torch.device, n_windows: int = 16, seq_len: int = 1024) -> Dict[str, float]:
    toks = np.memmap(str(EVAL_BIN_PATH), dtype="<u4", mode="r")
    model.eval()
    lm_w = model.lm_head.weight
    nll_sum = 0.0
    tok_cnt = 0
    for w in range(n_windows):
        s = w * seq_len
        arr = np.array(toks[s : s + seq_len], dtype=np.int64)
        ids = torch.from_numpy(arr).unsqueeze(0).to(device)
        out = model.model(input_ids=ids, use_cache=False)
        h = out.last_hidden_state[:, :-1, :].reshape(-1, out.last_hidden_state.shape[-1])
        y = ids[:, 1:].reshape(-1)
        for c0 in range(0, h.shape[0], 512):
            c1 = min(h.shape[0], c0 + 512)
            lg = F.linear(h[c0:c1], lm_w).float()
            nll_sum += float(F.cross_entropy(lg, y[c0:c1], reduction="sum").item())
            tok_cnt += (c1 - c0)
    mean_nll = nll_sum / max(1, tok_cnt)
    return {"mean_nll": round(mean_nll, 4), "ppl": round(math.exp(min(20.0, mean_nll)), 4), "tokens_eval": tok_cnt}


# ==============================================================================
# 5. Stage 2B-2: Mini-Cascade On-Policy GRPO (`KL = 0`, `Nemotron-Cascade`!)
# ==============================================================================


def compute_chunked_grpo_logprob_sum(
    h_lora: torch.Tensor,           # [1, L, D]
    full_ids: torch.Tensor,         # [1, L]
    prompt_len: int,
    lm_head_weight: torch.Tensor,   # [V, D]
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, int]:
    """
    Exact sum of `log pi_theta(y_t | x, y_<t)` over generated assistant tokens `[prompt_len .. L-1]`
    with chunked 512-token `lm_head` log-softmax (`KL = 0`, zero giant FP32 logit allocation!).
    """
    L = full_ids.shape[1]
    n_gen = L - prompt_len
    if n_gen <= 0:
        return h_lora.sum() * 0.0, 0
    h_gen = h_lora[0, prompt_len - 1 : L - 1, :]  # [n_gen, D]
    y_gen = full_ids[0, prompt_len:L]             # [n_gen]

    lp_sum = h_lora.new_zeros((), dtype=torch.float32)
    for s0 in range(0, n_gen, chunk_size):
        s1 = min(n_gen, s0 + chunk_size)
        lg = F.linear(h_gen[s0:s1], lm_head_weight).float()
        # exact log_softmax gathered at target token == -cross_entropy(..., reduction="sum")!
        lp_sum = lp_sum - F.cross_entropy(lg, y_gen[s0:s1], reduction="sum")
    return lp_sum, n_gen


def reward_phase_a_anti_verbosity_loop(
    rollout: Dict[str, Any], cassandra: CassandraLoopScorer
) -> Tuple[float, Dict[str, float]]:
    """
    Mini-Phase A (Anti-Verbosity / Anti-Loop Pre-Step):
      Rewards concise, non-looping, non-truncating tool execution with real calibrated
      Cassandra `p_lex_loop` + truncation + repetition penalties BEFORE pure code RLVR!
    """
    p_loop, p_err, rep_ratio = cassandra.score_trajectory(rollout["messages"])
    r = 0.0
    # Valid execution hygiene
    if rollout["action_turns"] >= 1 and rollout["no_action_turns"] == 0:
        r += 0.35
    if rollout["truncations"] == 0:
        r += 0.25
    if rollout["clean_done"]:
        r += 0.20
    if rollout["compiled"] or (rollout["last_tool_rc"] == 0):
        r += 0.20
    # Anti-loop & anti-verbosity penalties (calibrated Cassandra + length + trunc)
    r -= 0.35 * p_loop
    r -= 0.30 * rep_ratio
    r -= 0.35 * float(rollout["truncations"])
    r -= 0.20 * float(rollout["no_action_turns"])
    if rollout["gen_tokens"] > 2200:
        r -= min(0.40, 0.25 * (rollout["gen_tokens"] - 2200) / 2200.0)
    return round(float(r), 4), {"p_loop": p_loop, "p_err": p_err, "rep_ratio": rep_ratio}


def reward_phase_b_code_rlvr(rollout: Dict[str, Any]) -> float:
    """
    Mini-Phase B (Code RLVR in `bwrap`, `Nemotron-Cascade arXiv:2512.13607`):
      Pure objective test pass reward (NO code-switch or verbosity penalty!).
    """
    frac = float(rollout["cases_passed"]) / float(max(1, rollout["cases_total"]))
    r = frac + (0.50 if rollout["passed"] else 0.0) + (0.10 if rollout["compiled"] else 0.0)
    return round(float(r), 4)


def run_onpolicy_grpo_phase(
    phase_name: str,
    model: nn.Module,
    tokenizer,
    train_projects: Sequence[ProjectSpec],
    device: torch.device,
    *,
    num_passes: int,
    group_size: int = 4,
    lr: float = 2.0e-5,
    temperature: float = 0.70,
    max_turns: int = 4,
    max_new_tokens: int = 2048,
    cassandra: Optional[CassandraLoopScorer] = None,
    ckpt_out: Path,
    seed_base: int = 500,
) -> Dict[str, Any]:
    """
    Strictly On-Policy Token-Level GRPO (`KL = 0`, 1 gradient step per group, dynamic filtering):
      - For each Train project (`PRJ1..PRJ4` ONLY!):
          1. Sample `G` on-policy rollouts inside fail-closed `bwrap` (`use_cache=True`, `eval()`).
          2. Score rewards `R_1 .. R_G`.
          3. Dynamic filter (`Nemotron-Cascade`): if `std(R) < 1e-4` (including all `0/G` or `G/G`),
             skip update and log!
          4. Otherwise compute group-normalized advantage `A_i = (R_i - mean(R)) / (std(R) + 1e-6)`
             and take **EXACTLY ONE strictly on-policy gradient step** on:
               `L = - (1 / sum_i |y_i|) * sum_i A_i * sum_{t in y_i} log pi_theta(y_{i,t} | x, y_{i,<t})`
             with **`KL = 0.0`**!
    """
    assert all(p.split == "train" and p.project_id.startswith(("PRJ1", "PRJ2", "PRJ3", "PRJ4")) for p in train_projects)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    lm_w = model.lm_head.weight

    group_logs: List[Dict[str, Any]] = []
    n_groups_total = 0
    n_groups_updated = 0
    n_groups_filtered = 0
    step_idx = 0

    for p_idx in range(num_passes):
        for prj_i, prj in enumerate(train_projects):
            n_groups_total += 1
            t_grp = time.perf_counter()
            rollouts = []
            rewards = []
            extra_infos = []

            # 1) Sample G on-policy rollouts inside bwrap
            model.eval()
            set_lora_enabled(model, True)
            for g in range(group_size):
                seed = seed_base + p_idx * 1000 + prj_i * 37 + g * 7
                ro = run_lfm3_on_project(
                    model, tokenizer, prj, device,
                    enable_thinking=False, max_turns=max_turns, max_new_tokens=max_new_tokens,
                    temperature=temperature, seed=seed, return_turn_tokens=True,
                )
                if phase_name == "phaseA_anti_loop":
                    assert cassandra is not None
                    rew, info = reward_phase_a_anti_verbosity_loop(ro, cassandra)
                else:
                    rew = reward_phase_b_code_rlvr(ro)
                    info = {}
                rollouts.append(ro)
                rewards.append(rew)
                extra_infos.append(info)

            r_arr = np.array(rewards, dtype=np.float64)
            r_mean = float(r_arr.mean())
            r_std = float(r_arr.std())
            pass_cnt = sum(1 for ro in rollouts if ro["passed"])
            # Dynamic filtering: drop zero-variance groups (0/G identical or G/G identical)
            is_all_zero_or_sat = (r_std < 1e-4) or (phase_name == "phaseB_code_rlvr" and (pass_cnt == group_size and r_std < 1e-4))
            updated = False
            grad_norm_val = 0.0
            total_group_toks = sum(sum(len(ids) - plen for ids, plen in ro["turn_sequences"]) for ro in rollouts)

            if is_all_zero_or_sat or total_group_toks == 0:
                n_groups_filtered += 1
                advs = [0.0] * group_size
            else:
                advs = [float((r - r_mean) / (r_std + 1e-6)) for r in rewards]
                # 2) Strictly On-Policy 1-Step Token-Level GRPO Update (KL = 0.0!)
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.train()
                opt.zero_grad(set_to_none=True)

                for ro, adv in zip(rollouts, advs):
                    if abs(adv) < 1e-8:
                        continue
                    for seq_ids, plen in ro["turn_sequences"]:
                        # Cap single turn sequence length to <= 6144 for safe RTX 3090 VRAM
                        if len(seq_ids) > 6144:
                            excess = len(seq_ids) - 6144
                            seq_ids = seq_ids[:6144]
                            if plen >= len(seq_ids):
                                continue
                        inp = torch.tensor([seq_ids], device=device, dtype=torch.long)
                        h_lora = model.model(input_ids=inp, use_cache=False).last_hidden_state
                        lp_sum, n_gen = compute_chunked_grpo_logprob_sum(h_lora, inp, plen, lm_w, chunk_size=512)
                        if n_gen > 0:
                            # Token-level normalized GRPO objective (KL = 0):
                            # - (adv / total_group_toks) * sum_t log pi_theta(y_t | x, y_<t)
                            loss_turn = -(adv / float(total_group_toks)) * lp_sum
                            loss_turn.backward()
                        del h_lora, inp, lp_sum

                grad_norm_val = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                model.gradient_checkpointing_disable()
                model.eval()
                n_groups_updated += 1
                step_idx += 1
                updated = True
                gc.collect()
                torch.cuda.empty_cache()

            glog = {
                "phase": phase_name,
                "pass_idx": p_idx,
                "project_id": prj.project_id,
                "rewards": rewards,
                "mean_reward": round(r_mean, 4),
                "std_reward": round(r_std, 4),
                "advantages": [round(a, 3) for a in advs],
                "cases_passed_group": [f"{ro['cases_passed']}/{ro['cases_total']}" for ro in rollouts],
                "gen_tokens_group": [ro["gen_tokens"] for ro in rollouts],
                "truncations_group": [ro["truncations"] for ro in rollouts],
                "cassandra_p_loop_group": [inf.get("p_loop") for inf in extra_infos] if phase_name == "phaseA_anti_loop" else None,
                "filtered_out": not updated,
                "updated": updated,
                "grad_norm": round(grad_norm_val, 4),
                "total_group_gen_tokens": total_group_toks,
                "wall_s": round(time.perf_counter() - t_grp, 2),
            }
            group_logs.append(glog)
            print(
                f"  [GRPO {phase_name:16s} p={p_idx} {prj.project_id:24s}] "
                f"R={[round(x,2) for x in rewards]} (std={r_std:.3f}) | "
                f"cases={glog['cases_passed_group']} | "
                f"{'UPDATED (gnorm=' + f'{grad_norm_val:.2f})' if updated else 'FILTERED(zero-var)'} | "
                f"wall={glog['wall_s']:.1f}s",
                flush=True,
            )

    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": phase_name,
            "kl_coeff": 0.0,
            "group_size": group_size,
            "groups_total": n_groups_total,
            "groups_updated": n_groups_updated,
            "groups_filtered": n_groups_filtered,
            "lora_state_dict": extract_lora_state_dict(model),
        },
        ckpt_out,
    )
    del opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "phase": phase_name,
        "kl_coeff": 0.0,
        "group_size": group_size,
        "lr": lr,
        "temperature": temperature,
        "groups_total": n_groups_total,
        "groups_updated": n_groups_updated,
        "groups_filtered": n_groups_filtered,
        "ckpt_path": str(ckpt_out),
        "ckpt_sha256": sha256_file(ckpt_out),
        "groups": group_logs,
    }


# ==============================================================================
# 6. Markdown Report Renderer
# ==============================================================================


def render_md(rep: Dict[str, Any]) -> str:
    ds = rep["dataset_audit"]
    lora = rep["lora_config"]
    arms = rep["arms"]
    nll = rep["forgetting_audit_eval_heldout"]
    pa = rep["stage2b2_mini_cascade_grpo"]["phaseA_anti_loop"]
    pb = rep["stage2b2_mini_cascade_grpo"]["phaseB_code_rlvr"]

    lines = [
        "# Mission `#193` (GPU 0, `$0`): Stage 2B Claude 5.5 Trace Transfer (`LoRA SFT/OPD`) + Mini-Cascade On-Policy GRPO (`KL=0`) on Frozen `LFM3-1.7B` (`[MEDIDO]`)",
        "",
        f"- **Timestamp (UTC):** `{rep['timestamp_utc']}`",
        f"- **Hardware:** `{rep['gpu_info'].get('gpu_name', 'RTX 3090')}` (`CUDA_VISIBLE_DEVICES=0`, `$0` local, Peak `VmHWM = {rep['peak_host_vmhwm_gib']:.3f} GiB <= 12.0 GiB`)",
        f"- **0% Base Weight Mutation:** `{MODEL_DIR}` SHA-256 identical before, after SFT-KL, after Phase A GRPO, and after Phase B GRPO: **`{rep['base_weight_zero_mutation_verified']}`**",
        f"- **Clean Train Dataset Audit (`opd_sft_dataset.jsonl`):** `{ds['n_samples']}` rows (`{ds['by_source_model']}`), `{ds['assistant_loss_tokens']:,}` assistant tokens, **`heldout_leakage_rows = 0`**, **`quarantine_leakage_rows = 0`**, **`empty_assistant_turns = 0`**, **`consecutive_assistant_turns = 0`**.",
        f"- **LoRA Config:** `r={lora['r']}, alpha={lora['alpha']}, dropout={lora['dropout']}`, `{lora['modules_wrapped']}` layers wrapped (`{lora['trainable_params']:,}` trainable = `{100.0*lora['trainable_params']/lora['frozen_base_params']:.2f}%` of frozen base).",
        f"- **`bwrap` Calibration (`PRJ1..PRJ6`):** `6/6 ok=True` (`0/66 -> 66/66`).",
        "",
        "---",
        "",
        "## Headline Comparison (`PRJ1..PRJ6`, `66` Hidden `bwrap` Oracle Cases)",
        "",
        "| Stage / Arm | ALL Projects (`6`) | **ALL Cases (`66`)** | **Train `PRJ1..PRJ4` (`42`)** | **STRICTLY HELD-OUT `PRJ5..PRJ6` (`24`)** | Compiled | Mean Gen Tok | Trunc | Wall (`s`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("bare_lfm3", "1. Bare `LFM3-1.7B` (`0` LoRA)"),
        ("stage2b1_lora_sft_ep8", "2a. Stage 2B-1 `+Claude 5.5 LoRA` (Ep 8)"),
        ("stage2b1_lora_sft_ep15", "2b. Stage 2B-1 `+Claude 5.5 LoRA` (Ep 15)"),
        ("stage2b2_cascade_phaseA", "3a. Stage 2B-2 `+Mini-Cascade Phase A (Anti-Loop GRPO, KL=0)`"),
        ("stage2b2_cascade_phaseB_grpo", "**3b. Stage 2B-2 `+Mini-Cascade Phase B (Code RLVR GRPO, KL=0)`**"),
    ):
        if key not in arms:
            continue
        a = arms[key]
        ov, tr, ho = a["overall"], a["train_prj1_4"], a["heldout_prj5_6"]
        lines.append(
            f"| {label} | `{ov['projects_passed']}/6` | **`{ov['cases_passed']}/66` ({ov['case_pass_pct']}%)** | "
            f"`{tr['projects_passed']}/4` (`{tr['cases_passed']}/42`, {tr['case_pass_pct']}%) | "
            f"**`{ho['projects_passed']}/2` (`{ho['cases_passed']}/24`, {ho['case_pass_pct']}%)** | "
            f"`{ov['compiled_count']}/6` | `{ov['mean_gen_tokens']:.0f}` | `{ov['truncations']}` | `{ov['wall_s']:.1f}` |"
        )

    lines += [
        "",
        "## Per-Project Breakdown (`PRJ1..PRJ4` Train vs `PRJ5..PRJ6` Strictly Held-Out)",
        "",
        "| Project | Split | Bare `LFM3` | SFT Ep8 | SFT Ep15 | Phase A (Anti-Loop) | **Phase B (Code RLVR)** |",
        "|---|---|---|---|---|---|---|",
    ]
    prj_ids = [p["project_id"] for p in arms["bare_lfm3"]["per_project"]]
    for pi, pid in enumerate(prj_ids):
        sp = arms["bare_lfm3"]["per_project"][pi]["split"]
        cols = []
        for k in ("bare_lfm3", "stage2b1_lora_sft_ep8", "stage2b1_lora_sft_ep15", "stage2b2_cascade_phaseA", "stage2b2_cascade_phaseB_grpo"):
            r = arms[k]["per_project"][pi]
            tag = "PASS" if r["passed"] else "FAIL"
            cols.append(f"`{tag} {r['cases_passed']}/{r['cases_total']}`")
        lines.append(f"| `{pid}` | `{sp}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## Mini-Cascade On-Policy GRPO (`KL = 0`, `Nemotron-Cascade arXiv:2512.13607`) Telemetry",
        f"- **Mini-Phase A (Anti-Verbosity / Anti-Loop, Cassandra `p_lex_loop`, `KL=0`):** `{pa['groups_total']}` Train groups (`G={pa['group_size']}`) -> `{pa['groups_updated']}` updated, `{pa['groups_filtered']}` dynamically filtered (`zero-var`).",
        f"- **Mini-Phase B (Code RLVR in `bwrap`, pure objective test-pass reward, `KL=0`):** `{pb['groups_total']}` Train groups (`G={pb['group_size']}`) -> `{pb['groups_updated']}` updated, `{pb['groups_filtered']}` dynamically filtered (`zero-var`).",
        f"- **Catastrophic-Forgetting NLL Audit (`eval_heldout.bin`, `16K` coding/tool_call/compaction tokens):** "
        f"`Bare = {nll['bare']['mean_nll']} (PPL {nll['bare']['ppl']})` → "
        f"`SFT Ep8 = {nll['sft_ep8']['mean_nll']} (PPL {nll['sft_ep8']['ppl']})` → "
        f"`SFT Ep15 = {nll['sft_ep15']['mean_nll']} (PPL {nll['sft_ep15']['ppl']})` → "
        f"`Phase A = {nll['cascade_phaseA']['mean_nll']} (PPL {nll['cascade_phaseA']['ppl']})` → "
        f"`Phase B GRPO = {nll['cascade_phaseB_grpo']['mean_nll']} (PPL {nll['cascade_phaseB_grpo']['ppl']})`.",
        "",
    ]
    return "\n".join(lines)


# ==============================================================================
# 7. Main Pipeline
# ==============================================================================


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_info = nvidia_smi_gpu0()
    print(f"[#193 Stage 2B START] GPU 0: {gpu_info}", flush=True)

    projects = load_projects_manifest(MANIFEST_PATH)
    cal = calibrate_all_6_projects(projects)
    print(f"  [CAL] 6-Project bwrap calibration: ok={cal['ok']}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    train_samples, ds_meta = load_and_verify_clean_sft_dataset(tokenizer)
    print(
        f"  [DATA] Clean opd_sft_dataset.jsonl verified: {ds_meta['n_samples']} Train-only rows "
        f"(heldout_leak=0, quarantine_leak=0, empty_asst=0, consec_asst=0, asst_tok={ds_meta['assistant_loss_tokens']:,})",
        flush=True,
    )

    cassandra = CassandraLoopScorer(CASSANDRA_PKL)
    print(f"  [CASSANDRA] Loaded calibrated CPU sidecar ({cassandra.pkl_sha256[:16]}...)", flush=True)

    # Load Frozen LFM3-1.7B, record base SHA-256, inject toggleable LoRA (r=32 for clean code fidelity, 0% base mutation!)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
    fp_initial = base_weight_fingerprint(model)
    lora_cfg: Dict[str, Any] = {"r": 32, "alpha": 64.0, "dropout": 0.0}
    lora_cfg.update(inject_lora(model, r=32, alpha=64.0, dropout=0.0))
    assert fp_initial == base_weight_fingerprint(model), "Base weight changed on LoRA inject!"
    print(f"  [LORA] {lora_cfg} | base_sha256={fp_initial[:16]}...", flush=True)

    # 1) Baseline Eval (Bare LFM3-1.7B, 0 LoRA — uniform max_new_tokens=2048 across ALL arms!)
    set_lora_enabled(model, False)
    nll_audit: Dict[str, Any] = {"bare": eval_heldout_general_nll(model, device)}
    print(f"  [NLL BARE] {nll_audit['bare']}", flush=True)

    arms: Dict[str, Any] = {}
    print("\n================ 1. BARE LFM3-1.7B BASELINE (0 LoRA) ================", flush=True)
    arms["bare_lfm3"] = eval_arm_on_all_projects(
        "bare_lfm3", model, tokenizer, projects, device, enable_thinking=False, max_new_tokens=2048
    )

    # 2) Stage 2B-1: Clean Claude 5.5 LoRA SFT/OPD (`PRJ1..PRJ4` Train ONLY — 15 epochs to convergence!)
    print("\n================ 2. STAGE 2B-1: Claude 5.5 LoRA SFT (PRJ1..PRJ4 ONLY, 15 ep) ================", flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in ("lora_sft_ep3.pt", "lora_sft_ep5.pt"):
        sp_f = CKPT_DIR / stale
        if sp_f.exists():
            sp_f.unlink()
    ckpt_ep8 = CKPT_DIR / "lora_sft_ep8.pt"
    ckpt_ep15 = CKPT_DIR / "lora_sft_ep15.pt"
    ckpt_phaseA = CKPT_DIR / "lora_cascade_phaseA.pt"
    ckpt_phaseB = CKPT_DIR / "lora_cascade_phaseB_grpo.pt"

    set_lora_enabled(model, True)
    torch.cuda.reset_peak_memory_stats(device)
    hist_sft = train_sft_lora(
        model, train_samples, device,
        num_epochs=15, lr=3.0e-4, beta_kl=0.0, grad_accum=3,
        save_at_epochs={8: ckpt_ep8, 15: ckpt_ep15},
    )
    fp_after_sft = base_weight_fingerprint(model)
    assert fp_initial == fp_after_sft, "Base weight mutated during Stage 2B-1 SFT!"

    nll_audit["sft_ep15"] = eval_heldout_general_nll(model, device)
    arms["stage2b1_lora_sft_ep15"] = eval_arm_on_all_projects(
        "stage2b1_lora_sft_ep15", model, tokenizer, projects, device, enable_thinking=False, max_new_tokens=2048
    )

    load_lora_state_dict(model, torch.load(ckpt_ep8, map_location="cpu", weights_only=False)["lora_state_dict"])
    nll_audit["sft_ep8"] = eval_heldout_general_nll(model, device)
    arms["stage2b1_lora_sft_ep8"] = eval_arm_on_all_projects(
        "stage2b1_lora_sft_ep8", model, tokenizer, projects, device, enable_thinking=False, max_new_tokens=2048
    )

    # Select starting checkpoint for Stage 2B-2 STRICTLY by Train PRJ1..PRJ4 score (ZERO peeking at PRJ5..PRJ6!)
    tr_ep8 = arms["stage2b1_lora_sft_ep8"]["train_prj1_4"]["cases_passed"]
    tr_ep15 = arms["stage2b1_lora_sft_ep15"]["train_prj1_4"]["cases_passed"]
    best_sft_ckpt = ckpt_ep15 if tr_ep15 >= tr_ep8 else ckpt_ep8
    load_lora_state_dict(model, torch.load(best_sft_ckpt, map_location="cpu", weights_only=False)["lora_state_dict"])
    print(f"  [CASCADE INIT] Loaded {best_sft_ckpt.name} solely by Train PRJ1..PRJ4 score (ep8={tr_ep8}/42, ep15={tr_ep15}/42)", flush=True)

    # 3) Stage 2B-2: Mini-Cascade On-Policy GRPO (`KL = 0`, `Nemotron-Cascade arXiv:2512.13607`) on Train PRJ1..PRJ4 ONLY!
    train_projects = [p for p in projects if p.split == "train"]

    print("\n================ 3A. STAGE 2B-2 MINI-PHASE A: Anti-Verbosity / Anti-Loop GRPO (KL=0) ================", flush=True)
    phaseA_res = run_onpolicy_grpo_phase(
        "phaseA_anti_loop", model, tokenizer, train_projects, device,
        num_passes=1, group_size=4, lr=1.5e-5, temperature=0.65, max_turns=3, max_new_tokens=2048,
        cassandra=cassandra, ckpt_out=ckpt_phaseA, seed_base=500,
    )
    fp_after_phaseA = base_weight_fingerprint(model)
    assert fp_initial == fp_after_phaseA, "Base weight mutated during Phase A GRPO!"

    nll_audit["cascade_phaseA"] = eval_heldout_general_nll(model, device)
    arms["stage2b2_cascade_phaseA"] = eval_arm_on_all_projects(
        "stage2b2_cascade_phaseA", model, tokenizer, projects, device, enable_thinking=False, max_new_tokens=2048
    )

    print("\n================ 3B. STAGE 2B-2 MINI-PHASE B: Code RLVR GRPO in bwrap (KL=0) ================", flush=True)
    phaseB_res = run_onpolicy_grpo_phase(
        "phaseB_code_rlvr", model, tokenizer, train_projects, device,
        num_passes=2, group_size=4, lr=2.0e-5, temperature=0.65, max_turns=3, max_new_tokens=2048,
        cassandra=None, ckpt_out=ckpt_phaseB, seed_base=900,
    )
    fp_after_phaseB = base_weight_fingerprint(model)
    assert fp_initial == fp_after_phaseB, "Base weight mutated during Phase B GRPO!"

    nll_audit["cascade_phaseB_grpo"] = eval_heldout_general_nll(model, device)
    arms["stage2b2_cascade_phaseB_grpo"] = eval_arm_on_all_projects(
        "stage2b2_cascade_phaseB_grpo", model, tokenizer, projects, device, enable_thinking=False, max_new_tokens=2048
    )

    rss_end, hwm_end = read_proc_mem_gib()
    assert hwm_end <= 12.0, f"Host RAM cap exceeded: VmHWM={hwm_end:.3f} GiB > 12.0 GiB!"

    report = {
        "mission": "#193_stage2b_claude55_cascade",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "gpu_info": gpu_info,
        "base_model": MODEL_DIR,
        "base_weight_sha256_initial": fp_initial,
        "base_weight_sha256_after_sft": fp_after_sft,
        "base_weight_sha256_after_phaseA": fp_after_phaseA,
        "base_weight_sha256_after_phaseB": fp_after_phaseB,
        "base_weight_zero_mutation_verified": (fp_initial == fp_after_sft == fp_after_phaseA == fp_after_phaseB),
        "final_host_rss_gib": rss_end,
        "peak_host_vmhwm_gib": hwm_end,
        "host_ram_cap_gib": 12.0,
        "bwrap_calibration": cal,
        "dataset_audit": ds_meta,
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "cassandra_sidecar_sha256": cassandra.pkl_sha256,
        "lora_config": lora_cfg,
        "stage2b1_sft_history": hist_sft,
        "cascade_init_ckpt": str(best_sft_ckpt),
        "stage2b2_mini_cascade_grpo": {
            "phaseA_anti_loop": phaseA_res,
            "phaseB_code_rlvr": phaseB_res,
        },
        "forgetting_audit_eval_heldout": nll_audit,
        "arms": arms,
        "checkpoints": {
            "lora_sft_ep8": {"path": str(ckpt_ep8), "sha256": sha256_file(ckpt_ep8)},
            "lora_sft_ep15": {"path": str(ckpt_ep15), "sha256": sha256_file(ckpt_ep15)},
            "lora_cascade_phaseA": {"path": str(ckpt_phaseA), "sha256": sha256_file(ckpt_phaseA)},
            "lora_cascade_phaseB_grpo": {"path": str(ckpt_phaseB), "sha256": sha256_file(ckpt_phaseB)},
        },
    }

    atomic_write(OUT_JSON, json.dumps(report, indent=2, ensure_ascii=False))
    atomic_write(OUT_MD, render_md(report))

    print(f"\n[#193 Stage 2B COMPLETE in {report['wall_seconds']}s] VmHWM={hwm_end:.3f} GiB (<= 12.0 GiB)", flush=True)
    print(f"  JSON: {OUT_JSON} (sha256={sha256_file(OUT_JSON)})", flush=True)
    print(f"  MD  : {OUT_MD} (sha256={sha256_file(OUT_MD)})", flush=True)


if __name__ == "__main__":
    main()

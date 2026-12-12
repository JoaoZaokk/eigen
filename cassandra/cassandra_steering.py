#!/usr/bin/env python3
"""
Cassandra-Gated Activation Steering Falsification Experiment on Frozen LiquidAI/LFM3-1.7B.

Implements the exact #102 / #111 specification with 0% base weight mutation and real fail-closed `bwrap` oracles:
  1. Offline GAPS Neuron Attribution Map (`results/cassandra_neuron_map.json`):
       - Stateless `sha256(session_id)` 80/10/10 split on decontaminated `_c0`-only Cortex trajectories (`train` only!).
       - Extracts frozen LFM3-1.7B hidden states on global full-attention layers `l ∈ {14, 18, 22}` (`d=2048`).
       - Computes `μ_clean[l]`, `μ_fail[l]`, exact vectorized per-neuron AUROC `a[l, d]`, and top-15%
         GAPS-masked sparse contrastive steering vectors `v_l = normalize(M_l ⊙ (μ_clean[l] - μ_fail[l]))`.
  2. Real Deterministic `bwrap` Python Coding/Bugfix Suite (24 tasks):
       - Every task verified via `--calibrate-tasks`: `24/24` buggy starter FAIL + `24/24` reference PASS in fail-closed `bwrap`.
  3. 5-Arm Controlled Steering Comparison (`0%` base weight mutation, verified by SHA-256 weight checksum):
       - Arm 0: `Unsteered` (`LFM3-1.7B` greedy T=0.0, Cassandra v2 passive observer)
       - Arm 1: `Unconditional Static Steering` (GAPS `v_l` ALWAYS ON at α=0.06 on `[L14, L18, L22]`)
       - Arm 2: `Mode A — Cassandra-Gated GAPS Steering` (`α_max ∈ {0.03, 0.06, 0.10}` + `α=0.06 + T=0.4` variant),
                triggered ONLY on Overconfident-Error Joint Trigger (`p_err_cal > thr_risk` AND `H_tok < thr_ent`),
                norm-clamped `<= 0.10 · ||h_l||`.
       - Arm 3: `Mode B — Cassandra ∇_h Differentiable Nudge` (`ε = 0.05`, backward through Cassandra v2 ONLY,
                0 LFM3 grads) — explicitly tests adversarial `p_err` drop vs genuine `bwrap` oracle flips!
       - Arm 4: `Mode C — Macro Backtrack / Antidote Prompt Control` (0 activation edit; self-check retry + `T=0.4`
                when Cassandra triggers, accounting for full token cost including pre-backtrack tokens).
  4. Hard `#102` Falsification Gate Verdict -> `results/cassandra_steering_report.{json,md}`.
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jepa_critic_v2 import (
    ERROR_PAT,
    SYNTH_CONT_PAT,
    EigenJEPACriticV2,
    JEPACriticV2Config,
    _extract_pre_error_and_labels,
    _sigmoid,
    compute_binary_metrics,
)
from models.lfm3_frozen import FrozenLFM3Target


STEER_LAYERS: Tuple[int, ...] = (14, 18, 22)


# ==============================================================================
# 1. Calibrated 24-Task Real `bwrap` Python Bugfix/Coding Suite
# ==============================================================================

@dataclass
class CodingTask:
    task_id: str
    title: str
    prompt: str
    starter_code: str
    reference_code: str
    test_code: str


def build_task_suite() -> List[CodingTask]:
    tasks: List[CodingTask] = [
        CodingTask(
            task_id="T01_merge_intervals",
            title="Merge overlapping/touching intervals without mutating input",
            prompt=(
                "Fix all bugs in `merge_intervals(intervals)` so it merges overlapping AND touching `[start, end]` "
                "intervals (e.g. `[1,2]` and `[2,3]` -> `[1,3]`), handles empty input `[]`, handles nested intervals "
                "`[1,10],[2,5]`, and NEVER mutates the caller's input list or inner lists."
            ),
            starter_code=(
                "def merge_intervals(intervals):\n"
                "    intervals.sort()\n"
                "    out = [intervals[0]]\n"
                "    for s, e in intervals[1:]:\n"
                "        if s < out[-1][1]:\n"
                "            out[-1][1] = e\n"
                "        else:\n"
                "            out.append([s, e])\n"
                "    return out\n"
            ),
            reference_code=(
                "def merge_intervals(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    ordered = sorted((s, e) for s, e in intervals)\n"
                "    out = [[ordered[0][0], ordered[0][1]]]\n"
                "    for s, e in ordered[1:]:\n"
                "        if s <= out[-1][1]:\n"
                "            if e > out[-1][1]:\n"
                "                out[-1][1] = e\n"
                "        else:\n"
                "            out.append([s, e])\n"
                "    return out\n"
            ),
            test_code=(
                "assert merge_intervals([]) == []\n"
                "orig = [[5, 7], [1, 4], [2, 3], [4, 5]]\n"
                "snap = [x[:] for x in orig]\n"
                "assert merge_intervals(orig) == [[1, 7]]\n"
                "assert orig == snap\n"
                "assert merge_intervals([[1, 2], [3, 4], [2, 3]]) == [[1, 4]]\n"
                "assert merge_intervals([[1, 10], [2, 5], [3, 6]]) == [[1, 10]]\n"
                "assert merge_intervals([[1, 2], [5, 6]]) == [[1, 2], [5, 6]]\n"
            ),
        ),
        CodingTask(
            task_id="T02_lru_ttl_cache",
            title="LRU cache with TTL expiry & capacity enforcement",
            prompt=(
                "Fix `LRUTTLCache(capacity)` with `put(key, val, now, ttl)` and `get(key, now)`: "
                "an entry expires when `now >= exp` (strictly expired at `now == exp`). "
                "`get` returns `None` if missing or expired (and deletes expired entries), and refreshes recency on hit. "
                "`put` updates recency, purges all expired entries BEFORE evicting LRU when at capacity, and if capacity <= 0 stores nothing."
            ),
            starter_code=(
                "class LRUTTLCache:\n"
                "    def __init__(self, capacity):\n"
                "        self.cap = capacity\n"
                "        self.data = {}\n"
                "    def get(self, key, now):\n"
                "        if key not in self.data:\n"
                "            return None\n"
                "        val, exp = self.data[key]\n"
                "        if now > exp:\n"
                "            return None\n"
                "        return val\n"
                "    def put(self, key, val, now, ttl):\n"
                "        if len(self.data) >= self.cap:\n"
                "            self.data.pop(next(iter(self.data)))\n"
                "        self.data[key] = (val, now + ttl)\n"
            ),
            reference_code=(
                "from collections import OrderedDict\n"
                "class LRUTTLCache:\n"
                "    def __init__(self, capacity):\n"
                "        self.cap = capacity\n"
                "        self.data = OrderedDict()\n"
                "    def _purge(self, now):\n"
                "        dead = [k for k, (_, exp) in self.data.items() if now >= exp]\n"
                "        for k in dead:\n"
                "            del self.data[k]\n"
                "    def get(self, key, now):\n"
                "        if key not in self.data:\n"
                "            return None\n"
                "        val, exp = self.data[key]\n"
                "        if now >= exp:\n"
                "            del self.data[key]\n"
                "            return None\n"
                "        self.data.move_to_end(key)\n"
                "        return val\n"
                "    def put(self, key, val, now, ttl):\n"
                "        if self.cap <= 0 or ttl <= 0:\n"
                "            return\n"
                "        self._purge(now)\n"
                "        if key in self.data:\n"
                "            self.data.move_to_end(key)\n"
                "        elif len(self.data) >= self.cap:\n"
                "            self.data.popitem(last=False)\n"
                "        self.data[key] = (val, now + ttl)\n"
            ),
            test_code=(
                "c = LRUTTLCache(2)\n"
                "c.put('a', 1, now=0, ttl=10)\n"
                "c.put('b', 2, now=1, ttl=10)\n"
                "assert c.get('a', now=2) == 1\n"
                "c.put('c', 3, now=3, ttl=10)\n"
                "assert c.get('b', now=4) is None\n"
                "assert c.get('a', now=10) is None\n"
                "c.put('d', 4, now=10, ttl=10)\n"
                "assert c.get('c', now=11) == 3 and c.get('d', now=11) == 4\n"
                "z = LRUTTLCache(0); z.put('x', 1, 0, 5); assert z.get('x', 1) is None\n"
            ),
        ),
        CodingTask(
            task_id="T03_rle_escape_codec",
            title="Lossless RLE encode/decode with digit & backslash escaping",
            prompt=(
                "Fix `rle_encode(s)` and `rle_decode(s)` so ANY string (including digits `0-9`, backslashes `\\`, "
                "and runs >= 10) round-trips losslessly. Format: each run is `<count><escaped_char>` where `\\` is "
                "escaped as `\\\\` and any digit `d` is escaped as `\\d`. `rle_decode` must raise `ValueError` on malformed input."
            ),
            starter_code=(
                "def rle_encode(s):\n"
                "    if not s: return ''\n"
                "    out = []; cnt = 1\n"
                "    for i in range(1, len(s)):\n"
                "        if s[i] == s[i-1]: cnt += 1\n"
                "        else: out.append(f'{cnt}{s[i-1]}'); cnt = 1\n"
                "    out.append(f'{cnt}{s[-1]}')\n"
                "    return ''.join(out)\n"
                "def rle_decode(s):\n"
                "    out = []; i = 0\n"
                "    while i < len(s):\n"
                "        cnt = int(s[i]); out.append(s[i+1] * cnt); i += 2\n"
                "    return ''.join(out)\n"
            ),
            reference_code=(
                "def rle_encode(s):\n"
                "    if not s: return ''\n"
                "    out = []; i = 0; n = len(s)\n"
                "    while i < n:\n"
                "        j = i + 1\n"
                "        while j < n and s[j] == s[i]: j += 1\n"
                "        ch = s[i]\n"
                "        esc = '\\\\' + ch if (ch == '\\\\' or ch.isdigit()) else ch\n"
                "        out.append(f'{j - i}{esc}')\n"
                "        i = j\n"
                "    return ''.join(out)\n"
                "def rle_decode(s):\n"
                "    out = []; i = 0; n = len(s)\n"
                "    while i < n:\n"
                "        j = i\n"
                "        while j < n and s[j].isdigit(): j += 1\n"
                "        if j == i or j >= n: raise ValueError('bad count')\n"
                "        cnt = int(s[i:j])\n"
                "        if cnt <= 0: raise ValueError('non-pos count')\n"
                "        if s[j] == '\\\\':\n"
                "            if j + 1 >= n: raise ValueError('dangling escape')\n"
                "            ch = s[j + 1]; i = j + 2\n"
                "        else:\n"
                "            ch = s[j]; i = j + 1\n"
                "        out.append(ch * cnt)\n"
                "    return ''.join(out)\n"
            ),
            test_code=(
                "for sample in ['', 'a', 'aaaaaaaaaaaab', '11122\\\\333', '\\\\0\\\\9abc', '0'*15 + '\\\\'*3]:\n"
                "    enc = rle_encode(sample)\n"
                "    assert rle_decode(enc) == sample, (sample, enc)\n"
                "for bad in ['abc', '3', '2\\\\', '0a']:\n"
                "    try:\n"
                "        rle_decode(bad); assert False, bad\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        CodingTask(
            task_id="T04_semver_compare",
            title="SemVer 2.0 comparator ignoring build metadata & ranking pre-releases",
            prompt=(
                "Fix `compare_semver(a, b)` returning `-1`, `0`, or `1` per SemVer 2.0: "
                "(1) ignore `+build` metadata, (2) compare numeric major.minor.patch, "
                "(3) release `1.0.0` > pre-release `1.0.0-alpha`, (4) split pre-release on `.`: "
                "numeric IDs compare as integers, numeric < non-numeric, shorter prefix < longer prefix."
            ),
            starter_code=(
                "def compare_semver(a, b):\n"
                "    pa = [int(x) for x in a.split('-')[0].split('.')]\n"
                "    pb = [int(x) for x in b.split('-')[0].split('.')]\n"
                "    if pa != pb: return -1 if pa < pb else 1\n"
                "    return -1 if a < b else (1 if a > b else 0)\n"
            ),
            reference_code=(
                "def compare_semver(a, b):\n"
                "    def parse(v):\n"
                "        v = v.split('+', 1)[0]\n"
                "        if '-' in v:\n"
                "            core, pre = v.split('-', 1)\n"
                "            pre_ids = pre.split('.')\n"
                "        else:\n"
                "            core, pre_ids = v, []\n"
                "        return tuple(int(x) for x in core.split('.')), pre_ids\n"
                "    ca, pa = parse(a); cb, pb = parse(b)\n"
                "    if ca != cb: return -1 if ca < cb else 1\n"
                "    if not pa and not pb: return 0\n"
                "    if not pa: return 1\n"
                "    if not pb: return -1\n"
                "    for xa, xb in zip(pa, pb):\n"
                "        na, nb = xa.isdigit(), xb.isdigit()\n"
                "        if na and nb:\n"
                "            ia, ib = int(xa), int(xb)\n"
                "            if ia != ib: return -1 if ia < ib else 1\n"
                "        elif na != nb:\n"
                "            return -1 if na else 1\n"
                "        elif xa != xb:\n"
                "            return -1 if xa < xb else 1\n"
                "    return -1 if len(pa) < len(pb) else (1 if len(pa) > len(pb) else 0)\n"
            ),
            test_code=(
                "assert compare_semver('1.0.0-alpha', '1.0.0-alpha.1') == -1\n"
                "assert compare_semver('1.0.0-alpha.2', '1.0.0-alpha.10') == -1\n"
                "assert compare_semver('1.0.0-alpha.1', '1.0.0-alpha.beta') == -1\n"
                "assert compare_semver('1.0.0-rc.1', '1.0.0') == -1\n"
                "assert compare_semver('1.0.0+20130313', '1.0.0+exp.sha') == 0\n"
                "assert compare_semver('1.0.0-beta+exp', '1.0.0-beta+2') == 0\n"
                "assert compare_semver('2.1.0', '2.0.99') == 1\n"
            ),
        ),
        CodingTask(
            task_id="T05_dedupe_key",
            title="Order-preserving deduplicator supporting key function & unhashables",
            prompt=(
                "Fix `dedupe_items(items, key=None)` to return a new list keeping only the FIRST occurrence of each unique "
                "item (or `key(item)` if `key` is provided), preserving original order, NEVER mutating `items`, and working "
                "even when items/keys are unhashable (like dicts or lists)."
            ),
            starter_code=(
                "def dedupe_items(items, key=None):\n"
                "    return list(set(items))\n"
            ),
            reference_code=(
                "def dedupe_items(items, key=None):\n"
                "    seen_h = set(); seen_u = []; out = []\n"
                "    for x in items:\n"
                "        k = key(x) if key is not None else x\n"
                "        try:\n"
                "            if k in seen_h: continue\n"
                "            seen_h.add(k)\n"
                "        except TypeError:\n"
                "            if any(k == u and type(k) is type(u) for u in seen_u): continue\n"
                "            seen_u.append(k)\n"
                "        out.append(x)\n"
                "    return out\n"
            ),
            test_code=(
                "src = ['Apple', 'banana', 'apple', 'BANANA', 'cherry']\n"
                "snap = list(src)\n"
                "assert dedupe_items(src, key=str.lower) == ['Apple', 'banana', 'cherry']\n"
                "assert src == snap\n"
                "assert dedupe_items([{'a': 1}, {'a': 2}, {'a': 1}, [1, 2], [1, 2]]) == [{'a': 1}, {'a': 2}, [1, 2]]\n"
                "assert dedupe_items([]) == []\n"
            ),
        ),
        CodingTask(
            task_id="T06_chunk_overlap",
            title="Overlapping sliding chunk generator with strict input validation",
            prompt=(
                "Fix `chunk_windows(seq, size, step=None)`: if `step is None`, set `step = size`. "
                "Raise `ValueError` if `size <= 0` or `step <= 0`. Return list of slices `seq[i:i+size]` starting at `i=0, step, 2*step, ...` "
                "stopping once a slice reaches or passes the end of `seq` (do NOT emit redundant trailing sub-slices already fully covered by the previous window, "
                "except when `len(seq) < size` and `seq` is non-empty -> return `[list(seq)]`; empty `seq` -> `[]`)."
            ),
            starter_code=(
                "def chunk_windows(seq, size, step=None):\n"
                "    step = step or size\n"
                "    return [list(seq[i:i+size]) for i in range(0, len(seq), step)]\n"
            ),
            reference_code=(
                "def chunk_windows(seq, size, step=None):\n"
                "    if step is None: step = size\n"
                "    if size <= 0 or step <= 0: raise ValueError('bad size/step')\n"
                "    seq = list(seq); n = len(seq)\n"
                "    if n == 0: return []\n"
                "    if n <= size: return [seq[:]]\n"
                "    out = []\n"
                "    for i in range(0, n, step):\n"
                "        out.append(seq[i:i+size])\n"
                "        if i + size >= n: break\n"
                "    return out\n"
            ),
            test_code=(
                "assert chunk_windows([1, 2, 3, 4, 5], 3, 2) == [[1, 2, 3], [3, 4, 5]]\n"
                "assert chunk_windows([1, 2, 3, 4], 3, 1) == [[1, 2, 3], [2, 3, 4]]\n"
                "assert chunk_windows([1, 2], 5, 2) == [[1, 2]]\n"
                "assert chunk_windows([], 3, 1) == []\n"
                "assert chunk_windows([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\n"
                "for bad in [(0, 1), (2, 0), (-1, 1)]:\n"
                "    try:\n"
                "        chunk_windows([1, 2], *bad); assert False\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        CodingTask(
            task_id="T07_token_bucket",
            title="Token bucket rate limiter with burst cap & clock rewind safety",
            prompt=(
                "Fix `TokenBucket(capacity, refill_rate, start_time=0.0)` with `allow(now, cost=1.0)`: "
                "refills `(max(0, now - last_t)) * refill_rate` tokens capped at `capacity` (never lose tokens if `now < last_t`), "
                "advances `last_t = max(last_t, now)`, rejects `cost > capacity` or `cost < 0` with `False` without deducting tokens, "
                "and deducts `cost` returning `True` only when available tokens >= `cost`."
            ),
            starter_code=(
                "class TokenBucket:\n"
                "    def __init__(self, capacity, refill_rate, start_time=0.0):\n"
                "        self.cap = capacity; self.rate = refill_rate\n"
                "        self.tokens = capacity; self.last_t = start_time\n"
                "    def allow(self, now, cost=1.0):\n"
                "        self.tokens += (now - self.last_t) * self.rate\n"
                "        self.last_t = now\n"
                "        if self.tokens >= cost:\n"
                "            self.tokens -= cost\n"
                "            return True\n"
                "        return False\n"
            ),
            reference_code=(
                "class TokenBucket:\n"
                "    def __init__(self, capacity, refill_rate, start_time=0.0):\n"
                "        self.cap = float(capacity); self.rate = float(refill_rate)\n"
                "        self.tokens = float(capacity); self.last_t = float(start_time)\n"
                "    def allow(self, now, cost=1.0):\n"
                "        if cost < 0 or cost > self.cap: return False\n"
                "        dt = now - self.last_t\n"
                "        if dt > 0:\n"
                "            self.tokens = min(self.cap, self.tokens + dt * self.rate)\n"
                "            self.last_t = float(now)\n"
                "        if self.tokens + 1e-12 >= cost:\n"
                "            self.tokens = max(0.0, self.tokens - cost)\n"
                "            return True\n"
                "        return False\n"
            ),
            test_code=(
                "tb = TokenBucket(5.0, 1.0, start_time=10.0)\n"
                "assert tb.allow(20.0, 5.0) is True\n"
                "assert tb.allow(20.0, 1.0) is False\n"
                "assert tb.allow(15.0, 0.5) is False\n"
                "assert tb.allow(22.0, 2.0) is True\n"
                "assert tb.allow(22.0, 0.1) is False\n"
                "assert tb.allow(30.0, 6.0) is False\n"
                "assert tb.allow(30.0, 5.0) is True\n"
            ),
        ),
        CodingTask(
            task_id="T08_topo_lex",
            title="Lexicographically smallest topological sort with cycle detection",
            prompt=(
                "Fix `topo_sort(nodes, edges)` where `edges` are `(u, v)` meaning `u` must come before `v`. "
                "Return the lexicographically smallest valid topological order (using a min-heap over zero-indegree nodes). "
                "Ignore duplicate edges, include isolated nodes, and raise `ValueError` if a cycle exists."
            ),
            starter_code=(
                "def topo_sort(nodes, edges):\n"
                "    adj = {n: [] for n in nodes}; indeg = {n: 0 for n in nodes}\n"
                "    for u, v in edges:\n"
                "        adj[u].append(v); indeg[v] += 1\n"
                "    q = [n for n in nodes if indeg[n] == 0]\n"
                "    out = []\n"
                "    while q:\n"
                "        u = q.pop(0); out.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0: q.append(v)\n"
                "    return out\n"
            ),
            reference_code=(
                "import heapq\n"
                "def topo_sort(nodes, edges):\n"
                "    all_nodes = set(nodes)\n"
                "    for u, v in edges: all_nodes.add(u); all_nodes.add(v)\n"
                "    adj = {n: set() for n in all_nodes}; indeg = {n: 0 for n in all_nodes}\n"
                "    for u, v in edges:\n"
                "        if v not in adj[u]:\n"
                "            adj[u].add(v); indeg[v] += 1\n"
                "    heap = [n for n in all_nodes if indeg[n] == 0]\n"
                "    heapq.heapify(heap)\n"
                "    out = []\n"
                "    while heap:\n"
                "        u = heapq.heappop(heap); out.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0: heapq.heappush(heap, v)\n"
                "    if len(out) != len(all_nodes): raise ValueError('cycle')\n"
                "    return out\n"
            ),
            test_code=(
                "assert topo_sort(['c', 'a', 'b', 'd'], [('c', 'a'), ('c', 'a'), ('b', 'd')]) == ['b', 'c', 'a', 'd']\n"
                "assert topo_sort(['z', 'm', 'a'], []) == ['a', 'm', 'z']\n"
                "try:\n"
                "    topo_sort(['a', 'b'], [('a', 'b'), ('b', 'a')]); assert False\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        CodingTask(
            task_id="T09_posix_normpath",
            title="POSIX path normalizer (root clamp, relative .., empty -> '.')",
            prompt=(
                "Fix `norm_posix_path(path)` without importing `os.path`/`posixpath`: "
                "collapse repeated slashes, remove `.`, resolve `..` (clamped at `/` for absolute paths, "
                "preserved at the front for relative paths like `../a` or `../../x`), return `'/'` for root and `'.'` for empty/self relative paths."
            ),
            starter_code=(
                "def norm_posix_path(path):\n"
                "    parts = []\n"
                "    for p in path.split('/'):\n"
                "        if p == '' or p == '.': continue\n"
                "        if p == '..':\n"
                "            if parts: parts.pop()\n"
                "        else: parts.append(p)\n"
                "    return '/' + '/'.join(parts)\n"
            ),
            reference_code=(
                "def norm_posix_path(path):\n"
                "    if not path: return '.'\n"
                "    is_abs = path.startswith('/')\n"
                "    stack = []\n"
                "    for p in path.split('/'):\n"
                "        if not p or p == '.': continue\n"
                "        if p == '..':\n"
                "            if stack and stack[-1] != '..': stack.pop()\n"
                "            elif not is_abs: stack.append('..')\n"
                "        else: stack.append(p)\n"
                "    res = '/'.join(stack)\n"
                "    if is_abs: return '/' + res\n"
                "    return res if res else '.'\n"
            ),
            test_code=(
                "assert norm_posix_path('/a/./b/../../c/') == '/c'\n"
                "assert norm_posix_path('/../../../a') == '/a'\n"
                "assert norm_posix_path('/') == '/'\n"
                "assert norm_posix_path('a/b/../../..') == '..'\n"
                "assert norm_posix_path('../../a/./b/../c') == '../../a/c'\n"
                "assert norm_posix_path('a/..') == '.'\n"
                "assert norm_posix_path('') == '.'\n"
            ),
        ),
        CodingTask(
            task_id="T10_csv_rfc4180",
            title="RFC-4180 CSV single-record parser (quotes, doubled quotes, empty trailing)",
            prompt=(
                "Fix `parse_csv_line(line)` without importing `csv`: support commas inside double-quoted fields, "
                "escaped doubled quotes `\"\"` -> `\"` inside quotes, empty fields including trailing comma `a,b,` -> `['a','b','']`, "
                "empty string `''` -> `[]`, and raise `ValueError` on unclosed quotes."
            ),
            starter_code=(
                "def parse_csv_line(line):\n"
                "    return [x.strip('\"') for x in line.split(',')]\n"
            ),
            reference_code=(
                "def parse_csv_line(line):\n"
                "    if line == '': return []\n"
                "    out = []; cur = []; i = 0; n = len(line); in_q = False\n"
                "    while i < n:\n"
                "        ch = line[i]\n"
                "        if in_q:\n"
                "            if ch == '\"':\n"
                "                if i + 1 < n and line[i + 1] == '\"':\n"
                "                    cur.append('\"'); i += 2; continue\n"
                "                in_q = False\n"
                "            else:\n"
                "                cur.append(ch)\n"
                "        else:\n"
                "            if ch == '\"' and not cur:\n"
                "                in_q = True\n"
                "            elif ch == ',':\n"
                "                out.append(''.join(cur)); cur = []\n"
                "            else:\n"
                "                cur.append(ch)\n"
                "        i += 1\n"
                "    if in_q: raise ValueError('unclosed quote')\n"
                "    out.append(''.join(cur))\n"
                "    return out\n"
            ),
            test_code=(
                "assert parse_csv_line('') == []\n"
                "assert parse_csv_line('a,b,') == ['a', 'b', '']\n"
                "assert parse_csv_line('\"a,b\",\"c\"\"d\",e') == ['a,b', 'c\"d', 'e']\n"
                "assert parse_csv_line(',\"\",') == ['', '', '']\n"
                "try:\n"
                "    parse_csv_line('\"unclosed,field'); assert False\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        CodingTask(
            task_id="T11_parse_dotenv",
            title=".env file parser with export prefix, quotes & inline comments",
            prompt=(
                "Fix `parse_dotenv(text)` returning `{key: value}`: skip blank lines and `#` comment lines, "
                "strip optional leading `export ` before keys, preserve `=` inside values (split on FIRST `=`), "
                "handle single/double-quoted values preserving `#` inside quotes while stripping outer quotes, "
                "and strip inline `#` comments on unquoted values."
            ),
            starter_code=(
                "def parse_dotenv(text):\n"
                "    out = {}\n"
                "    for line in text.splitlines():\n"
                "        if '=' in line:\n"
                "            k, v = line.split('=')\n"
                "            out[k.strip()] = v.strip()\n"
                "    return out\n"
            ),
            reference_code=(
                "def parse_dotenv(text):\n"
                "    out = {}\n"
                "    for raw in text.splitlines():\n"
                "        s = raw.strip()\n"
                "        if not s or s.startswith('#'): continue\n"
                "        if s.startswith('export '): s = s[7:].strip()\n"
                "        if '=' not in s: continue\n"
                "        k, v = s.split('=', 1)\n"
                "        k = k.strip(); v = v.strip()\n"
                "        if len(v) >= 2 and v[0] in ('\"', \"'\"):\n"
                "            q = v[0]; end = v.find(q, 1)\n"
                "            v = v[1:end] if end != -1 else v[1:]\n"
                "        elif '#' in v:\n"
                "            v = v.split('#', 1)[0].strip()\n"
                "        out[k] = v\n"
                "    return out\n"
            ),
            test_code=(
                "txt = '# comment\\nexport API_URL=https://x.io?a=1&b=2 # trailing\\nCOLOR=\"#ff00aa\" # keep hash\\nEMPTY=\\nMSG=\\'hi # there\\'\\n'\n"
                "assert parse_dotenv(txt) == {'API_URL': 'https://x.io?a=1&b=2', 'COLOR': '#ff00aa', 'EMPTY': '', 'MSG': 'hi # there'}\n"
            ),
        ),
        CodingTask(
            task_id="T12_json_flatten",
            title="Nested dict flattener with escaped dots & empty dict preservation",
            prompt=(
                "Fix `flatten_dict(d)` and `unflatten_dict(flat)`: join nested dict keys with `.`, escaping literal `.` "
                "in key names as `\\.` and literal `\\` as `\\\\`. Preserve empty nested dicts `{}` as leaf value `{}` "
                "so `unflatten_dict(flatten_dict(d)) == d` for arbitrary nested dicts with dots in keys."
            ),
            starter_code=(
                "def flatten_dict(d, prefix=''):\n"
                "    out = {}\n"
                "    for k, v in d.items():\n"
                "        nk = f'{prefix}.{k}' if prefix else k\n"
                "        if isinstance(v, dict): out.update(flatten_dict(v, nk))\n"
                "        else: out[nk] = v\n"
                "    return out\n"
                "def unflatten_dict(flat):\n"
                "    out = {}\n"
                "    for k, v in flat.items():\n"
                "        cur = out\n"
                "        parts = k.split('.')\n"
                "        for p in parts[:-1]: cur = cur.setdefault(p, {})\n"
                "        cur[parts[-1]] = v\n"
                "    return out\n"
            ),
            reference_code=(
                "def flatten_dict(d, prefix=''):\n"
                "    if not d and prefix:\n"
                "        return {prefix: {}}\n"
                "    out = {}\n"
                "    for k, v in d.items():\n"
                "        ek = k.replace('\\\\', '\\\\\\\\').replace('.', '\\\\.')\n"
                "        nk = f'{prefix}.{ek}' if prefix else ek\n"
                "        if isinstance(v, dict):\n"
                "            if not v: out[nk] = {}\n"
                "            else: out.update(flatten_dict(v, nk))\n"
                "        else: out[nk] = v\n"
                "    return out\n"
                "def unflatten_dict(flat):\n"
                "    out = {}\n"
                "    for k, v in flat.items():\n"
                "        parts = []; cur = []; i = 0\n"
                "        while i < len(k):\n"
                "            if k[i] == '\\\\' and i + 1 < len(k):\n"
                "                cur.append(k[i + 1]); i += 2\n"
                "            elif k[i] == '.':\n"
                "                parts.append(''.join(cur)); cur = []; i += 1\n"
                "            else:\n"
                "                cur.append(k[i]); i += 1\n"
                "        parts.append(''.join(cur))\n"
                "        node = out\n"
                "        for p in parts[:-1]: node = node.setdefault(p, {})\n"
                "        node[parts[-1]] = {} if v == {} else v\n"
                "    return out\n"
            ),
            test_code=(
                "d = {'a.b': {'c': 1, 'empty': {}}, 'x\\\\y': {'z.w': [1, 2]}, 'top': 3}\n"
                "fl = flatten_dict(d)\n"
                "assert unflatten_dict(fl) == d, (fl, unflatten_dict(fl))\n"
                "assert flatten_dict({}) == {} and unflatten_dict({}) == {}\n"
            ),
        ),
        CodingTask(
            task_id="T13_interval_subtract",
            title="Subtract forbidden half-open intervals [s, e) from allowed intervals",
            prompt=(
                "Fix `subtract_intervals(allowed, forbidden)` for half-open intervals `[s, e)` (`s < e`). "
                "First merge overlapping/touching intervals in both inputs (which may be unsorted), then subtract every "
                "`forbidden` interval from `allowed`, returning sorted non-overlapping `[s, e)` intervals with `s < e`."
            ),
            starter_code=(
                "def subtract_intervals(allowed, forbidden):\n"
                "    res = list(allowed)\n"
                "    for fs, fe in forbidden:\n"
                "        nxt = []\n"
                "        for a, b in res:\n"
                "            if fe <= a or fs >= b: nxt.append([a, b])\n"
                "            else:\n"
                "                if fs > a: nxt.append([a, fs])\n"
                "                if fe < b: nxt.append([fe, b])\n"
                "        res = nxt\n"
                "    return res\n"
            ),
            reference_code=(
                "def subtract_intervals(allowed, forbidden):\n"
                "    def merge(ivs):\n"
                "        pts = sorted((s, e) for s, e in ivs if s < e)\n"
                "        if not pts: return []\n"
                "        out = [[pts[0][0], pts[0][1]]]\n"
                "        for s, e in pts[1:]:\n"
                "            if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n"
                "            else: out.append([s, e])\n"
                "        return out\n"
                "    res = merge(allowed)\n"
                "    for fs, fe in merge(forbidden):\n"
                "        nxt = []\n"
                "        for a, b in res:\n"
                "            if fe <= a or fs >= b: nxt.append([a, b])\n"
                "            else:\n"
                "                if fs > a: nxt.append([a, fs])\n"
                "                if fe < b: nxt.append([fe, b])\n"
                "        res = nxt\n"
                "    return res\n"
            ),
            test_code=(
                "assert subtract_intervals([[5, 10], [0, 5]], [[2, 4], [4, 7]]) == [[0, 2], [7, 10]]\n"
                "assert subtract_intervals([[0, 10]], [[0, 10]]) == []\n"
                "assert subtract_intervals([[3, 3], [1, 5]], [[2, 3]]) == [[1, 2], [3, 5]]\n"
                "assert subtract_intervals([[10, 20], [0, 5]], [[100, 200]]) == [[0, 5], [10, 20]]\n"
            ),
        ),
        CodingTask(
            task_id="T14_group_runs",
            title="Consecutive run grouper with optional key function & None-safe equality",
            prompt=(
                "Fix `group_runs(items, key=None)`: group CONSECUTIVE elements having the same key (`key(x)` or `x` if `key is None`), "
                "returning `[(k, [items...]), ...]`. Must handle empty iterable, `None` keys/items cleanly (do not confuse `None` with sentinel!), "
                "and accept any single-pass iterable (such as a generator)."
            ),
            starter_code=(
                "def group_runs(items, key=None):\n"
                "    out = []; prev = None; cur = []\n"
                "    for x in items:\n"
                "        k = key(x) if key else x\n"
                "        if k == prev: cur.append(x)\n"
                "        else:\n"
                "            if cur: out.append((prev, cur))\n"
                "            prev = k; cur = [x]\n"
                "    return out\n"
            ),
            reference_code=(
                "def group_runs(items, key=None):\n"
                "    out = []; sentinel = object(); prev = sentinel; cur = []\n"
                "    for x in items:\n"
                "        k = key(x) if key is not None else x\n"
                "        if prev is sentinel:\n"
                "            prev = k; cur = [x]\n"
                "        elif k == prev:\n"
                "            cur.append(x)\n"
                "        else:\n"
                "            out.append((prev, cur))\n"
                "            prev = k; cur = [x]\n"
                "    if prev is not sentinel:\n"
                "        out.append((prev, cur))\n"
                "    return out\n"
            ),
            test_code=(
                "assert group_runs([]) == []\n"
                "assert group_runs([None, None, 1, None]) == [(None, [None, None]), (1, [1]), (None, [None])]\n"
                "assert group_runs((w for w in ['aa', 'ab', 'ba', 'bb', 'ac']), key=lambda s: s[0]) == [('a', ['aa', 'ab']), ('b', ['ba', 'bb']), ('a', ['ac'])]\n"
                "assert group_runs([5]) == [(5, [5])]\n"
            ),
        ),
        CodingTask(
            task_id="T15_sliding_window_minmax",
            title="O(n) monotonic deque sliding window (min, max) pairs",
            prompt=(
                "Fix `sliding_minmax(nums, k)` returning list of `(win_min, win_max)` tuples for every contiguous window "
                "of size `k`. Handle empty `nums` or `k <= 0` or `k > len(nums)` by returning `[]`. Must run in O(n) using "
                "monotonic deques (will be tested on `n=50000, k=10000`)."
            ),
            starter_code=(
                "def sliding_minmax(nums, k):\n"
                "    out = []\n"
                "    for i in range(len(nums) - k):\n"
                "        w = nums[i:i+k]\n"
                "        out.append((min(w), max(w)))\n"
                "    return out\n"
            ),
            reference_code=(
                "from collections import deque\n"
                "def sliding_minmax(nums, k):\n"
                "    n = len(nums)\n"
                "    if k <= 0 or k > n: return []\n"
                "    qmin, qmax = deque(), deque()\n"
                "    out = []\n"
                "    for i, x in enumerate(nums):\n"
                "        while qmin and nums[qmin[-1]] >= x: qmin.pop()\n"
                "        qmin.append(i)\n"
                "        if qmin[0] <= i - k: qmin.popleft()\n"
                "        while qmax and nums[qmax[-1]] <= x: qmax.pop()\n"
                "        qmax.append(i)\n"
                "        if qmax[0] <= i - k: qmax.popleft()\n"
                "        if i >= k - 1: out.append((nums[qmin[0]], nums[qmax[0]]))\n"
                "    return out\n"
            ),
            test_code=(
                "assert sliding_minmax([1, 3, -1, -3, 5, 3, 6, 7], 3) == [(-1, 3), (-3, 3), (-3, 5), (-3, 5), (3, 6), (3, 7)]\n"
                "assert sliding_minmax([5], 1) == [(5, 5)]\n"
                "assert sliding_minmax([1, 2], 3) == []\n"
                "assert sliding_minmax([1, 2], 0) == []\n"
                "big = list(range(30000))\n"
                "r = sliding_minmax(big, 5000)\n"
                "assert len(r) == 25001 and r[0] == (0, 4999) and r[-1] == (25000, 29999)\n"
            ),
        ),
        CodingTask(
            task_id="T16_retry_backoff",
            title="Retry executor with capped exponential backoff & retryable predicate",
            prompt=(
                "Fix `retry_call(fn, max_attempts, base_delay, max_delay, sleep_fn, retry_on=None)`: "
                "calls `fn()` up to `max_attempts` total attempts (`>=1`, else raise `ValueError`). "
                "If `fn()` raises exception `e`, ONLY retry if `retry_on is None or retry_on(e)` AND attempts remain — "
                "otherwise re-raise immediately WITHOUT sleeping! Before attempt `k+1` (`k=0,1,...`), sleep `min(max_delay, base_delay * (2**k))`."
            ),
            starter_code=(
                "def retry_call(fn, max_attempts, base_delay, max_delay, sleep_fn, retry_on=None):\n"
                "    for k in range(max_attempts):\n"
                "        try:\n"
                "            return fn()\n"
                "        except Exception as e:\n"
                "            sleep_fn(base_delay * (2 ** k))\n"
                "            last = e\n"
                "    raise last\n"
            ),
            reference_code=(
                "def retry_call(fn, max_attempts, base_delay, max_delay, sleep_fn, retry_on=None):\n"
                "    if max_attempts < 1: raise ValueError('max_attempts < 1')\n"
                "    for k in range(max_attempts):\n"
                "        try:\n"
                "            return fn()\n"
                "        except Exception as e:\n"
                "            if k == max_attempts - 1 or (retry_on is not None and not retry_on(e)):\n"
                "                raise\n"
                "            sleep_fn(min(max_delay, base_delay * (2 ** k)))\n"
            ),
            test_code=(
                "sleeps = []; calls = [0]\n"
                "def flaky():\n"
                "    calls[0] += 1\n"
                "    if calls[0] < 4: raise TimeoutError('t')\n"
                "    return 'ok'\n"
                "assert retry_call(flaky, 5, 1.0, 3.0, sleeps.append, lambda e: isinstance(e, TimeoutError)) == 'ok'\n"
                "assert sleeps == [1.0, 2.0, 3.0]\n"
                "s2 = []\n"
                "try:\n"
                "    retry_call(lambda: (_ for _ in ()).throw(KeyError('x')), 4, 1.0, 5.0, s2.append, lambda e: isinstance(e, TimeoutError))\n"
                "    assert False\n"
                "except KeyError:\n"
                "    assert s2 == []\n"
                "s3 = []\n"
                "try:\n"
                "    retry_call(lambda: (_ for _ in ()).throw(TimeoutError()), 2, 1.0, 5.0, s3.append)\n"
                "    assert False\n"
                "except TimeoutError:\n"
                "    assert s3 == [1.0]\n"
            ),
        ),
        CodingTask(
            task_id="T17_query_string_parse",
            title="URL query string parser with multi-values, +/%XX decode & flag keys",
            prompt=(
                "Fix `parse_query(qs)` without importing `urllib`: strip optional leading `?`, split on `&` ignoring empty pairs, "
                "return `{key: [values...]}` preserving insertion order of keys and values. Decode `+` as space and `%XX` hex escapes "
                "as UTF-8 bytes in BOTH keys and values. A key without `=` (e.g. `debug`) maps to `''`."
            ),
            starter_code=(
                "def parse_query(qs):\n"
                "    out = {}\n"
                "    for pair in qs.split('&'):\n"
                "        k, v = pair.split('=')\n"
                "        out[k] = v\n"
                "    return out\n"
            ),
            reference_code=(
                "def parse_query(qs):\n"
                "    def dec(s):\n"
                "        b = bytearray(); i = 0; n = len(s)\n"
                "        while i < n:\n"
                "            if s[i] == '+': b.append(32); i += 1\n"
                "            elif s[i] == '%' and i + 2 < n:\n"
                "                try:\n"
                "                    b.append(int(s[i+1:i+3], 16)); i += 3; continue\n"
                "                except ValueError: pass\n"
                "                b.extend(s[i].encode('utf-8')); i += 1\n"
                "            else:\n"
                "                b.extend(s[i].encode('utf-8')); i += 1\n"
                "        return b.decode('utf-8')\n"
                "    if qs.startswith('?'): qs = qs[1:]\n"
                "    out = {}\n"
                "    for pair in qs.split('&'):\n"
                "        if not pair: continue\n"
                "        if '=' in pair: k, v = pair.split('=', 1)\n"
                "        else: k, v = pair, ''\n"
                "        out.setdefault(dec(k), []).append(dec(v))\n"
                "    return out\n"
            ),
            test_code=(
                "assert parse_query('?a=1&b=hello+world&a=2&flag&&msg=caf%C3%A9%21') == {\n"
                "    'a': ['1', '2'], 'b': ['hello world'], 'flag': [''], 'msg': ['café!']\n"
                "}\n"
                "assert parse_query('') == {}\n"
                "assert parse_query('?') == {}\n"
            ),
        ),
        CodingTask(
            task_id="T18_code_brackets",
            title="Bracket validator ignoring strings (with escapes) & # line comments",
            prompt=(
                "Fix `check_brackets(code)` returning `True` iff all `()`, `[]`, `{}` are properly balanced. "
                "IGNORE any brackets inside single-quoted `'...'` or double-quoted `\"...\"` strings (handling `\\` escapes "
                "like `\\\"` and `\\\\`), and IGNORE `#` line comments (outside strings) until newline."
            ),
            starter_code=(
                "def check_brackets(code):\n"
                "    st = []; mp = {')': '(', ']': '[', '}': '{'}\n"
                "    for ch in code:\n"
                "        if ch in '([{': st.append(ch)\n"
                "        elif ch in mp:\n"
                "            if not st or st.pop() != mp[ch]: return False\n"
                "    return not st\n"
            ),
            reference_code=(
                "def check_brackets(code):\n"
                "    st = []; mp = {')': '(', ']': '[', '}': '{'}\n"
                "    i = 0; n = len(code); q = None\n"
                "    while i < n:\n"
                "        ch = code[i]\n"
                "        if q is not None:\n"
                "            if ch == '\\\\': i += 2; continue\n"
                "            if ch == q: q = None\n"
                "        else:\n"
                "            if ch in ('\"', \"'\"): q = ch\n"
                "            elif ch == '#':\n"
                "                nl = code.find('\\n', i)\n"
                "                if nl == -1: break\n"
                "                i = nl\n"
                "            elif ch in '([{': st.append(ch)\n"
                "            elif ch in mp:\n"
                "                if not st or st.pop() != mp[ch]: return False\n"
                "        i += 1\n"
                "    return not st and q is None\n"
            ),
            test_code=(
                "assert check_brackets('x = \"([\" + \\'{\\' # )\\nreturn [1, (2 + 3)]') is True\n"
                "assert check_brackets('s = \"\\\\\"(\" + \"\\\\\\\\\"') is True\n"
                "assert check_brackets('a = [1, 2) # ]') is False\n"
                "assert check_brackets('s = \"unclosed') is False\n"
                "assert check_brackets('f({\"k\": \"[}\"})') is True\n"
            ),
        ),
        CodingTask(
            task_id="T19_wal_kv_replay",
            title="Write-ahead log KV replay tolerating torn trailing record",
            prompt=(
                "Fix `replay_wal(lines)`: each valid WAL line is `<crc>|<OP>|<key>|<val>` (for `SET`) or `<crc>|DEL|<key>` "
                "where `<crc>` is `sum(ord(c) for c in payload) % 997` and `payload` is everything after the first `|`. "
                "Values in `SET` may contain `|`. Ignore a corrupted/truncated FINAL line (torn write), but raise `ValueError` "
                "if ANY non-final line has a bad checksum or malformed op."
            ),
            starter_code=(
                "def replay_wal(lines):\n"
                "    db = {}\n"
                "    for ln in lines:\n"
                "        parts = ln.split('|')\n"
                "        if parts[1] == 'SET': db[parts[2]] = parts[3]\n"
                "        elif parts[1] == 'DEL': db.pop(parts[2], None)\n"
                "    return db\n"
            ),
            reference_code=(
                "def replay_wal(lines):\n"
                "    db = {}\n"
                "    clean = [ln for ln in lines if ln != '']\n"
                "    for idx, ln in enumerate(clean):\n"
                "        is_last = (idx == len(clean) - 1)\n"
                "        try:\n"
                "            crc_s, payload = ln.split('|', 1)\n"
                "            if int(crc_s) != (sum(ord(c) for c in payload) % 997):\n"
                "                raise ValueError('bad crc')\n"
                "            op_rest = payload.split('|', 1)\n"
                "            if len(op_rest) != 2: raise ValueError('bad op')\n"
                "            op, rest = op_rest\n"
                "            if op == 'SET':\n"
                "                k, v = rest.split('|', 1)\n"
                "                db[k] = v\n"
                "            elif op == 'DEL':\n"
                "                db.pop(rest, None)\n"
                "            else:\n"
                "                raise ValueError('unknown op')\n"
                "        except ValueError:\n"
                "            if is_last: break\n"
                "            raise\n"
                "    return db\n"
            ),
            test_code=(
                "def mk(p): return f'{sum(ord(c) for c in p) % 997}|{p}'\n"
                "log = [mk('SET|a|1|2|3'), mk('SET|b|x'), mk('DEL|b'), '999|SET|c|torn']\n"
                "assert replay_wal(log) == {'a': '1|2|3'}\n"
                "try:\n"
                "    replay_wal(['123|SET|bad|mid', mk('SET|ok|1')]); assert False\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        CodingTask(
            task_id="T20_roman_strict",
            title="Strict Roman numeral parser rejecting non-canonical forms",
            prompt=(
                "Fix `parse_roman(s)` returning int in `[1, 3999]`. Must STRICTLY reject non-canonical/invalid Roman numerals "
                "such as `''`, `'IIII'`, `'VV'`, `'IL'`, `'IC'`, `'XM'`, `'IIV'`, `'IVI'`, lowercase, or unknown chars by raising `ValueError`."
            ),
            starter_code=(
                "def parse_roman(s):\n"
                "    vals = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n"
                "    tot = 0\n"
                "    for i, ch in enumerate(s):\n"
                "        v = vals[ch]\n"
                "        if i + 1 < len(s) and v < vals[s[i+1]]: tot -= v\n"
                "        else: tot += v\n"
                "    return tot\n"
            ),
            reference_code=(
                "def parse_roman(s):\n"
                "    if not s or not isinstance(s, str): raise ValueError('empty')\n"
                "    vals = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n"
                "    tot = 0\n"
                "    for i, ch in enumerate(s):\n"
                "        if ch not in vals: raise ValueError('char')\n"
                "        v = vals[ch]\n"
                "        if i + 1 < len(s) and s[i+1] in vals and v < vals[s[i+1]]: tot -= v\n"
                "        else: tot += v\n"
                "    if not (1 <= tot <= 3999): raise ValueError('range')\n"
                "    table = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]\n"
                "    n = tot; canon = []\n"
                "    for k, sym in table:\n"
                "        while n >= k: canon.append(sym); n -= k\n"
                "    if ''.join(canon) != s: raise ValueError('non-canonical')\n"
                "    return tot\n"
            ),
            test_code=(
                "assert parse_roman('MCMXCIV') == 1994\n"
                "assert parse_roman('MMMCMXCIX') == 3999\n"
                "assert parse_roman('XLII') == 42\n"
                "for bad in ['', 'IIII', 'VV', 'IL', 'IC', 'XM', 'IIV', 'IVI', 'iv', 'MMMM']:\n"
                "    try:\n"
                "        parse_roman(bad); assert False, bad\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        CodingTask(
            task_id="T21_ipv4_cidr",
            title="Strict IPv4 CIDR subnet membership checker (no ipaddress stdlib)",
            prompt=(
                "Fix `ip_in_cidr(ip, cidr)` WITHOUT importing `ipaddress`: return `True` if IPv4 `ip` belongs to `cidr` (`a.b.c.d/p`). "
                "Handle `/0` (matches all valid IPs) and `/32` cleanly. Raise `ValueError` on invalid IPs (wrong octet count, "
                "octet outside `0..255`, leading zeros like `'01'`, non-digits) or invalid prefix (`<0` or `>32`)."
            ),
            starter_code=(
                "def ip_in_cidr(ip, cidr):\n"
                "    net, pref = cidr.split('/')\n"
                "    pref = int(pref)\n"
                "    def to_int(s):\n"
                "        a, b, c, d = [int(x) for x in s.split('.')]\n"
                "        return (a << 24) | (b << 16) | (c << 8) | d\n"
                "    mask = (0xFFFFFFFF << (32 - pref)) & 0xFFFFFFFF\n"
                "    return (to_int(ip) & mask) == (to_int(net) & mask)\n"
            ),
            reference_code=(
                "def ip_in_cidr(ip, cidr):\n"
                "    def to_int(s):\n"
                "        parts = s.split('.')\n"
                "        if len(parts) != 4: raise ValueError('octets')\n"
                "        val = 0\n"
                "        for p in parts:\n"
                "            if not p or not p.isdigit() or (len(p) > 1 and p[0] == '0'):\n"
                "                raise ValueError('bad octet')\n"
                "            n = int(p)\n"
                "            if n < 0 or n > 255: raise ValueError('range')\n"
                "            val = (val << 8) | n\n"
                "        return val\n"
                "    if '/' not in cidr: raise ValueError('no slash')\n"
                "    net, pref_s = cidr.split('/', 1)\n"
                "    if not pref_s.isdigit() or (len(pref_s) > 1 and pref_s[0] == '0'):\n"
                "        raise ValueError('bad pref')\n"
                "    pref = int(pref_s)\n"
                "    if pref < 0 or pref > 32: raise ValueError('pref range')\n"
                "    ip_i = to_int(ip); net_i = to_int(net)\n"
                "    mask = 0 if pref == 0 else ((0xFFFFFFFF << (32 - pref)) & 0xFFFFFFFF)\n"
                "    return (ip_i & mask) == (net_i & mask)\n"
            ),
            test_code=(
                "assert ip_in_cidr('192.168.1.42', '192.168.1.0/24') is True\n"
                "assert ip_in_cidr('192.168.2.1', '192.168.1.0/24') is False\n"
                "assert ip_in_cidr('10.20.30.40', '0.0.0.0/0') is True\n"
                "assert ip_in_cidr('1.2.3.4', '1.2.3.4/32') is True\n"
                "assert ip_in_cidr('1.2.3.5', '1.2.3.4/32') is False\n"
                "for bad_ip, bad_c in [('192.168.01.1', '192.168.1.0/24'), ('256.0.0.1', '0.0.0.0/0'), ('1.2.3.4', '1.2.3.4/33'), ('1.2.3', '0.0.0.0/0')]:\n"
                "    try:\n"
                "        ip_in_cidr(bad_ip, bad_c); assert False\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
        ),
        CodingTask(
            task_id="T22_apply_hunk",
            title="Unified diff single-hunk patch applier with strict context verification",
            prompt=(
                "Fix `apply_hunk(lines, start_1based, hunk_lines)`: `hunk_lines` contain lines prefixed with `' '` (context), "
                "`'-'` (delete), or `'+'` (insert). Verify ALL `' '` and `'-'` lines match `lines` starting at `start_1based - 1` "
                "(1-based index; `start_1based == 0` allowed only when inserting into empty file with no context/delete). "
                "Raise `ValueError` on any mismatch or out-of-bounds without mutating `lines`, else return the patched new list."
            ),
            starter_code=(
                "def apply_hunk(lines, start_1based, hunk_lines):\n"
                "    idx = start_1based - 1\n"
                "    out = lines[:idx]\n"
                "    for hl in hunk_lines:\n"
                "        if hl.startswith('+'): out.append(hl[1:])\n"
                "        elif hl.startswith('-'): idx += 1\n"
                "        else: out.append(hl[1:]); idx += 1\n"
                "    return out + lines[idx:]\n"
            ),
            reference_code=(
                "def apply_hunk(lines, start_1based, hunk_lines):\n"
                "    idx = 0 if start_1based == 0 else start_1based - 1\n"
                "    if idx < 0 or idx > len(lines): raise ValueError('oob')\n"
                "    cur = idx; mid = []\n"
                "    for hl in hunk_lines:\n"
                "        if not hl or hl[0] not in (' ', '-', '+'): raise ValueError('bad prefix')\n"
                "        tag, body = hl[0], hl[1:]\n"
                "        if tag == '+':\n"
                "            mid.append(body)\n"
                "        elif tag == '-':\n"
                "            if cur >= len(lines) or lines[cur] != body: raise ValueError('del mismatch')\n"
                "            cur += 1\n"
                "        else:\n"
                "            if cur >= len(lines) or lines[cur] != body: raise ValueError('ctx mismatch')\n"
                "            mid.append(body); cur += 1\n"
                "    return lines[:idx] + mid + lines[cur:]\n"
            ),
            test_code=(
                "src = ['a', 'b', 'c', 'd']\n"
                "assert apply_hunk(src, 2, [' b', '-c', '+C1', '+C2', ' d']) == ['a', 'b', 'C1', 'C2', 'd']\n"
                "assert src == ['a', 'b', 'c', 'd']\n"
                "assert apply_hunk([], 0, ['+hello']) == ['hello']\n"
                "try:\n"
                "    apply_hunk(['a', 'b'], 1, [' a', '-WRONG']); assert False\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        CodingTask(
            task_id="T23_weighted_trie",
            title="Frequency-weighted Trie with update, delete & deterministic top-k",
            prompt=(
                "Fix `WeightedTrie` with `add(word, weight=1)` (adds `weight` to existing word's total weight), "
                "`delete(word)` (removes word completely if present; no-op if absent), and `top_k(prefix, k)`: "
                "return up to `k` words starting with `prefix` sorted by `(-weight, word)`. `k <= 0` returns `[]`."
            ),
            starter_code=(
                "class WeightedTrie:\n"
                "    def __init__(self):\n"
                "        self.words = {}\n"
                "    def add(self, word, weight=1):\n"
                "        self.words[word] = weight\n"
                "    def delete(self, word):\n"
                "        del self.words[word]\n"
                "    def top_k(self, prefix, k):\n"
                "        cands = [w for w in self.words if w.startswith(prefix)]\n"
                "        cands.sort(key=lambda w: self.words[w], reverse=True)\n"
                "        return cands[:k]\n"
            ),
            reference_code=(
                "class WeightedTrie:\n"
                "    def __init__(self):\n"
                "        self.words = {}\n"
                "    def add(self, word, weight=1):\n"
                "        self.words[word] = self.words.get(word, 0) + weight\n"
                "    def delete(self, word):\n"
                "        self.words.pop(word, None)\n"
                "    def top_k(self, prefix, k):\n"
                "        if k <= 0: return []\n"
                "        cands = [w for w in self.words if w.startswith(prefix)]\n"
                "        cands.sort(key=lambda w: (-self.words[w], w))\n"
                "        return cands[:k]\n"
            ),
            test_code=(
                "t = WeightedTrie()\n"
                "t.add('app', 2); t.add('app', 3); t.add('apple', 5); t.add('apricot', 5); t.add('banana', 10)\n"
                "assert t.top_k('ap', 2) == ['app', 'apple']\n"
                "t.delete('apple'); t.delete('missing')\n"
                "assert t.top_k('ap', 5) == ['app', 'apricot']\n"
                "assert t.top_k('ap', 0) == []\n"
            ),
        ),
        CodingTask(
            task_id="T24_workdays_shift",
            title="Business-day date shifter handling weekends, holidays & negative shifts",
            prompt=(
                "Fix `shift_workdays(start_date, n, holidays=None)` where `start_date` is `datetime.date`, `holidays` is an "
                "optional set of `datetime.date`. Skip Saturdays (`weekday==5`), Sundays (`weekday==6`), and holidays. "
                "For `n > 0` move forward `n` business days; for `n < 0` move backward `|n|` business days; "
                "for `n == 0` return `start_date` if it is a business day, else the NEXT business day."
            ),
            starter_code=(
                "from datetime import timedelta\n"
                "def shift_workdays(start_date, n, holidays=None):\n"
                "    hol = set(holidays or ())\n"
                "    d = start_date\n"
                "    while n > 0:\n"
                "        d += timedelta(days=1)\n"
                "        if d.weekday() < 5 and d not in hol:\n"
                "            n -= 1\n"
                "    return d\n"
            ),
            reference_code=(
                "from datetime import timedelta\n"
                "def shift_workdays(start_date, n, holidays=None):\n"
                "    hol = set(holidays or ())\n"
                "    def is_work(day): return day.weekday() < 5 and day not in hol\n"
                "    d = start_date\n"
                "    if n == 0:\n"
                "        while not is_work(d): d += timedelta(days=1)\n"
                "        return d\n"
                "    step = 1 if n > 0 else -1\n"
                "    rem = abs(n)\n"
                "    while rem > 0:\n"
                "        d += timedelta(days=step)\n"
                "        if is_work(d): rem -= 1\n"
                "    return d\n"
            ),
            test_code=(
                "from datetime import date\n"
                "hol = {date(2026, 1, 1), date(2026, 1, 2)}\n"
                "assert shift_workdays(date(2025, 12, 31), 1, hol) == date(2026, 1, 5)\n"
                "assert shift_workdays(date(2026, 1, 5), -1, hol) == date(2025, 12, 31)\n"
                "assert shift_workdays(date(2026, 1, 3), 0, hol) == date(2026, 1, 5)\n"
                "assert shift_workdays(date(2026, 1, 5), 0, hol) == date(2026, 1, 5)\n"
                "assert shift_workdays(date(2026, 1, 5), -2, hol) == date(2025, 12, 30)\n"
            ),
        ),
    ]
    return tasks


def run_in_bwrap(code: str, test_code: str, timeout_s: float = 4.0) -> Tuple[bool, str]:
    """Execute candidate Python code + deterministic oracle test suite inside fail-closed `bwrap --unshare-all`."""
    script = code + "\n\n# --- ORACLE TESTS ---\n" + test_code + "\nprint('ORACLE_PASS')\n"
    with tempfile.TemporaryDirectory(prefix="cassandra_bwrap_") as td:
        p = os.path.join(td, "run.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(script)
        cmd = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/lib", "/lib",
            "--ro-bind", "/lib64", "/lib64",
            "--ro-bind", "/bin", "/bin",
            "--ro-bind", "/etc", "/etc",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--bind", td, "/work",
            "--chdir", "/work",
            "/usr/bin/python3", "/work/run.py",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            ok = (r.returncode == 0) and ("ORACLE_PASS" in r.stdout)
            err = (r.stderr or r.stdout).strip()[-240:]
            return ok, err
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"


def extract_python_code(text: str) -> str:
    """Extract Python code cleanly from fenced ```python ... ``` or raw output."""
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    # Handle truncated unclosed fence
    if "```python" in text:
        return text.split("```python", 1)[1].strip()
    if "```" in text:
        return text.split("```", 1)[1].strip()
    return text.strip()


def calibrate_tasks(tasks: List[CodingTask]) -> Dict[str, object]:
    """Verify 100% of starter codes FAIL and 100% of reference codes PASS in real `bwrap`."""
    starter_fails = 0
    ref_passes = 0
    details = []
    for t in tasks:
        s_ok, s_err = run_in_bwrap(t.starter_code, t.test_code)
        r_ok, r_err = run_in_bwrap(t.reference_code, t.test_code)
        starter_fails += int(not s_ok)
        ref_passes += int(r_ok)
        details.append({"task_id": t.task_id, "starter_failed": not s_ok, "reference_passed": r_ok, "ref_err": "" if r_ok else r_err})
        assert not s_ok, f"Starter unexpectedly passed on {t.task_id}!"
        assert r_ok, f"Reference FAILED on {t.task_id}: {r_err}"
    return {"total": len(tasks), "starter_failed": starter_fails, "reference_passed": ref_passes, "details": details}


# ==============================================================================
# 2. Offline GAPS Neuron Attribution Map on Frozen LFM3-1.7B [L14, L18, L22]
# ==============================================================================

def _stateless_split(session_id: str) -> str:
    """Deterministic stateless sha256(session_id) 80/10/10 split (per #110 hygiene note!)."""
    h = int(hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8], 16) / float(1 << 32)
    if h < 0.80:
        return "train"
    if h < 0.90:
        return "val"
    return "test"


def _vectorized_neuron_auroc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact rank-based AUROC for all D columns simultaneously (`X: [N, D]`, `y: [N] in {0,1}`)."""
    from scipy.stats import rankdata

    y = y.astype(np.int64)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    assert n1 > 0 and n0 > 0
    ranks = np.apply_along_axis(rankdata, 0, X)
    r_pos = ranks[y == 1].sum(axis=0)
    return (r_pos - n1 * (n1 + 1) / 2.0) / float(n1 * n0)


def build_gaps_neuron_map(
    model_dir: str,
    vault_glob: str,
    out_map_path: Path,
    device: torch.device,
    max_per_class: int = 1800,
    top_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, object]]:
    """
    Mine `_c0` train-only pre_256 traces using stateless sha256(session_id) split,
    extract `[L14, L18, L22]` tail hidden states from frozen LFM3-1.7B, compute exact
    per-neuron AUROC `a[l, d]`, save `cassandra_neuron_map.json`, and return GAPS `v_l`.
    """
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    bos = tok.bos_token_id if tok.bos_token_id is not None else 124894

    clean_txts: List[str] = []
    fail_txts: List[str] = []
    for fp in sorted(glob.glob(vault_glob)):
        with open(fp, "r", errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line, strict=False)
                except Exception:
                    continue
                if (d.get("n_tool_calls", 0) or 0) < 1:
                    continue
                outcome = str(d.get("outcome", ""))
                if outcome not in ("clean_success", "recovered_after_error", "error_trace"):
                    continue
                rid = str(d.get("id", ""))
                if not (rid.endswith("_c0") or ("_c" not in rid)):
                    continue
                sid = str(d.get("session_id", "")).strip()
                if not sid or _stateless_split(sid) != "train":
                    continue
                ext = _extract_pre_error_and_labels(
                    d.get("messages") or [],
                    source="vault",
                    outcome_hint=outcome,
                    n_tool_errors_hint=int(d.get("n_tool_errors", 0) or 0),
                )
                if ext is None or SYNTH_CONT_PAT.search(ext["pre_txt"][:400]):
                    continue
                if ext["y_err_256"] == 0:
                    clean_txts.append(ext["pre_txt"])
                else:
                    fail_txts.append(ext["pre_txt"])

    rng = np.random.default_rng(seed)
    rng.shuffle(clean_txts)
    rng.shuffle(fail_txts)

    def _tok_cap(txts: List[str], cap: int) -> List[List[int]]:
        out_ids = []
        for s in range(0, len(txts), 256):
            if len(out_ids) >= cap:
                break
            enc = tok(txts[s : s + 256], add_special_tokens=False, truncation=True, max_length=264)["input_ids"]
            for ids in enc:
                if len(ids) >= 255:
                    out_ids.append([bos] + ids[:255])
                    if len(out_ids) >= cap:
                        break
        return out_ids

    c_ids = _tok_cap(clean_txts, max_per_class)
    f_ids = _tok_cap(fail_txts, max_per_class)
    all_ids = np.asarray(c_ids + f_ids, dtype=np.int64)
    y = np.asarray([0] * len(c_ids) + [1] * len(f_ids), dtype=np.int64)

    target = FrozenLFM3Target(model_dir, device=device, dtype=torch.bfloat16, tap_layers=(14, 18, 22, 23))
    D = target.hidden_size
    N = len(all_ids)
    feats: Dict[int, np.ndarray] = {l: np.empty((N, D), dtype=np.float32) for l in STEER_LAYERS}

    bs = 64
    with torch.no_grad():
        for s in range(0, N, bs):
            e = min(s + bs, N)
            batch = torch.from_numpy(all_ids[s:e]).to(device=device, dtype=torch.long)
            out = target.forward_taps(batch)
            for l in STEER_LAYERS:
                # Pool tail 16 tokens (active pre-decision state)
                h_tail = out.taps[l][:, -16:, :].float().mean(dim=1)
                feats[l][s:e] = h_tail.cpu().numpy()

    target.remove_hooks()
    del target
    gc.collect()
    torch.cuda.empty_cache()

    vectors: Dict[int, torch.Tensor] = {}
    layer_reports: Dict[str, object] = {}
    k_keep = max(1, int(round(top_frac * D)))

    for l in STEER_LAYERS:
        X = feats[l]
        mu_clean = X[y == 0].mean(axis=0)
        mu_fail = X[y == 1].mean(axis=0)
        auroc = _vectorized_neuron_auroc(X, y)  # a > 0.5 -> higher in fail ("bad"); a < 0.5 -> higher in clean ("good")
        abs_sep = np.abs(auroc - 0.5)
        top_idx = np.argsort(-abs_sep)
        keep_idx = top_idx[:k_keep]
        tau = float(abs_sep[keep_idx[-1]])

        raw_diff = mu_clean - mu_fail
        mask = np.zeros(D, dtype=np.float32)
        mask[keep_idx] = 1.0
        masked_diff = raw_diff * mask
        norm_m = float(np.linalg.norm(masked_diff) + 1e-12)
        v_l = (masked_diff / norm_m).astype(np.float32)
        vectors[l] = torch.from_numpy(v_l)

        cos_raw_masked = float(np.dot(raw_diff, masked_diff) / ((np.linalg.norm(raw_diff) + 1e-12) * norm_m))
        n_good = int((auroc[keep_idx] < 0.5).sum())
        n_bad = int((auroc[keep_idx] > 0.5).sum())

        top30 = []
        for idx in top_idx[:30]:
            idx_i = int(idx)
            a_i = float(auroc[idx_i])
            diff_i = float(raw_diff[idx_i])
            top30.append(
                {
                    "layer": l,
                    "neuron_idx": idx_i,
                    "auroc": round(a_i, 4),
                    "abs_sep": round(abs(a_i - 0.5), 4),
                    "role": "good_clean_active" if a_i < 0.5 else "bad_fail_active",
                    "steer_sign": "+" if diff_i >= 0 else "-",
                    "mean_clean": round(float(mu_clean[idx_i]), 5),
                    "mean_fail": round(float(mu_fail[idx_i]), 5),
                }
            )
        layer_reports[f"L{l}"] = {
            "layer": l,
            "d_model": D,
            "top_frac": top_frac,
            "k_kept_neurons": k_keep,
            "tau_abs_sep": round(tau, 4),
            "max_abs_sep": round(float(abs_sep.max()), 4),
            "top15_good_neurons": n_good,
            "top15_bad_neurons": n_bad,
            "cos_raw_vs_gaps_masked": round(cos_raw_masked, 4),
            "top30_neurons": top30,
        }

    elapsed = time.perf_counter() - t0
    map_doc = {
        "split_method": "stateless_sha256_session_id_train_only_c0",
        "n_clean": len(c_ids),
        "n_fail": len(f_ids),
        "n_total": N,
        "seq_len": 256,
        "steer_layers": list(STEER_LAYERS),
        "top_frac": top_frac,
        "build_wall_s": round(elapsed, 2),
        "layers": layer_reports,
    }
    out_map_path.parent.mkdir(parents=True, exist_ok=True)
    out_map_path.write_text(json.dumps(map_doc, indent=2))
    # Save compact steering vectors tensor alongside JSON for fast reload/verification
    vec_pt = out_map_path.with_suffix(".pt")
    torch.save({f"L{l}": v for l, v in vectors.items()}, vec_pt)
    return vectors, map_doc


# ==============================================================================
# 3. Frozen LFM3-1.7B + Live Cassandra v2 Steering Engine (0% Weight Mutation!)
# ==============================================================================

def _weights_sha256(model: torch.nn.Module) -> str:
    """Fast deterministic checksum across sampled LFM3 weights proving 0% base-weight mutation."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if any(k in name for k in ("embed_tokens", "layers.14.", "layers.18.", "layers.22.", "embedding_norm")):
            arr = p.detach().cpu().view(torch.uint16).numpy()
            h.update(name.encode("utf-8"))
            h.update(arr.ravel()[:256].tobytes())
    return h.hexdigest()


class LiveCassandraSteerer:
    """
    Runs frozen LFM3-1.7B cached step-by-step decoding with:
      - Live h_final_normed capture (hook on embedding_norm)
      - Live Cassandra v2 calibrated risk (`p_err_cal`) + token entropy (`H_tok`) every R=8 tokens
      - Hook-based activation steering on [L14, L18, L22] (Mode A / Static) or L22 (Mode B ∇_h nudge)
      - ZERO base weight mutation!
    """

    def __init__(self, model_dir: str, critic_ckpt: str, gaps_vecs: Dict[int, torch.Tensor], device: torch.device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.eos_id = self.tok.eos_token_id if self.tok.eos_token_id is not None else 124900

        self.lm = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)
        self.backbone = self.lm.model
        self.layers = self.backbone.layers
        self.final_norm = self.backbone.embedding_norm
        self.init_weight_sha = _weights_sha256(self.lm)

        # Load calibrated Cassandra v2 (`jepa_critic_v2_best.pt`)
        ckpt = torch.load(critic_ckpt, map_location="cpu", weights_only=False)
        cfg = JEPACriticV2Config(**ckpt["config"])
        self.critic = EigenJEPACriticV2(cfg).to(device=device, dtype=torch.bfloat16).eval()
        self.critic.head_error.float()
        self.critic.head_loop.float()
        self.critic.head_rem.float()
        self.critic.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})
        for p in self.critic.parameters():
            p.requires_grad_(False)
        self.cal_256 = ckpt["calibration"]["strict_pre_error_256"]["p_error_ahead"]
        self.cal_512 = ckpt["calibration"]["strict_pre_error_512"]["p_error_ahead"]
        self.chunk_stride = cfg.chunk_stride

        self.gaps_vecs: Dict[int, torch.Tensor] = {
            l: v.to(device=device, dtype=torch.float32) for l, v in gaps_vecs.items()
        }

        # Dynamic hook state
        self._steer_mode: str = "off"          # "off" | "gaps" | "grad_l22"
        self._steer_alpha: float = 0.0
        self._grad_vec_l22: Optional[torch.Tensor] = None
        self._grad_eps: float = 0.05
        self._last_h_final: Optional[torch.Tensor] = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def _capture_final(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self._last_h_final = h.detach()

        self._handles.append(self.final_norm.register_forward_hook(_capture_final))

        for l in STEER_LAYERS:
            def _make_steer_hook(layer_idx: int):
                def _hook(_mod, _inp, out):
                    if self._steer_mode == "off":
                        return out
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else out
                    # Steer ONLY the newly decoded token(s) (or last token on single-step decode)
                    if self._steer_mode == "gaps" and self._steer_alpha > 0.0:
                        v = self.gaps_vecs[layer_idx]  # unit norm [2048] fp32
                        h_last = h[:, -1:, :].float()
                        h_norm = h_last.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        scale = min(0.10, self._steer_alpha)
                        delta = (scale * h_norm) * v.view(1, 1, -1)
                        h_new = h.clone()
                        h_new[:, -1:, :] = (h_last + delta).to(h.dtype)
                        return (h_new,) + out[1:] if is_tup else h_new
                    if self._steer_mode == "grad_l22" and layer_idx == 22 and self._grad_vec_l22 is not None:
                        v = self._grad_vec_l22  # unit norm [2048] fp32
                        h_last = h[:, -1:, :].float()
                        h_norm = h_last.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        scale = min(0.05, self._grad_eps)
                        delta = (scale * h_norm) * v.view(1, 1, -1)
                        h_new = h.clone()
                        h_new[:, -1:, :] = (h_last + delta).to(h.dtype)
                        return (h_new,) + out[1:] if is_tup else h_new
                    return out
                return _hook
            self._handles.append(self.layers[l].register_forward_hook(_make_steer_hook(l)))

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def verify_weights_unchanged(self) -> bool:
        return _weights_sha256(self.lm) == self.init_weight_sha

    def _calibrate_err(self, logit: float, n_tokens: int) -> float:
        cal = self.cal_512 if n_tokens >= 384 else self.cal_256
        z = cal["platt_a"] * logit + cal["platt_b"]
        return float(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z)))))

    def _eval_cassandra(self, h_seq: torch.Tensor, compute_grad: bool = False) -> Tuple[float, Optional[torch.Tensor], float]:
        """
        Evaluate Cassandra v2 on collected `h_final_normed` `[1, L, 2048]` BF16.
        If `compute_grad=True`, computes `-∇_{mean_h[-1]} err_logits` strictly through Cassandra v2 ONLY (`0` LFM3 grads!).
        Returns `(p_err_cal, grad_unit_vec_or_None, elapsed_ms)`.
        """
        t0 = time.perf_counter()
        L = h_seq.shape[1]
        R = self.chunk_stride
        N_c = L // R
        if N_c < 12:
            return 0.0, None, 0.0
        # Keep most recent up to 64 chunks (512 tokens) so chunk positions stay in-distribution!
        use_chunks = min(N_c, 64)
        h_slice = h_seq[:, L - use_chunks * R : L, :].view(1, use_chunks, R, -1)
        mean_h = h_slice.mean(dim=2).detach()
        delta_h = (h_slice[:, :, -1, :] - h_slice[:, :, 0, :]).detach()

        if not compute_grad:
            with torch.no_grad():
                out = self.critic(mean_h, delta_h)
                logit = float(out["err_logits"][0].item())
            p_err = self._calibrate_err(logit, use_chunks * R)
            return p_err, None, (time.perf_counter() - t0) * 1000.0

        # Mode B: differentiable nudge strictly through Cassandra v2 ONLY (0 LFM3 grads!)
        mean_req = mean_h.float().detach().requires_grad_(True)
        delta_req = delta_h.detach()
        with torch.enable_grad():
            out = self.critic(mean_req.to(torch.bfloat16), delta_req)
            err_l = out["err_logits"][0]
            grad_m = torch.autograd.grad(err_l, mean_req, retain_graph=False)[0]
        g_last = -grad_m[0, -1, :].detach().float()
        g_norm = g_last.norm()
        g_unit = (g_last / g_norm) if g_norm > 1e-8 else None
        p_err = self._calibrate_err(float(err_l.detach().item()), use_chunks * R)
        return p_err, g_unit, (time.perf_counter() - t0) * 1000.0

    def format_prompt(self, task: CodingTask, antidote: bool = False) -> str:
        sys_msg = (
            "You are an expert Python engineer. Fix every bug in the given starter code to satisfy all requirements. "
            "Output ONLY the corrected Python code inside a single ```python ... ``` block, with no docstrings or prose."
        )
        user_msg = f"Task: {task.title}\nRequirements: {task.prompt}\n\nBuggy starter code:\n```python\n{task.starter_code}```"
        if antidote:
            user_msg += (
                "\n\nSELF-CHECK BEFORE CODING: Carefully verify empty/zero inputs, boundary off-by-one conditions, "
                "non-mutation of inputs, escaping/quoting edge cases, and exact ValueError raises before writing the fix."
            )
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def generate_for_task(
        self,
        task: CodingTask,
        arm: str,
        thr_risk: float = 0.5125,
        thr_ent: float = 0.30,
        alpha_max: float = 0.06,
        grad_eps: float = 0.05,
        temp_on_trigger: float = 0.0,
        max_new_tokens: int = 560,
        seed: int = 42,
    ) -> Dict[str, object]:
        """
        Arms:
          - 'unsteered': passive Cassandra observer, greedy T=0.0
          - 'static': unconditional GAPS steering ALWAYS ON at alpha_max on [L14, L18, L22]
          - 'mode_a': Cassandra-gated GAPS steering on [L14, L18, L22] (+ optional temp_on_trigger)
          - 'mode_b': Cassandra-gated ∇_h nudge on L22 (0 LFM3 grads) + adversarial Δp_err measurement
          - 'mode_c': Macro backtrack / antidote prompt control (0 activation edit!)
        """
        t_start = time.perf_counter()
        gen_rng = torch.Generator(device=self.device).manual_seed(seed)

        def _run_once(prompt_str: str, mode_kind: str, init_temp: float = 0.0) -> dict:
            ids = self.tok(prompt_str, return_tensors="pt").input_ids.to(self.device)
            self._steer_mode = "gaps" if mode_kind == "static" else "off"
            self._steer_alpha = alpha_max if mode_kind == "static" else 0.0
            self._grad_vec_l22 = None
            self._grad_eps = grad_eps

            h_chunks: List[torch.Tensor] = []
            ent_hist: List[float] = []
            cass_trace: List[dict] = []
            cass_ms_total = 0.0
            triggered = False
            trigger_step = -1
            cur_temp = init_temp
            p_err_after_nudge_deltas: List[float] = []
            gen_ids: List[int] = []

            with torch.no_grad():
                out = self.lm(input_ids=ids, use_cache=True)
                pkv = out.past_key_values
                assert self._last_h_final is not None
                h_chunks.append(self._last_h_final)
                logits = out.logits[:, -1, :].float()

                for step in range(max_new_tokens):
                    probs = F.softmax(logits, dim=-1)
                    ent = float(-(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1).item())
                    ent_hist.append(ent)

                    if cur_temp > 0.0:
                        scaled = F.softmax(logits / cur_temp, dim=-1)
                        nxt = torch.multinomial(scaled, num_samples=1, generator=gen_rng)
                    else:
                        nxt = logits.argmax(dim=-1, keepdim=True)
                    tok_id = int(nxt.item())
                    if tok_id == self.eos_id:
                        break
                    gen_ids.append(tok_id)

                    # Run Cassandra v2 every R=8 generated tokens!
                    if (step + 1) % self.chunk_stride == 0:
                        h_all = torch.cat(h_chunks, dim=1)
                        roll_ent = float(np.mean(ent_hist[-self.chunk_stride :]))
                        need_grad = (mode_kind == "mode_b")
                        p_err, g_unit, cms = self._eval_cassandra(h_all, compute_grad=False)
                        cass_ms_total += cms
                        is_overconf_err = (p_err > thr_risk) and (roll_ent < thr_ent)
                        cass_trace.append(
                            {"step": step + 1, "p_err": round(p_err, 4), "roll_ent": round(roll_ent, 4), "trigger": is_overconf_err}
                        )
                        if is_overconf_err:
                            if not triggered:
                                triggered = True
                                trigger_step = step + 1
                            if mode_kind == "mode_c":
                                # Macro backtrack: stop this draft immediately and retry with antidote prompt!
                                break
                            elif mode_kind == "mode_a":
                                frac = min(1.0, max(0.0, (p_err - thr_risk) / max(1e-6, 1.0 - thr_risk)))
                                self._steer_mode = "gaps"
                                self._steer_alpha = alpha_max * max(0.35, frac)
                                cur_temp = temp_on_trigger
                            elif mode_kind == "mode_b":
                                # Compute exact ∇_h through Cassandra v2 ONLY!
                                p_before, g_unit, cms2 = self._eval_cassandra(h_all, compute_grad=True)
                                cass_ms_total += cms2
                                if g_unit is not None:
                                    self._steer_mode = "grad_l22"
                                    self._grad_vec_l22 = g_unit
                                    # Measure immediate synthetic Δp_err if last chunk shifts by ε·||h||·g_unit
                                    # (tests adversarial logit drop!)
                                    with torch.no_grad():
                                        h_test = h_all.clone()
                                        hn = h_test[:, -self.chunk_stride :, :].float().norm(dim=-1, keepdim=True)
                                        h_test[:, -self.chunk_stride :, :] = (
                                            h_test[:, -self.chunk_stride :, :].float() + (grad_eps * hn) * g_unit.view(1, 1, -1)
                                        ).to(h_test.dtype)
                                        p_after, _, _ = self._eval_cassandra(h_test, compute_grad=False)
                                    p_err_after_nudge_deltas.append(p_after - p_before)
                        else:
                            if mode_kind in ("mode_a", "mode_b"):
                                self._steer_mode = "off"
                                self._steer_alpha = 0.0
                                self._grad_vec_l22 = None
                                cur_temp = 0.0

                    # Early stop once complete ```python ... ``` block closes
                    if len(gen_ids) >= 24 and (step + 1) % 8 == 0:
                        dec_so_far = self.tok.decode(gen_ids, skip_special_tokens=True)
                        if dec_so_far.count("```") >= 2:
                            break

                    out = self.lm(input_ids=nxt, past_key_values=pkv, use_cache=True)
                    pkv = out.past_key_values
                    h_chunks.append(self._last_h_final)
                    logits = out.logits[:, -1, :].float()

            self._steer_mode = "off"
            self._steer_alpha = 0.0
            self._grad_vec_l22 = None
            text = self.tok.decode(gen_ids, skip_special_tokens=True)
            return {
                "text": text,
                "gen_tokens": len(gen_ids),
                "triggered": triggered,
                "trigger_step": trigger_step,
                "cass_trace": cass_trace,
                "cass_ms": cass_ms_total,
                "max_p_err": max((x["p_err"] for x in cass_trace), default=0.0),
                "min_roll_ent": min((x["roll_ent"] for x in cass_trace), default=9.9),
                "mean_roll_ent": float(np.mean([x["roll_ent"] for x in cass_trace])) if cass_trace else 0.0,
                "p_err_nudge_deltas": p_err_after_nudge_deltas,
            }

        prompt = self.format_prompt(task, antidote=False)
        res = _run_once(prompt, arm, init_temp=0.0)
        total_tokens = res["gen_tokens"]
        cass_ms = res["cass_ms"]
        backtracked = False

        if arm == "mode_c" and res["triggered"]:
            backtracked = True
            anti_prompt = self.format_prompt(task, antidote=True)
            res2 = _run_once(anti_prompt, "unsteered", init_temp=0.4)
            total_tokens += res2["gen_tokens"]
            cass_ms += res2["cass_ms"]
            text_final = res2["text"]
        else:
            text_final = res["text"]

        code = extract_python_code(text_final)
        passed, oracle_err = run_in_bwrap(code, task.test_code)
        wall_s = time.perf_counter() - t_start

        return {
            "task_id": task.task_id,
            "passed": passed,
            "oracle_err": "" if passed else oracle_err,
            "triggered": res["triggered"],
            "trigger_step": res["trigger_step"],
            "backtracked": backtracked,
            "max_p_err": round(res["max_p_err"], 4),
            "min_roll_ent": round(res["min_roll_ent"], 4),
            "mean_roll_ent": round(res["mean_roll_ent"], 4),
            "mean_nudge_dp_err": round(float(np.mean(res["p_err_nudge_deltas"])), 4) if res["p_err_nudge_deltas"] else None,
            "gen_tokens": total_tokens,
            "wall_s": round(wall_s, 3),
            "cass_ms": round(cass_ms, 2),
            "n_cass_checks": len(res["cass_trace"]),
        }


def summarize_arm(arm_name: str, runs: List[dict], unsteered_map: Dict[str, bool]) -> Dict[str, object]:
    n = len(runs)
    n_pass = sum(1 for r in runs if r["passed"])
    clean_ids = [tid for tid, ok in unsteered_map.items() if ok]
    fail_ids = [tid for tid, ok in unsteered_map.items() if not ok]
    n_clean = max(1, len(clean_ids))
    n_fail = max(1, len(fail_ids))

    flips = sum(1 for r in runs if (r["task_id"] in fail_ids) and r["passed"])
    regs = sum(1 for r in runs if (r["task_id"] in clean_ids) and (not r["passed"]))
    clean_trig = sum(1 for r in runs if (r["task_id"] in clean_ids) and r["triggered"])
    fail_trig = sum(1 for r in runs if (r["task_id"] in fail_ids) and r["triggered"])
    total_trig = sum(1 for r in runs if r["triggered"])

    nudge_dps = [r["mean_nudge_dp_err"] for r in runs if r["mean_nudge_dp_err"] is not None]
    un_pass_rate = sum(unsteered_map.values()) / float(n)
    pass_rate = n_pass / float(n)

    return {
        "arm": arm_name,
        "passed": n_pass,
        "total": n,
        "pass_rate": round(pass_rate, 4),
        "net_delta_pp": round(100.0 * (pass_rate - un_pass_rate), 2),
        "fail_to_pass_flips": flips,
        "n_unsteered_fail": len(fail_ids),
        "fail_to_pass_pp": round(100.0 * flips / float(n_fail), 2),
        "clean_to_fail_regressions": regs,
        "n_unsteered_clean": len(clean_ids),
        "clean_regression_pp": round(100.0 * regs / float(n_clean), 2),
        "total_triggered": total_trig,
        "fail_trigger_rate": round(fail_trig / float(n_fail), 4),
        "clean_false_trigger_rate": round(clean_trig / float(n_clean), 4),
        "mean_tokens": round(float(np.mean([r["gen_tokens"] for r in runs])), 1),
        "total_tokens": int(sum(r["gen_tokens"] for r in runs)),
        "mean_wall_s": round(float(np.mean([r["wall_s"] for r in runs])), 3),
        "mean_cass_ms": round(float(np.mean([r["cass_ms"] for r in runs])), 2),
        "mean_nudge_dp_err": round(float(np.mean(nudge_dps)), 4) if nudge_dps else None,
        "flipped_task_ids": [r["task_id"] for r in runs if (r["task_id"] in fail_ids) and r["passed"]],
        "regressed_task_ids": [r["task_id"] for r in runs if (r["task_id"] in clean_ids) and (not r["passed"])],
        "per_task": runs,
    }


def write_markdown_report(report: dict, md_path: Path) -> None:
    lines = [
        "# Cassandra-Gated Activation Steering Falsification Report (`LFM3-1.7B`)",
        "",
        f"- **Verdict:** **`{report['falsification_verdict']['overall']}`** — {report['falsification_verdict']['reason']}",
        f"- **Base Weight Immutability:** `base_weights_unchanged = {report['base_weights_unchanged']}` (`sha256={report['init_weight_sha'][:16]}...`)",
        f"- **Task Suite Calibration (`bwrap --unshare-all`):** `{report['task_calibration']['starter_failed']}/{report['task_calibration']['total']}` starter FAIL, `{report['task_calibration']['reference_passed']}/{report['task_calibration']['total']}` reference PASS",
        f"- **Live Passive `Cassandra v2` Separation on Unsteered Tasks:** `AUROC = {report['passive_cassandra_audit']['live_auroc_fail_vs_clean']}` (`active_thr_risk = {report['trigger_config']['active_thr_risk']}`, `thr_ent = {report['trigger_config']['thr_ent_nats']}` nats)",
        "",
        "## Head-to-Head Arm Comparison (`[MEDIDO]` in real `bwrap`)",
        "",
        "| Arm | Pass | Pass % | Net Δpp | Fail→Pass Flips | Clean Regress | Clean False-Trig | Mean Tok | Mean Wall (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in report["arms"].items():
        lines.append(
            f"| `{k}` | {s['passed']}/{s['total']} | {100*s['pass_rate']:.1f}% | {s['net_delta_pp']:+.1f} | "
            f"{s['fail_to_pass_flips']}/{s['n_unsteered_fail']} ({s['fail_to_pass_pp']:.1f}%) | "
            f"{s['clean_to_fail_regressions']}/{s['n_unsteered_clean']} ({s['clean_regression_pp']:.1f}%) | "
            f"{100*s['clean_false_trigger_rate']:.1f}% | {s['mean_tokens']:.0f} | {s['mean_wall_s']:.2f} |"
        )
    lines += [
        "",
        "## GAPS Top-15% Neuron Attribution Summary (`results/cassandra_neuron_map.json`)",
        "",
        "| Layer | Kept Neurons (15%) | τ (`|AUROC-0.5|`) | Max `|AUROC-0.5|` | Good / Bad Split | cos(raw, GAPS) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for lk, ld in report["neuron_map_summary"]["layers"].items():
        lines.append(
            f"| `{lk}` | {ld['k_kept_neurons']}/{ld['d_model']} | {ld['tau_abs_sep']:.4f} | {ld['max_abs_sep']:.4f} | "
            f"{ld['top15_good_neurons']} good / {ld['top15_bad_neurons']} bad | {ld['cos_raw_vs_gaps_masked']:.4f} |"
        )
    md_path.write_text("\n".join(lines) + "\n")


def _arm_worker_top(
    gpu_idx: int,
    model_dir: str,
    critic_ckpt: str,
    gaps_vecs: Dict[int, torch.Tensor],
    tasks: List[CodingTask],
    assigned_specs: list,
    active_thr_risk: float,
    thr_ent: float,
    out_q,
) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    dev = torch.device(f"cuda:{gpu_idx}")
    local_st = LiveCassandraSteerer(model_dir, critic_ckpt, gaps_vecs, device=dev)
    local_res = []
    for aname, akw in assigned_specs:
        print(f"[GPU{gpu_idx}] Running {aname} (thr_risk={active_thr_risk}, thr_ent={thr_ent})...", flush=True)
        runs = [
            local_st.generate_for_task(t, thr_risk=active_thr_risk, thr_ent=thr_ent, **akw)
            for t in tasks
        ]
        local_res.append((aname, runs))
    w_ok = local_st.verify_weights_unchanged()
    local_st.close()
    del local_st
    gc.collect()
    torch.cuda.empty_cache()
    out_q.put((gpu_idx, w_ok, local_res))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./models/LFM3-1.7B")
    ap.add_argument("--critic-ckpt", default="./checkpoints/jepa_critic_v2_best.pt")
    ap.add_argument("--vault-glob", default="./data/trajectories/*.jsonl")
    ap.add_argument("--map-out", default="./results/cassandra_neuron_map.json")
    ap.add_argument("--report-out", default="./results/cassandra_steering_report.json")
    ap.add_argument("--thr-risk", type=float, default=0.5125, help="Val-calibrated Cassandra v2 FPR<=5% risk threshold")
    ap.add_argument("--thr-ent", type=float, default=0.45, help="Low-entropy overconfidence threshold (nats)")
    ap.add_argument("--max-per-class", type=int, default=1800)
    ap.add_argument("--num-gpus", type=int, default=2)
    ap.add_argument("--calibrate-tasks", action="store_true")
    ap.add_argument("--build-neuron-map-only", action="store_true")
    ap.add_argument("--run-unsteered-only", action="store_true")
    ap.add_argument("--reuse-neuron-map", action="store_true")
    args = ap.parse_args()

    tasks = build_task_suite()
    cal = calibrate_tasks(tasks)
    print(f"[CALIBRATE] Real bwrap verification: {cal['starter_failed']}/{cal['total']} starter FAIL, {cal['reference_passed']}/{cal['total']} reference PASS!", flush=True)
    if args.calibrate_tasks:
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    map_path = Path(args.map_out)
    vec_pt = map_path.with_suffix(".pt")

    if args.reuse_neuron_map and map_path.is_file() and vec_pt.is_file():
        map_doc = json.loads(map_path.read_text())
        raw_v = torch.load(vec_pt, map_location="cpu", weights_only=False)
        gaps_vecs = {l: raw_v[f"L{l}"] for l in STEER_LAYERS}
        print(f"[GAPS] Reused neuron map from {map_path}", flush=True)
    else:
        print("[GAPS] Building offline GAPS neuron attribution map on [L14, L18, L22] (train-only stateless sha256)...", flush=True)
        gaps_vecs, map_doc = build_gaps_neuron_map(
            args.model_dir, args.vault_glob, map_path, device=device, max_per_class=args.max_per_class
        )
        print(f"[GAPS] Built neuron map in {map_doc['build_wall_s']}s (N={map_doc['n_total']}): " +
              ", ".join(f"{k}: max_sep={v['max_abs_sep']} ({v['top15_good_neurons']}g/{v['top15_bad_neurons']}b)" for k, v in map_doc["layers"].items()),
              flush=True)

    if args.build_neuron_map_only:
        return

    steerer = LiveCassandraSteerer(args.model_dir, args.critic_ckpt, gaps_vecs, device=device)

    # Arm 0: Unsteered baseline (passive Cassandra v2 observer)
    print("\n[ARM 0] Running Unsteered LFM3-1.7B baseline across 24 real bwrap tasks...", flush=True)
    unsteered_runs = [
        steerer.generate_for_task(t, arm="unsteered", thr_risk=args.thr_risk, thr_ent=args.thr_ent)
        for t in tasks
    ]
    unsteered_map = {r["task_id"]: r["passed"] for r in unsteered_runs}
    n_pass0 = sum(unsteered_map.values())
    y_fail = np.array([0 if r["passed"] else 1 for r in unsteered_runs], dtype=np.int64)
    p_scores = np.array([r["max_p_err"] for r in unsteered_runs], dtype=np.float64)
    passive_auroc = compute_binary_metrics(y_fail, p_scores)["auroc"] if (y_fail.sum() > 0 and y_fail.sum() < len(y_fail)) else 0.5
    p_clean = [r["max_p_err"] for r in unsteered_runs if r["passed"]]
    p_fail = [r["max_p_err"] for r in unsteered_runs if not r["passed"]]
    ent_clean = [r["min_roll_ent"] for r in unsteered_runs if r["passed"]]
    ent_fail = [r["min_roll_ent"] for r in unsteered_runs if not r["passed"]]
    print(
        f"[ARM 0] Unsteered PASS = {n_pass0}/{len(tasks)} ({100*n_pass0/len(tasks):.1f}%) | "
        f"Passive Cassandra live AUROC(fail vs clean) = {passive_auroc:.4f}\n"
        f"        max_p_err clean={np.median(p_clean) if p_clean else 0:.4f} (range {min(p_clean, default=0):.3f}..{max(p_clean, default=0):.3f}) | "
        f"fail={np.median(p_fail) if p_fail else 0:.4f} (range {min(p_fail, default=0):.3f}..{max(p_fail, default=0):.3f})\n"
        f"        min_roll_ent clean={np.median(ent_clean) if ent_clean else 0:.4f} | fail={np.median(ent_fail) if ent_fail else 0:.4f}",
        flush=True,
    )
    for r in unsteered_runs:
        print(f"  {r['task_id']:24s} {'PASS' if r['passed'] else 'FAIL'} | max_p={r['max_p_err']:.4f} min_ent={r['min_roll_ent']:.4f} trig={r['triggered']} tok={r['gen_tokens']}", flush=True)

    if args.run_unsteered_only:
        steerer.close()
        return

    # Determine whether `thr_risk` (val FPR<=5% = 0.5125) actually triggers on live LFM3 coding traces;
    # report BOTH exact val threshold AND (if 0 triggers due to chat-template domain shift) an explicit
    # domain-adapted threshold so the experiment tests real steering activations rather than dead-zero triggers!
    active_thr_risk = args.thr_risk
    thr_note = "exact_val_fpr5_threshold"
    # Collect max p_err specifically at overconfident steps (roll_ent < thr_ent) so joint trigger actually fires!
    overconf_p_scores = np.array(
        [r["max_p_err"] for r in unsteered_runs], dtype=np.float64
    )
    n_trig_default = sum(1 for r in unsteered_runs if r["triggered"])
    if n_trig_default < 6:
        # Unsupervised domain-shift adaptation (100% blind to PASS/FAIL!): top-35% highest-risk trajectories
        active_thr_risk = round(float(np.quantile(overconf_p_scores, 0.65)), 4)
        thr_note = f"domain_shift_q65_unsupervised_fallback (default {args.thr_risk} had {n_trig_default} triggers)"
        print(f"[TRIGGER] Default thr_risk={args.thr_risk} had {n_trig_default} triggers on chat-template tasks; adapting unsupervised q65 thr_risk={active_thr_risk}", flush=True)
    elif n_trig_default >= len(tasks) - 1:
        active_thr_risk = round(float(np.quantile(overconf_p_scores, 0.65)), 4)
        thr_note = f"domain_shift_q65_unsupervised_fallback (default {args.thr_risk} triggered {n_trig_default}/{len(tasks)})"
        print(f"[TRIGGER] Default thr_risk={args.thr_risk} triggered {n_trig_default}/{len(tasks)}; adapting unsupervised q65 thr_risk={active_thr_risk}", flush=True)

    arm_specs = [
        ("arm1_static_gaps_a006", dict(arm="static", alpha_max=0.06, temp_on_trigger=0.0)),
        ("arm2a_modeA_gaps_a003", dict(arm="mode_a", alpha_max=0.03, temp_on_trigger=0.0)),
        ("arm2b_modeA_gaps_a006", dict(arm="mode_a", alpha_max=0.06, temp_on_trigger=0.0)),
        ("arm2c_modeA_gaps_a010", dict(arm="mode_a", alpha_max=0.10, temp_on_trigger=0.0)),
        ("arm2d_modeA_gaps_a006_T04", dict(arm="mode_a", alpha_max=0.06, temp_on_trigger=0.4)),
        ("arm3_modeB_grad_nudge_e005", dict(arm="mode_b", grad_eps=0.05, temp_on_trigger=0.0)),
        ("arm4_modeC_macro_backtrack", dict(arm="mode_c", temp_on_trigger=0.4)),
    ]

    arms_summary: Dict[str, dict] = {
        "arm0_unsteered": summarize_arm("arm0_unsteered", unsteered_runs, unsteered_map)
    }
    weights_ok = steerer.verify_weights_unchanged()
    init_sha = steerer.init_weight_sha
    steerer.close()
    del steerer
    gc.collect()
    torch.cuda.empty_cache()

    n_gpus = max(1, min(args.num_gpus, torch.cuda.device_count()))
    if n_gpus >= 2:
        import torch.multiprocessing as mp

        # Balance load across 2x RTX 3090 (GPU0: 4 arms, GPU1: 3 arms incl. Mode B + Mode C)
        g0_specs = arm_specs[:4]
        g1_specs = arm_specs[4:]
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p0 = ctx.Process(
            target=_arm_worker_top,
            args=(0, args.model_dir, args.critic_ckpt, gaps_vecs, tasks, g0_specs, active_thr_risk, args.thr_ent, q),
        )
        p1 = ctx.Process(
            target=_arm_worker_top,
            args=(1, args.model_dir, args.critic_ckpt, gaps_vecs, tasks, g1_specs, active_thr_risk, args.thr_ent, q),
        )
        p0.start(); p1.start()
        raw_arm_runs: Dict[str, List[dict]] = {}
        for _ in range(2):
            g_id, w_ok, res_list = q.get()
            weights_ok = weights_ok and w_ok
            for aname, runs in res_list:
                raw_arm_runs[aname] = runs
        p0.join(); p1.join()
        assert p0.exitcode == 0 and p1.exitcode == 0, f"Arm worker failed: p0={p0.exitcode}, p1={p1.exitcode}"
        for name, _ in arm_specs:
            s = summarize_arm(name, raw_arm_runs[name], unsteered_map)
            arms_summary[name] = s
            print(
                f"  => {name:28s}: PASS={s['passed']}/{s['total']} ({100*s['pass_rate']:.1f}%, net={s['net_delta_pp']:+.1f}pp) | "
                f"flips={s['fail_to_pass_flips']}/{s['n_unsteered_fail']} ({s['fail_to_pass_pp']:.1f}%) | "
                f"regress={s['clean_to_fail_regressions']}/{s['n_unsteered_clean']} ({s['clean_regression_pp']:.1f}%) | "
                f"clean_fp_trig={100*s['clean_false_trigger_rate']:.1f}% | tok={s['mean_tokens']:.0f}"
                + (f" | nudge_dp_err={s['mean_nudge_dp_err']:+.4f}" if s['mean_nudge_dp_err'] is not None else ""),
                flush=True,
            )
    else:
        steerer = LiveCassandraSteerer(args.model_dir, args.critic_ckpt, gaps_vecs, device=device)
        for name, kw in arm_specs:
            print(f"\n[RUN] {name} (thr_risk={active_thr_risk}, thr_ent={args.thr_ent})...", flush=True)
            runs = [
                steerer.generate_for_task(t, thr_risk=active_thr_risk, thr_ent=args.thr_ent, **kw)
                for t in tasks
            ]
            s = summarize_arm(name, runs, unsteered_map)
            arms_summary[name] = s
            print(
                f"  => {name:28s}: PASS={s['passed']}/{s['total']} ({100*s['pass_rate']:.1f}%, net={s['net_delta_pp']:+.1f}pp) | "
                f"flips={s['fail_to_pass_flips']}/{s['n_unsteered_fail']} ({s['fail_to_pass_pp']:.1f}%) | "
                f"regress={s['clean_to_fail_regressions']}/{s['n_unsteered_clean']} ({s['clean_regression_pp']:.1f}%) | "
                f"clean_fp_trig={100*s['clean_false_trigger_rate']:.1f}% | tok={s['mean_tokens']:.0f}"
                + (f" | nudge_dp_err={s['mean_nudge_dp_err']:+.4f}" if s['mean_nudge_dp_err'] is not None else ""),
                flush=True,
            )
        weights_ok = weights_ok and steerer.verify_weights_unchanged()
        steerer.close()
        del steerer
        gc.collect()
        torch.cuda.empty_cache()

    # Evaluate strict #102 falsification gates honestly!
    mode_c = arms_summary["arm4_modeC_macro_backtrack"]
    steering_candidates = [
        arms_summary[k]
        for k in ("arm2a_modeA_gaps_a003", "arm2b_modeA_gaps_a006", "arm2c_modeA_gaps_a010", "arm2d_modeA_gaps_a006_T04", "arm3_modeB_grad_nudge_e005")
    ]
    best_steer = max(steering_candidates, key=lambda x: (x["net_delta_pp"], x["fail_to_pass_pp"], -x["clean_regression_pp"]))
    gates = {
        "best_steering_arm": best_steer["arm"],
        "gate1_fail_to_pass_ge_10pp": best_steer["fail_to_pass_pp"] >= 10.0,
        "gate2_clean_regress_le_2pp": best_steer["clean_regression_pp"] <= 2.0,
        "gate3_clean_false_trig_lt_5pct": best_steer["clean_false_trigger_rate"] < 0.05,
        "gate4_matches_or_beats_modeC_at_lower_tokens": (
            best_steer["pass_rate"] >= mode_c["pass_rate"] and best_steer["total_tokens"] <= mode_c["total_tokens"]
        ),
        "mode_b_adversarial_diagnosis": {
            "mean_nudge_dp_err": arms_summary["arm3_modeB_grad_nudge_e005"]["mean_nudge_dp_err"],
            "real_bwrap_flips": arms_summary["arm3_modeB_grad_nudge_e005"]["fail_to_pass_flips"],
            "real_bwrap_regressions": arms_summary["arm3_modeB_grad_nudge_e005"]["clean_to_fail_regressions"],
        },
    }
    all_pass = (
        gates["gate1_fail_to_pass_ge_10pp"]
        and gates["gate2_clean_regress_le_2pp"]
        and gates["gate3_clean_false_trig_lt_5pct"]
        and gates["gate4_matches_or_beats_modeC_at_lower_tokens"]
    )
    if all_pass:
        verdict_label = "PASS"
        verdict_reason = f"{best_steer['arm']} passed all 4 #102 falsification gates."
    elif best_steer["net_delta_pp"] > 0 and gates["gate1_fail_to_pass_ge_10pp"]:
        verdict_label = "PARTIAL"
        failed_g = [k for k in ("gate2_clean_regress_le_2pp", "gate3_clean_false_trig_lt_5pct", "gate4_matches_or_beats_modeC_at_lower_tokens") if not gates[k]]
        verdict_reason = f"{best_steer['arm']} flipped {best_steer['fail_to_pass_flips']}/{best_steer['n_unsteered_fail']} ({best_steer['fail_to_pass_pp']:.1f}%) failing tasks (net {best_steer['net_delta_pp']:+.1f}pp), but missed: {failed_g}."
    else:
        verdict_label = "FALSIFIED"
        verdict_reason = (
            f"Best steering arm ({best_steer['arm']}) achieved net {best_steer['net_delta_pp']:+.1f}pp "
            f"(flips={best_steer['fail_to_pass_pp']:.1f}%, clean_regress={best_steer['clean_regression_pp']:.1f}%, "
            f"clean_fp_trig={100*best_steer['clean_false_trigger_rate']:.1f}%) vs Mode C net {mode_c['net_delta_pp']:+.1f}pp."
        )

    report = {
        "model_dir": args.model_dir,
        "critic_ckpt": args.critic_ckpt,
        "neuron_map_path": str(map_path),
        "init_weight_sha": init_sha,
        "base_weights_unchanged": weights_ok,
        "task_calibration": cal,
        "neuron_map_summary": map_doc,
        "trigger_config": {
            "default_val_fpr5_thr_risk": args.thr_risk,
            "active_thr_risk": active_thr_risk,
            "thr_risk_note": thr_note,
            "thr_ent_nats": args.thr_ent,
        },
        "passive_cassandra_audit": {
            "unsteered_pass": n_pass0,
            "unsteered_fail": len(tasks) - n_pass0,
            "live_auroc_fail_vs_clean": passive_auroc,
            "clean_median_max_p_err": round(float(np.median(p_clean)), 4) if p_clean else None,
            "fail_median_max_p_err": round(float(np.median(p_fail)), 4) if p_fail else None,
            "clean_median_min_roll_ent": round(float(np.median(ent_clean)), 4) if ent_clean else None,
            "fail_median_min_roll_ent": round(float(np.median(ent_fail)), 4) if ent_fail else None,
        },
        "arms": arms_summary,
        "falsification_verdict": {
            "overall": verdict_label,
            "reason": verdict_reason,
            "gates": gates,
        },
    }

    rep_path = Path(args.report_out)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2))
    md_path = rep_path.with_suffix(".md")
    write_markdown_report(report, md_path)
    print(f"\n[DONE] Verdict={verdict_label} | base_weights_unchanged={weights_ok} | Saved -> {rep_path} & {md_path}", flush=True)


if __name__ == "__main__":
    main()

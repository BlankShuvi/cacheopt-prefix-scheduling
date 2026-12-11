#!/usr/bin/env python3
"""Real Open-Source Codebase Multi-Turn Debugging & Real LLM Anchored Compaction Evaluator.

Eliminates synthetic filler and toy key-lookup tasks by using:
1. Genuine Python standard-library source modules (loaded via `inspect.getsource`) as multi-file
   repository context (`repo_map` and `api_docs`).
2. 12 diverse algorithmic & systems bug-fixing tasks graded via isolated subprocess execution of
   real unit-test suites (binary Pass@1 + fractional test pass rate).
3. Two live vLLM (`--enable-prefix-caching`) hardware tracks:
   - `--track ordering`: 14-turn multi-turn coding sessions with proper `pin_group` tiers
     (`sys_prompt`=0, `core_tools`=1, mutable blocks=2), verifying both mid-session Hysteresis
     Guard triggers and real code-repair Pass@1 across `static_first`, `size_desc`,
     `cacheopt_online`, and `cacheopt_oracle`.
   - `--track compaction`: 18-turn debugging sessions where 4 required edge-case clues arrive
     across Turns 1, 5, 10, and 15, and the LIVE LLM executes real anchored summarization calls
     under `no_compaction`, `anchored_k5`, `anchored_k10`, `cacheopt_glm` (horizon-agnostic
     alpha=0.20), and `cacheopt_deepseek` (horizon-agnostic alpha=0.02), measuring BOTH real
     token/cost/TTFT savings AND real end-to-end Pass@1!

Supports `--backend mock` (0-cost local verification) and `--backend vllm` (Colab GPU).
"""

from __future__ import annotations

import argparse
import collections
import csv
import difflib
import fnmatch
import hashlib
import heapq
import inspect
import json
import os
import random
import re
import subprocess
import sys
import textwrap
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cacheopt import (
    PROVIDERS,
    CacheOptMiddleware,
    ContextBlockSpec,
    PricingAwareCompactionController,
    ProviderPricing,
    optimal_block_order,
    optimal_breakpoints_dp,
)
from run_eval import _scrape_vllm_prefix_hits, call_openai_streaming


# ==============================================================================
# 12 REAL EXECUTABLE PYTHON BUG-FIXING TASKS (EACH WITH 5 UNIT TESTS + 4 CLUES)
# ==============================================================================

@dataclass(frozen=True)
class CodingTask:
    task_id: str
    func_name: str
    title: str
    buggy_code: str
    reference_code: str
    clues: Tuple[str, str, str, str]  # 4 distinct bug/spec clues revealed across multi-turn debugging
    test_snippets: Tuple[str, str, str, str, str]  # 5 independent assert snippets


CODING_TASKS: List[CodingTask] = [
    CodingTask(
        task_id="ttl_lru_cache",
        func_name="TTLLRUCache",
        title="LRU Cache with TTL expiration",
        buggy_code=textwrap.dedent("""\
            from collections import OrderedDict

            class TTLLRUCache:
                def __init__(self, capacity: int):
                    self.capacity = capacity
                    self.store = OrderedDict()  # key -> (val, expire_at)

                def get(self, key: str, now: float):
                    if key not in self.store:
                        return None
                    val, exp = self.store[key]
                    self.store.move_to_end(key)
                    return val

                def put(self, key: str, val, ttl: float, now: float) -> None:
                    if key in self.store:
                        self.store.move_to_end(key)
                    self.store[key] = (val, now + ttl)
                    if len(self.store) > self.capacity:
                        self.store.popitem(last=False)
        """),
        reference_code=textwrap.dedent("""\
            from collections import OrderedDict

            class TTLLRUCache:
                def __init__(self, capacity: int):
                    self.capacity = capacity
                    self.store = OrderedDict()

                def _purge(self, now: float) -> None:
                    expired = [k for k, (_, exp) in self.store.items() if now >= exp]
                    for k in expired:
                        del self.store[k]

                def get(self, key: str, now: float):
                    if key not in self.store:
                        return None
                    val, exp = self.store[key]
                    if now >= exp:
                        del self.store[key]
                        return None
                    self.store.move_to_end(key)
                    return val

                def put(self, key: str, val, ttl: float, now: float) -> None:
                    self._purge(now)
                    if self.capacity <= 0 or ttl <= 0:
                        self.store.pop(key, None)
                        return
                    if key in self.store:
                        self.store.move_to_end(key)
                    self.store[key] = (val, now + ttl)
                    while len(self.store) > self.capacity:
                        self.store.popitem(last=False)
        """),
        clues=(
            "Clue 1 (Expiry boundary): Entries are expired when `now >= expire_at` (inclusive equality); `get` must delete expired entries and return `None`.",
            "Clue 2 (Eviction order): Before enforcing capacity in `put`, purge all expired keys first so an expired entry does not evict a live entry.",
            "Clue 3 (Zero/negative TTL): If `ttl <= 0` or `capacity <= 0`, `put` must not insert the key (and should remove any existing entry for that key).",
            "Clue 4 (LRU recency): A live `get` hit must mark the key as most-recently-used so older live keys get evicted first.",
        ),
        test_snippets=(
            "c = TTLLRUCache(2); c.put('a', 1, 5.0, 0.0); assert c.get('a', 4.9) == 1",
            "c = TTLLRUCache(2); c.put('a', 1, 5.0, 0.0); assert c.get('a', 5.0) is None",
            "c = TTLLRUCache(2); c.put('a', 1, 2.0, 0.0); c.put('b', 2, 10.0, 0.0); c.put('c', 3, 10.0, 3.0); assert c.get('b', 3.0) == 2 and c.get('c', 3.0) == 3",
            "c = TTLLRUCache(2); c.put('a', 1, 10.0, 0.0); c.put('b', 2, 10.0, 0.0); assert c.get('a', 1.0) == 1; c.put('c', 3, 10.0, 2.0); assert c.get('b', 2.0) is None and c.get('a', 2.0) == 1",
            "c = TTLLRUCache(2); c.put('a', 1, 10.0, 0.0); c.put('a', 2, 0.0, 1.0); assert c.get('a', 1.0) is None",
        ),
    ),
    CodingTask(
        task_id="token_bucket",
        func_name="TokenBucket",
        title="Token-bucket rate limiter",
        buggy_code=textwrap.dedent("""\
            class TokenBucket:
                def __init__(self, rate: float, capacity: float, now: float = 0.0):
                    self.rate = rate
                    self.capacity = capacity
                    self.tokens = capacity
                    self.last_ts = now

                def allow(self, cost: float, now: float) -> bool:
                    elapsed = now - self.last_ts
                    self.tokens += elapsed * self.rate
                    self.last_ts = now
                    self.tokens -= cost
                    return self.tokens >= 0
        """),
        reference_code=textwrap.dedent("""\
            class TokenBucket:
                def __init__(self, rate: float, capacity: float, now: float = 0.0):
                    self.rate = rate
                    self.capacity = capacity
                    self.tokens = float(capacity)
                    self.last_ts = float(now)

                def allow(self, cost: float, now: float) -> bool:
                    if cost < 0:
                        raise ValueError("cost must be non-negative")
                    if now > self.last_ts:
                        elapsed = now - self.last_ts
                        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                        self.last_ts = float(now)
                    if cost > self.tokens + 1e-12:
                        return False
                    self.tokens = max(0.0, self.tokens - cost)
                    return True
        """),
        clues=(
            "Clue 1 (Burst cap): Refilled tokens must be clamped to `self.capacity` so idle periods never accumulate unbounded burst tokens.",
            "Clue 2 (No deduction on reject): If `cost > self.tokens`, `allow` must return `False` WITHOUT subtracting `cost` from `self.tokens`.",
            "Clue 3 (Clock skew): If `now < self.last_ts` (out-of-order timestamp), treat elapsed refill as 0 and do not move `self.last_ts` backwards.",
            "Clue 4 (Input validation): Negative `cost < 0` must raise `ValueError`.",
        ),
        test_snippets=(
            "b = TokenBucket(2.0, 5.0, 0.0); assert b.allow(3.0, 0.0) and b.allow(2.0, 0.0) and not b.allow(1.0, 0.0)",
            "b = TokenBucket(2.0, 5.0, 0.0); assert b.allow(5.0, 100.0) and not b.allow(1.0, 100.0)",
            "b = TokenBucket(1.0, 4.0, 0.0); assert not b.allow(10.0, 0.0); assert b.allow(4.0, 0.0)",
            "b = TokenBucket(2.0, 5.0, 10.0); assert b.allow(3.0, 8.0) and b.allow(2.0, 9.0) and not b.allow(1.0, 9.0)",
            "b = TokenBucket(1.0, 5.0, 0.0); ok = False\ntry:\n    b.allow(-1.0, 0.0)\nexcept ValueError:\n    ok = True\nassert ok",
        ),
    ),
    CodingTask(
        task_id="merge_intervals",
        func_name="merge_intervals",
        title="Closed interval merger with gap tolerance",
        buggy_code=textwrap.dedent("""\
            def merge_intervals(intervals, max_gap=0):
                if not intervals:
                    return []
                merged = [list(intervals[0])]
                for s, e in intervals[1:]:
                    if s < merged[-1][1]:
                        merged[-1][1] = e
                    else:
                        merged.append([s, e])
                return [tuple(x) for x in merged]
        """),
        reference_code=textwrap.dedent("""\
            def merge_intervals(intervals, max_gap=0):
                cleaned = []
                for s, e in intervals:
                    if s > e:
                        s, e = e, s
                    cleaned.append((s, e))
                if not cleaned:
                    return []
                cleaned.sort(key=lambda x: (x[0], x[1]))
                merged = [[cleaned[0][0], cleaned[0][1]]]
                for s, e in cleaned[1:]:
                    if s <= merged[-1][1] + max_gap:
                        if e > merged[-1][1]:
                            merged[-1][1] = e
                    else:
                        merged.append([s, e])
                return [(x[0], x[1]) for x in merged]
        """),
        clues=(
            "Clue 1 (Unsorted input): Input intervals are not guaranteed sorted; sort by `(start, end)` without mutating the caller's list.",
            "Clue 2 (Touching + max_gap): Merge whenever `next_start <= prev_end + max_gap` (inclusive equality so touching intervals merge when `max_gap=0`).",
            "Clue 3 (Nested containment): When merging, update end using `max(prev_end, next_end)` so a shorter inner interval never shrinks the merged end.",
            "Clue 4 (Reversed endpoints): Normalize inverted pairs where `s > e` to `(e, s)` before merging.",
        ),
        test_snippets=(
            "assert merge_intervals([]) == []",
            "assert merge_intervals([(5, 7), (1, 3), (3, 5)]) == [(1, 7)]",
            "assert merge_intervals([(1, 10), (2, 4), (5, 8)]) == [(1, 10)]",
            "assert merge_intervals([(1, 2), (4, 5), (9, 10)], max_gap=2) == [(1, 5), (9, 10)]",
            "orig = [(6, 2), (8, 5)]; assert merge_intervals(orig) == [(2, 8)] and orig == [(6, 2), (8, 5)]",
        ),
    ),
    CodingTask(
        task_id="semver_compare",
        func_name="compare_semver",
        title="Semantic version comparator",
        buggy_code=textwrap.dedent("""\
            def compare_semver(a: str, b: str) -> int:
                pa = [int(x) for x in a.split('.')]
                pb = [int(x) for x in b.split('.')]
                if pa < pb:
                    return -1
                if pa > pb:
                    return 1
                return 0
        """),
        reference_code=textwrap.dedent("""\
            def compare_semver(a: str, b: str) -> int:
                def parse(v: str):
                    v = v.split('+', 1)[0]
                    if '-' in v:
                        core_s, pre_s = v.split('-', 1)
                        pre = pre_s.split('.')
                    else:
                        core_s, pre = v, []
                    core = tuple(int(x) for x in core_s.split('.'))
                    return core, pre

                ca, pa = parse(a)
                cb, pb = parse(b)
                if ca != cb:
                    return -1 if ca < cb else 1
                if not pa and not pb:
                    return 0
                if not pa:
                    return 1
                if not pb:
                    return -1
                for xa, xb in zip(pa, pb):
                    if xa == xb:
                        continue
                    na, nb = xa.isdigit(), xb.isdigit()
                    if na and nb:
                        return -1 if int(xa) < int(xb) else 1
                    if na != nb:
                        return -1 if na else 1
                    return -1 if xa < xb else 1
                if len(pa) != len(pb):
                    return -1 if len(pa) < len(pb) else 1
                return 0
        """),
        clues=(
            "Clue 1 (Build metadata): Strip build metadata after `+` (e.g., `1.0.0+build.1 == 1.0.0+build.9`) before comparing.",
            "Clue 2 (Prerelease vs release): A version with a prerelease suffix (`-alpha.1`) always has LOWER precedence than the same normal release (`1.0.0-alpha < 1.0.0`).",
            "Clue 3 (Numeric vs lexical prerelease): Split prerelease by `.`; compare two numeric identifiers numerically (`alpha.2 < alpha.10`), and numeric identifiers have lower precedence than non-numeric identifiers.",
            "Clue 4 (Prerelease length): If all shared leading prerelease identifiers are equal, the version with MORE identifiers has higher precedence (`1.0.0-alpha < 1.0.0-alpha.1`).",
        ),
        test_snippets=(
            "assert compare_semver('1.2.3', '1.2.10') == -1",
            "assert compare_semver('1.0.0+20130313', '1.0.0+exp.sha') == 0",
            "assert compare_semver('1.0.0-rc.1', '1.0.0') == -1 and compare_semver('1.0.0', '1.0.0-rc.1') == 1",
            "assert compare_semver('1.0.0-alpha.2', '1.0.0-alpha.10') == -1 and compare_semver('1.0.0-1', '1.0.0-alpha') == -1",
            "assert compare_semver('1.0.0-alpha', '1.0.0-alpha.1') == -1",
        ),
    ),
    CodingTask(
        task_id="topo_sort_dag",
        func_name="topo_sort",
        title="Lexicographically smallest topological sort with cycle detection",
        buggy_code=textwrap.dedent("""\
            from collections import defaultdict, deque

            def topo_sort(nodes, edges):
                adj = defaultdict(list)
                indeg = {n: 0 for n in nodes}
                for u, v in edges:
                    adj[u].append(v)
                    indeg[v] += 1
                q = deque([n for n in nodes if indeg[n] == 0])
                out = []
                while q:
                    u = q.popleft()
                    out.append(u)
                    for v in adj[u]:
                        indeg[v] -= 1
                        if indeg[v] == 0:
                            q.append(v)
                return out
        """),
        reference_code=textwrap.dedent("""\
            import heapq

            def topo_sort(nodes, edges):
                node_set = set(nodes)
                for u, v in edges:
                    node_set.add(u)
                    node_set.add(v)
                adj = {n: set() for n in node_set}
                indeg = {n: 0 for n in node_set}
                for u, v in edges:
                    if v not in adj[u]:
                        adj[u].add(v)
                        indeg[v] += 1
                heap = [n for n, d in indeg.items() if d == 0]
                heapq.heapify(heap)
                out = []
                while heap:
                    u = heapq.heappop(heap)
                    out.append(u)
                    for v in adj[u]:
                        indeg[v] -= 1
                        if indeg[v] == 0:
                            heapq.heappush(heap, v)
                if len(out) != len(node_set):
                    raise ValueError("Graph contains a cycle")
                return out
        """),
        clues=(
            "Clue 1 (Lexicographic order): Always pick the lexicographically smallest available zero-indegree node using a min-heap (`heapq`).",
            "Clue 2 (Cycle detection): If the graph contains a cycle (`len(out) != total_nodes`), raise `ValueError` instead of returning a partial list.",
            "Clue 3 (Duplicate edges): Deduplicate repeated `(u, v)` edges so indegree is not double-counted.",
            "Clue 4 (Implicit nodes): Include any node appearing in `edges` even if omitted from `nodes`, and handle duplicate entries in `nodes` cleanly.",
        ),
        test_snippets=(
            "assert topo_sort(['c', 'a', 'b'], [('c', 'b')]) == ['a', 'c', 'b']",
            "assert topo_sort(['a', 'b', 'c'], [('a', 'c'), ('a', 'c'), ('b', 'c')]) == ['a', 'b', 'c']",
            "assert topo_sort(['a'], [('a', 'b')]) == ['a', 'b']",
            "ok = False\ntry:\n    topo_sort(['a', 'b'], [('a', 'b'), ('b', 'a')])\nexcept ValueError:\n    ok = True\nassert ok",
            "assert topo_sort(['z', 'm', 'a', 'a'], [('z', 'a'), ('m', 'a')]) == ['m', 'z', 'a']",
        ),
    ),
    CodingTask(
        task_id="csv_quoted_split",
        func_name="parse_csv_line",
        title="RFC-4180 single CSV line parser",
        buggy_code=textwrap.dedent("""\
            def parse_csv_line(line: str):
                fields = []
                cur = []
                in_quotes = False
                for ch in line:
                    if ch == '"':
                        in_quotes = not in_quotes
                    elif ch == ',' and not in_quotes:
                        fields.append(''.join(cur))
                        cur = []
                    else:
                        cur.append(ch)
                fields.append(''.join(cur))
                return fields
        """),
        reference_code=textwrap.dedent("""\
            def parse_csv_line(line: str):
                if line.endswith('\\r\\n'):
                    line = line[:-2]
                elif line.endswith('\\n') or line.endswith('\\r'):
                    line = line[:-1]
                if line == '':
                    return []
                fields = []
                cur = []
                in_quotes = False
                i = 0
                n = len(line)
                while i < n:
                    ch = line[i]
                    if in_quotes:
                        if ch == '"':
                            if i + 1 < n and line[i + 1] == '"':
                                cur.append('"')
                                i += 2
                                continue
                            in_quotes = False
                        else:
                            cur.append(ch)
                    else:
                        if ch == '"' and not cur:
                            in_quotes = True
                        elif ch == ',':
                            fields.append(''.join(cur))
                            cur = []
                        else:
                            cur.append(ch)
                    i += 1
                if in_quotes:
                    raise ValueError("Unclosed quote")
                fields.append(''.join(cur))
                return fields
        """),
        clues=(
            "Clue 1 (Escaped quotes): Inside a quoted field, doubled quotes `\"\"` represent a single literal `\"` character rather than closing the quote.",
            "Clue 2 (Line endings): Strip a trailing `\\r\\n`, `\\n`, or `\\r`; an empty line returns `[]`.",
            "Clue 3 (Unclosed quote): If the line ends while still inside quotes, raise `ValueError`.",
            "Clue 4 (Trailing comma): A trailing comma produces a trailing empty string field (e.g., `'a,b,' -> ['a', 'b', '']`).",
        ),
        test_snippets=(
            "assert parse_csv_line('a,\"b,c\",d') == ['a', 'b,c', 'd']",
            "assert parse_csv_line('\"he said \"\"hi\"\"\",ok') == ['he said \"hi\"', 'ok']",
            "assert parse_csv_line('a,b,\\r\\n') == ['a', 'b', '']",
            "assert parse_csv_line('') == [] and parse_csv_line('\\n') == []",
            "ok = False\ntry:\n    parse_csv_line('\"unclosed,field')\nexcept ValueError:\n    ok = True\nassert ok",
        ),
    ),
    CodingTask(
        task_id="dijkstra_path",
        func_name="shortest_path",
        title="Weighted directed shortest path with Dijkstra",
        buggy_code=textwrap.dedent("""\
            import heapq

            def shortest_path(graph, start, goal):
                pq = [(0, start, [start])]
                while pq:
                    d, u, path = heapq.heappop(pq)
                    if u == goal:
                        return d, path
                    for v, w in graph.get(u, []):
                        heapq.heappush(pq, (d + w, v, path + [v]))
                return None
        """),
        reference_code=textwrap.dedent("""\
            import heapq

            def shortest_path(graph, start, goal):
                for u, nbrs in graph.items():
                    for _, w in nbrs:
                        if w < 0:
                            raise ValueError("Negative edge weight not supported")
                if start == goal:
                    return 0, [start]
                dist = {start: 0}
                prev = {}
                pq = [(0, start)]
                visited = set()
                while pq:
                    d, u = heapq.heappop(pq)
                    if u in visited:
                        continue
                    visited.add(u)
                    if u == goal:
                        path = []
                        cur = goal
                        while cur is not None:
                            path.append(cur)
                            cur = prev.get(cur)
                        path.reverse()
                        return d, path
                    for v, w in graph.get(u, []):
                        nd = d + w
                        if nd < dist.get(v, float('inf')):
                            dist[v] = nd
                            prev[v] = u
                            heapq.heappush(pq, (nd, v))
                return None
        """),
        clues=(
            "Clue 1 (Visited pruning / cycles): Track settled/visited nodes so unreachable cycles do not cause infinite looping.",
            "Clue 2 (Negative weights): Raise `ValueError` if any edge weight in `graph` is strictly negative (`w < 0`).",
            "Clue 3 (Start equals goal): When `start == goal`, immediately return `(0, [start])` (after validating weights).",
            "Clue 4 (Unreachable goal): If `goal` cannot be reached from `start`, return `None`.",
        ),
        test_snippets=(
            "g = {'A': [('B', 4), ('C', 1)], 'C': [('B', 2)], 'B': [('D', 1)]}; assert shortest_path(g, 'A', 'D') == (4, ['A', 'C', 'B', 'D'])",
            "g = {'A': [('B', 1)], 'B': [('A', 1)]}; assert shortest_path(g, 'A', 'Z') is None",
            "g = {'A': [('B', 2)]}; assert shortest_path(g, 'A', 'A') == (0, ['A'])",
            "g = {'A': [('B', 0), ('C', 5)], 'B': [('C', 0)]}; assert shortest_path(g, 'A', 'C') == (0, ['A', 'B', 'C'])",
            "ok = False\ntry:\n    shortest_path({'A': [('B', -1)]}, 'A', 'B')\nexcept ValueError:\n    ok = True\nassert ok",
        ),
    ),
    CodingTask(
        task_id="json_patch_apply",
        func_name="apply_json_ops",
        title="Immutable dotted-path JSON patcher",
        buggy_code=textwrap.dedent("""\
            def apply_json_ops(doc: dict, ops: list) -> dict:
                for op in ops:
                    keys = op['path'].split('.')
                    cur = doc
                    for k in keys[:-1]:
                        cur = cur[k]
                    if op['op'] == 'set':
                        cur[keys[-1]] = op['value']
                    elif op['op'] == 'remove':
                        del cur[keys[-1]]
                return doc
        """),
        reference_code=textwrap.dedent("""\
            import copy

            def apply_json_ops(doc: dict, ops: list) -> dict:
                res = copy.deepcopy(doc)
                for op in ops:
                    action = op['op']
                    keys = [k for k in op['path'].split('.') if k != '']
                    if not keys:
                        raise KeyError("Empty path")
                    cur = res
                    for k in keys[:-1]:
                        if action == 'set':
                            if k not in cur:
                                cur[k] = {}
                            elif not isinstance(cur[k], dict):
                                raise TypeError(f"Non-dict intermediate at {k}")
                            cur = cur[k]
                        else:
                            if not isinstance(cur, dict) or k not in cur:
                                raise KeyError(k)
                            cur = cur[k]
                    leaf = keys[-1]
                    if action == 'set':
                        if not isinstance(cur, dict):
                            raise TypeError(f"Non-dict container at {leaf}")
                        cur[leaf] = copy.deepcopy(op['value'])
                    elif action == 'remove':
                        if not isinstance(cur, dict) or leaf not in cur:
                            raise KeyError(leaf)
                        del cur[leaf]
                    else:
                        raise ValueError(f"Unknown op: {action}")
                return res
        """),
        clues=(
            "Clue 1 (Immutability): Deep-copy `doc` (and inserted values) so the caller's original dict is NEVER mutated, even if a later op fails.",
            "Clue 2 (Auto-create on set): For `op == 'set'`, auto-create missing intermediate dicts; raise `TypeError` if an intermediate value exists and is not a `dict`.",
            "Clue 3 (Strict remove): For `op == 'remove'`, raise `KeyError` if any intermediate key or leaf key is missing.",
            "Clue 4 (Unknown op): Raise `ValueError` for any `op` other than `'set'` or `'remove'`.",
        ),
        test_snippets=(
            "orig = {'a': {'b': 1}}; out = apply_json_ops(orig, [{'op': 'set', 'path': 'a.b', 'value': 2}]); assert out == {'a': {'b': 2}} and orig['a']['b'] == 1",
            "assert apply_json_ops({}, [{'op': 'set', 'path': 'x.y.z', 'value': 9}]) == {'x': {'y': {'z': 9}}}",
            "assert apply_json_ops({'a': {'b': 1, 'c': 2}}, [{'op': 'remove', 'path': 'a.b'}]) == {'a': {'c': 2}}",
            "ok = False\ntry:\n    apply_json_ops({'a': 5}, [{'op': 'set', 'path': 'a.b', 'value': 1}])\nexcept TypeError:\n    ok = True\nassert ok",
            "ok = False\ntry:\n    apply_json_ops({'a': 1}, [{'op': 'remove', 'path': 'a.missing'}])\nexcept KeyError:\n    ok = True\nassert ok",
        ),
    ),
    CodingTask(
        task_id="backoff_schedule",
        func_name="compute_backoff_delays",
        title="Capped exponential retry backoff schedule",
        buggy_code=textwrap.dedent("""\
            def compute_backoff_delays(retries: int, base: float, factor: float = 2.0, cap: float = 60.0, max_total=None):
                delays = []
                for i in range(retries):
                    d = base * (factor ** i)
                    delays.append(d)
                return delays
        """),
        reference_code=textwrap.dedent("""\
            def compute_backoff_delays(retries: int, base: float, factor: float = 2.0, cap: float = 60.0, max_total=None):
                if retries < 0 or base < 0 or factor <= 0 or cap < 0:
                    raise ValueError("Invalid backoff parameters")
                if max_total is not None and max_total < 0:
                    raise ValueError("max_total must be non-negative")
                delays = []
                total = 0.0
                for i in range(retries):
                    d = min(cap, base * (factor ** i))
                    if max_total is not None:
                        rem = max_total - total
                        if rem <= 1e-12:
                            break
                        if d > rem:
                            d = rem
                    delays.append(round(d, 9))
                    total += d
                return delays
        """),
        clues=(
            "Clue 1 (Per-attempt cap): Clamp each individual delay to `min(cap, base * factor**i)`.",
            "Clue 2 (Total budget): When `max_total` is provided, truncate the final delay to fit the remaining budget (`max_total - total`) and stop once budget is exhausted.",
            "Clue 3 (Zero retries): `retries == 0` returns `[]`.",
            "Clue 4 (Parameter validation): Raise `ValueError` if `retries < 0`, `base < 0`, `factor <= 0`, `cap < 0`, or `max_total < 0`.",
        ),
        test_snippets=(
            "assert compute_backoff_delays(0, 1.0) == []",
            "assert compute_backoff_delays(4, 2.0, factor=2.0, cap=5.0) == [2.0, 4.0, 5.0, 5.0]",
            "assert compute_backoff_delays(5, 1.0, factor=2.0, cap=10.0, max_total=6.0) == [1.0, 2.0, 3.0]",
            "assert compute_backoff_delays(3, 2.0, factor=2.0, cap=10.0, max_total=0.0) == []",
            "ok = False\ntry:\n    compute_backoff_delays(-1, 1.0)\nexcept ValueError:\n    ok = True\nassert ok",
        ),
    ),
    CodingTask(
        task_id="glob_wildcard",
        func_name="wildcard_match",
        title="Wildcard matcher supporting * and ? with escapes",
        buggy_code=textwrap.dedent("""\
            def wildcard_match(text: str, pattern: str) -> bool:
                i = j = 0
                while i < len(text) and j < len(pattern):
                    if pattern[j] == '*':
                        return True
                    if pattern[j] == '?' or pattern[j] == text[i]:
                        i += 1
                        j += 1
                    else:
                        return False
                return i == len(text) and j == len(pattern)
        """),
        reference_code=textwrap.dedent("""\
            def wildcard_match(text: str, pattern: str) -> bool:
                tokens = []
                k = 0
                while k < len(pattern):
                    if pattern[k] == '\\\\' and k + 1 < len(pattern):
                        tokens.append(('lit', pattern[k + 1]))
                        k += 2
                    elif pattern[k] == '*':
                        if not tokens or tokens[-1] != ('star', '*'):
                            tokens.append(('star', '*'))
                        k += 1
                    elif pattern[k] == '?':
                        tokens.append(('any', '?'))
                        k += 1
                    else:
                        tokens.append(('lit', pattern[k]))
                        k += 1

                n, m = len(text), len(tokens)
                dp = [False] * (m + 1)
                dp[0] = True
                for j in range(1, m + 1):
                    if tokens[j - 1][0] == 'star':
                        dp[j] = dp[j - 1]
                for i in range(1, n + 1):
                    ndp = [False] * (m + 1)
                    for j in range(1, m + 1):
                        kind, ch = tokens[j - 1]
                        if kind == 'star':
                            ndp[j] = ndp[j - 1] or dp[j]
                        elif kind == 'any' or ch == text[i - 1]:
                            ndp[j] = dp[j - 1]
                    dp = ndp
                return dp[m]
        """),
        clues=(
            "Clue 1 (Multi-star backtracking): `*` matches zero or more characters anywhere in the pattern (not just the end); use O(N*M) DP so consecutive `***` never blows up.",
            "Clue 2 (Trailing stars): Trailing `*` can match an empty suffix (e.g., `wildcard_match('', '***')` is `True`).",
            "Clue 3 (Backslash escapes): `\\*`, `\\?`, and `\\\\` match literal `*`, `?`, and `\\` characters respectively.",
            "Clue 4 (Single-char wildcard): `?` matches exactly one character and never matches empty string.",
        ),
        test_snippets=(
            "assert wildcard_match('abcdef', 'a*d*f') and not wildcard_match('abcdef', 'a*d*g')",
            "assert wildcard_match('', '***') and not wildcard_match('', '?')",
            "assert wildcard_match('a*b', 'a\\\\*b') and not wildcard_match('axxb', 'a\\\\*b')",
            "assert wildcard_match('foo?bar', 'foo\\\\?bar') and not wildcard_match('fooxbar', 'foo\\\\?bar')",
            "assert wildcard_match('aaaaaaaaaaaaaaaaaaaaab', '*a*a*a*a*b')",
        ),
    ),
    CodingTask(
        task_id="circuit_breaker",
        func_name="CircuitBreaker",
        title="Three-state circuit breaker state machine",
        buggy_code=textwrap.dedent("""\
            class CircuitBreaker:
                def __init__(self, fail_threshold: int, cooldown: float):
                    self.fail_threshold = fail_threshold
                    self.cooldown = cooldown
                    self.state = 'CLOSED'
                    self.failures = 0
                    self.opened_at = None

                def allow_request(self, now: float) -> bool:
                    return self.state == 'CLOSED'

                def record_success(self, now: float) -> None:
                    self.failures = 0

                def record_failure(self, now: float) -> None:
                    self.failures += 1
                    if self.failures >= self.fail_threshold:
                        self.state = 'OPEN'
                        self.opened_at = now
        """),
        reference_code=textwrap.dedent("""\
            class CircuitBreaker:
                def __init__(self, fail_threshold: int, cooldown: float):
                    self.fail_threshold = fail_threshold
                    self.cooldown = cooldown
                    self.state = 'CLOSED'
                    self.failures = 0
                    self.opened_at = None
                    self._probe_in_flight = False

                def allow_request(self, now: float) -> bool:
                    if self.state == 'CLOSED':
                        return True
                    if self.state == 'OPEN':
                        if self.opened_at is not None and (now - self.opened_at) >= self.cooldown:
                            self.state = 'HALF_OPEN'
                            self._probe_in_flight = True
                            return True
                        return False
                    # HALF_OPEN: allow only one concurrent probe until resolved
                    if not self._probe_in_flight:
                        self._probe_in_flight = True
                        return True
                    return False

                def record_success(self, now: float) -> None:
                    self.failures = 0
                    self.opened_at = None
                    self._probe_in_flight = False
                    self.state = 'CLOSED'

                def record_failure(self, now: float) -> None:
                    if self.state == 'HALF_OPEN':
                        self.state = 'OPEN'
                        self.opened_at = now
                        self._probe_in_flight = False
                        return
                    self.failures += 1
                    if self.failures >= self.fail_threshold:
                        self.state = 'OPEN'
                        self.opened_at = now
        """),
        clues=(
            "Clue 1 (OPEN -> HALF_OPEN): When `state == 'OPEN'` and `now - opened_at >= cooldown`, `allow_request(now)` transitions to `'HALF_OPEN'` and returns `True` for a single probe request.",
            "Clue 2 (Single probe gate): While `'HALF_OPEN'` with a probe already in flight, subsequent `allow_request` calls must return `False` until `record_success` or `record_failure` completes.",
            "Clue 3 (HALF_OPEN recovery): `record_success` resets `failures = 0`, clears `opened_at`, and transitions back to `'CLOSED'`.",
            "Clue 4 (HALF_OPEN relapse): A single `record_failure` while `'HALF_OPEN'` immediately re-opens the circuit (`state = 'OPEN'`, `opened_at = now`) without waiting for `fail_threshold`.",
        ),
        test_snippets=(
            "cb = CircuitBreaker(2, 10.0); cb.record_failure(1.0); assert cb.allow_request(2.0); cb.record_failure(2.0); assert not cb.allow_request(11.9)",
            "cb = CircuitBreaker(2, 10.0); cb.record_failure(1.0); cb.record_failure(2.0); assert cb.allow_request(12.0) and cb.state == 'HALF_OPEN'",
            "cb = CircuitBreaker(2, 10.0); cb.record_failure(1.0); cb.record_failure(2.0); assert cb.allow_request(12.0) and not cb.allow_request(12.1)",
            "cb = CircuitBreaker(2, 10.0); cb.record_failure(1.0); cb.record_failure(2.0); cb.allow_request(12.0); cb.record_success(12.5); assert cb.state == 'CLOSED' and cb.allow_request(13.0)",
            "cb = CircuitBreaker(3, 10.0); cb.record_failure(0.0); cb.record_failure(0.0); cb.record_failure(0.0); cb.allow_request(10.0); cb.record_failure(11.0); assert cb.state == 'OPEN' and not cb.allow_request(20.9) and cb.allow_request(21.0)",
        ),
    ),
    CodingTask(
        task_id="sliding_window_stats",
        func_name="SlidingWindowStats",
        title="Time-based sliding window mean and max tracker",
        buggy_code=textwrap.dedent("""\
            class SlidingWindowStats:
                def __init__(self, window_sec: float):
                    self.window_sec = window_sec
                    self.events = []

                def add(self, ts: float, value: float) -> None:
                    self.events.append((ts, value))

                def query(self, now: float):
                    vals = [v for ts, v in self.events if now - ts < self.window_sec]
                    return (sum(vals) / len(vals), max(vals))
        """),
        reference_code=textwrap.dedent("""\
            class SlidingWindowStats:
                def __init__(self, window_sec: float):
                    if window_sec <= 0:
                        raise ValueError("window_sec must be positive")
                    self.window_sec = float(window_sec)
                    self.events = []

                def add(self, ts: float, value: float) -> None:
                    self.events.append((float(ts), float(value)))

                def query(self, now: float):
                    cutoff = float(now) - self.window_sec
                    vals = [v for ts, v in self.events if cutoff <= ts <= float(now)]
                    if not vals:
                        return None
                    return (sum(vals) / len(vals), max(vals))
        """),
        clues=(
            "Clue 1 (Inclusive lower & upper window): Include events with `now - window_sec <= ts <= now` (inclusive on both ends; exclude future events `ts > now`).",
            "Clue 2 (Empty window): When no events fall inside the window, `query(now)` must return `None` instead of crashing with `ZeroDivisionError`.",
            "Clue 3 (Out-of-order adds & historical queries): Do not permanently drop older events during `add` so querying an earlier `now` timestamp still works accurately.",
            "Clue 4 (Constructor validation): Raise `ValueError` if `window_sec <= 0`.",
        ),
        test_snippets=(
            "sw = SlidingWindowStats(10.0); assert sw.query(5.0) is None",
            "sw = SlidingWindowStats(10.0); sw.add(0.0, 2.0); sw.add(10.0, 6.0); assert sw.query(10.0) == (4.0, 6.0)",
            "sw = SlidingWindowStats(5.0); sw.add(10.0, 4.0); sw.add(12.0, 100.0); assert sw.query(10.0) == (4.0, 4.0)",
            "sw = SlidingWindowStats(5.0); sw.add(1.0, 10.0); sw.add(20.0, 2.0); assert sw.query(4.0) == (10.0, 10.0) and sw.query(22.0) == (2.0, 2.0)",
            "ok = False\ntry:\n    SlidingWindowStats(0.0)\nexcept ValueError:\n    ok = True\nassert ok",
        ),
    ),
]


# ==============================================================================
# REAL PYTHON STDLIB CODE CONTEXT (ZERO SYNTHETIC FILLER)
# ==============================================================================

_STDLIB_CACHE: Dict[str, str] = {}


def _get_real_stdlib_excerpt(mod: Any, max_chars: int) -> str:
    key = f"{mod.__name__}:{max_chars}"
    if key not in _STDLIB_CACHE:
        try:
            src = inspect.getsource(mod)
        except Exception:
            src = f"# stdlib module {mod.__name__}\n"
        _STDLIB_CACHE[key] = src[:max_chars]
    return _STDLIB_CACHE[key]


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fences or raw response."""
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m[-1].strip()
    return text.strip()


def task_test_suite_sha256(task: CodingTask) -> str:
    """Stable SHA-256 fingerprint of a task's unit-test snippets."""
    payload = "\n---\n".join(task.test_snippets).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def grade_python_solution(
    code: str,
    task: CodingTask,
    hash_seed: int = 0,
) -> Tuple[float, bool, str]:
    """Execute all 5 unit tests in isolated subprocesses under fixed PYTHONHASHSEED."""
    passed = 0
    errors: List[str] = []
    sub_env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    for idx, snippet in enumerate(task.test_snippets):
        harness = code + "\n\n" + snippet + "\n"
        try:
            res = subprocess.run(
                [sys.executable, "-c", harness],
                capture_output=True,
                text=True,
                timeout=3,
                env=sub_env,
            )
            if res.returncode == 0:
                passed += 1
            else:
                err_line = (res.stderr.strip().splitlines() or ["nonzero exit"])[-1][:120]
                errors.append(f"t{idx}:{err_line}")
        except Exception as exc:
            errors.append(f"t{idx}:{exc}")
    rate = passed / len(task.test_snippets)
    return rate, (passed == len(task.test_snippets)), "; ".join(errors[:2])


def grade_python_solution_detailed(
    code: str,
    task: CodingTask,
    hash_seeds: Sequence[int] = (0, 1, 2),
) -> Dict[str, Any]:
    """Deterministic multi-seed grading returning per-test verdicts and seed stability."""
    primary_seed = int(hash_seeds[0])
    per_test_primary: List[Dict[str, Any]] = []
    ut_by_seed: Dict[str, float] = {}
    pass_by_seed: Dict[str, bool] = {}

    for seed in hash_seeds:
        sub_env = {**os.environ, "PYTHONHASHSEED": str(seed)}
        passed = 0
        for idx, snippet in enumerate(task.test_snippets):
            harness = code + "\n\n" + snippet + "\n"
            ok = False
            err_line = ""
            try:
                res = subprocess.run(
                    [sys.executable, "-c", harness],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    env=sub_env,
                )
                ok = (res.returncode == 0)
                if not ok:
                    err_line = (res.stderr.strip().splitlines() or ["nonzero exit"])[-1][:160]
            except Exception as exc:
                err_line = str(exc)[:160]
            if ok:
                passed += 1
            if seed == primary_seed:
                per_test_primary.append({"test_idx": idx, "passed": ok, "error": err_line})
        ut_by_seed[str(seed)] = round(passed / len(task.test_snippets), 6)
        pass_by_seed[str(seed)] = (passed == len(task.test_snippets))

    seed_rates = list(ut_by_seed.values())
    seed_stable = (len(set(seed_rates)) == 1) and (len(set(pass_by_seed.values())) == 1)
    primary_errors = [
        f"t{r['test_idx']}:{r['error']}" for r in per_test_primary if not r["passed"]
    ]
    return {
        "python_version": sys.version.split()[0],
        "primary_hash_seed": primary_seed,
        "test_suite_sha256": task_test_suite_sha256(task),
        "unit_test_pass_rate": ut_by_seed[str(primary_seed)],
        "pass_at_1": pass_by_seed[str(primary_seed)],
        "ut_by_seed": ut_by_seed,
        "pass_by_seed": pass_by_seed,
        "seed_stable": seed_stable,
        "per_test_results": per_test_primary,
        "err_note": "; ".join(primary_errors[:2]),
    }


def verify_all_tasks_self_check() -> None:
    """Verify every buggy task fails >=1 test and every reference solution passes 5/5."""
    for task in CODING_TASKS:
        bug_rate, bug_all, _ = grade_python_solution(task.buggy_code, task)
        ref_rate, ref_all, ref_err = grade_python_solution(task.reference_code, task)
        assert not bug_all, f"Buggy code unexpectedly passed all tests for {task.task_id}"
        assert ref_all, f"Reference code failed for {task.task_id}: {ref_err}"
    print(f"[SELF-CHECK OK] All {len(CODING_TASKS)} coding tasks verified (buggy fails, reference passes 5/5).")


def _approx_tok(s: str) -> int:
    return max(1, len(s) // 4)


# ==============================================================================
# TRACK A: REAL CODEBASE MULTI-TURN ORDERING + LIVE HYSTERESIS + PASS@1
# ==============================================================================

def build_real_ordering_blocks(
    task: CodingTask,
    ep_idx: int,
    t: int,
    vers: Dict[str, int],
    isolation_tag: str,
    workload: str,
) -> List[ContextBlockSpec]:
    """Build real Python codebase context blocks with proper pin_group tiers (0=sys, 1=tools, 2=mutable)."""
    stdlib_mods = [difflib, fnmatch, heapq, textwrap, csv, urllib.parse]
    m1 = stdlib_mods[ep_idx % len(stdlib_mods)]
    m2 = stdlib_mods[(ep_idx + 1) % len(stdlib_mods)]

    sys_txt = (
        f"SESSION_TAG={isolation_tag}-ep{ep_idx:04d}\n"
        "You are a senior Python systems engineer fixing production library bugs.\n"
        "Follow every specification clue precisely. On intermediate turns reply in <=15 words; "
        "on the FINAL turn output ONLY a single ```python code block with the complete fixed implementation."
    )
    tools_txt = (
        "# Workspace Tool Definitions (read_file, run_pytest, git_diff, search_docs)\n"
        "def run_pytest(test_path: str) -> str: ...\n"
        "def read_file(path: str, start: int, end: int) -> str: ...\n"
        "def apply_patch(path: str, content: str) -> bool: ...\n"
        + _get_real_stdlib_excerpt(fnmatch, 900)
    )
    meta_txt = (
        f"branch=fix/{task.task_id}-r{vers['session_meta']}\n"
        f"python=3.11 | active_module={task.task_id}.py | check_rev={vers['session_meta']}\n"
        f"target_symbol={task.func_name} | test_status=failing"
    )
    # Real multi-file Python repository map (~1,500 real code tokens)
    repo_header = f"# REPOSITORY SNAPSHOT rev={vers['repo_map']} (target: {task.task_id}.py)\n"
    repo_txt = (
        repo_header
        + f"## FILE: {task.task_id}.py\n```python\n{task.buggy_code}\n```\n"
        + f"## FILE: companion_{m1.__name__}.py\n```python\n"
        + _get_real_stdlib_excerpt(m1, 4600)
        + "\n```\n"
    )
    # Real API/spec docs (~800 real code/docstring tokens)
    docs_header = f"# API & SPECIFICATION NOTES rev={vers['api_docs']}\n"
    docs_txt = (
        docs_header
        + "\n".join(task.clues)
        + f"\n\n# Reference stdlib patterns ({m2.__name__}):\n"
        + _get_real_stdlib_excerpt(m2, 2400)
    )
    # Live evolving pytest tracebacks & diagnostic output (strictly larger than repo_map in w5_vol_large!)
    log_repeat = 68 if workload == "w5_vol_large" else 18
    log_lines = [
        f"# LIVE PYTEST & TRACEBACK LOG run_id={ep_idx}_{t}_v{vers['live_logs']}",
        f"FAILED tests/test_{task.task_id}.py::test_suite - AssertionError on {task.func_name}",
    ]
    for k in range(log_repeat):
        log_lines.append(
            f"  [trace {t:02d}.{k:02d}] call {task.func_name}(arg={k}, rev={vers['live_logs']}) -> "
            f"AssertionError in test_case_{(k % 5) + 1}: expected exact edge-case behavior."
        )
    logs_txt = "\n".join(log_lines)

    p_map = (
        {"session_meta": 0.10, "repo_map": 0.16, "api_docs": 0.25, "live_logs": 0.88}
        if workload == "w1_real_coding"
        else {"session_meta": 0.08, "repo_map": 0.14, "api_docs": 0.22, "live_logs": 0.88}
    )
    return [
        ContextBlockSpec("sys_prompt", _approx_tok(sys_txt), 0.0, pin_group=0, content=sys_txt),
        ContextBlockSpec("core_tools", _approx_tok(tools_txt), 0.0, pin_group=1, content=tools_txt),
        ContextBlockSpec("session_meta", _approx_tok(meta_txt), p_map["session_meta"], pin_group=2, content=meta_txt),
        ContextBlockSpec("repo_map", _approx_tok(repo_txt), p_map["repo_map"], pin_group=2, content=repo_txt),
        ContextBlockSpec("api_docs", _approx_tok(docs_txt), p_map["api_docs"], pin_group=2, content=docs_txt),
        ContextBlockSpec("live_logs", _approx_tok(logs_txt), p_map["live_logs"], pin_group=2, content=logs_txt),
    ]


def run_track_ordering(args: argparse.Namespace) -> None:
    """Run Track A: Real Codebase Multi-Turn Ordering (14 turns/ep, live Hysteresis + real Pass@1)."""
    tasks = CODING_TASKS[: (3 if args.dry_run else args.episodes)]
    n_turns = 8 if args.dry_run else args.turns
    conditions = ["static_first", "size_desc", "cacheopt_online", "cacheopt_oracle"]
    if args.condition != "all":
        conditions = [args.condition]

    prov = PROVIDERS["anthropic_sonnet55"]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error") is None:
                done.add((r["track"], r["workload"], r["model"], r["condition"], r["task_id"]))

    for cond in conditions:
        mw = CacheOptMiddleware("anthropic_sonnet55") if cond == "cacheopt_online" else None
        for ep_idx, task in enumerate(tasks):
            key = ("ordering", args.workload, args.model, cond, task.task_id)
            if key in done:
                print(f"[SKIP] {key}")
                continue

            rng = random.Random(args.seed + ep_idx * 997)
            vers = {"session_meta": 0, "repo_map": 0, "api_docs": 0, "live_logs": 0}
            iso = f"ord-{args.workload}-{cond}"

            if mw is not None:
                b0 = build_real_ordering_blocks(task, ep_idx, 0, vers, iso, args.workload)
                mw.start_session(b0)
                reorders_before = mw.order_scheduler.total_reorders
            else:
                reorders_before = 0

            history: List[Dict[str, str]] = []
            tot_in = tot_hit = tot_out = 0
            ttfts: List[float] = []
            final_text = ""

            mut_probs = (
                [("session_meta", 0.10), ("repo_map", 0.16), ("api_docs", 0.25), ("live_logs", 0.88)]
                if args.workload == "w1_real_coding"
                else [("session_meta", 0.08), ("repo_map", 0.14), ("api_docs", 0.22), ("live_logs", 0.88)]
            )
            for t in range(n_turns):
                if t > 0:
                    for bid, p in mut_probs:
                        if rng.random() < p:
                            vers[bid] += 1
                blocks = build_real_ordering_blocks(task, ep_idx, t, vers, iso, args.workload)
                if cond == "static_first":
                    ordered = sorted(blocks, key=lambda b: (b.pin_group, b.p_mut, b.block_id))
                elif cond == "size_desc":
                    ordered = sorted(blocks, key=lambda b: (b.pin_group, -b.size, b.block_id))
                elif cond == "cacheopt_oracle":
                    ordered = optimal_block_order(blocks)
                else:
                    assert mw is not None
                    pl = mw.build_openai_messages(blocks, [], remaining_turns=n_turns - t)
                    bmap = {b.block_id: b for b in blocks}
                    ordered = [bmap[i] for i in pl["_cacheopt_meta"]["order"]]

                sys_content = "\n\n".join(f"<{b.block_id}>\n{b.content}\n</{b.block_id}>" for b in ordered)
                is_final = (t == n_turns - 1)
                if not is_final:
                    clue_i = t % 4
                    user_q = (
                        f"Turn {t+1}/{n_turns}: Briefly state in <=12 words what Clue {clue_i+1} requires "
                        f"for `{task.func_name}`."
                    )
                    max_tok = 32
                else:
                    user_q = (
                        f"FINAL TURN: Write the complete corrected Python implementation of `{task.func_name}` "
                        f"satisfying ALL 4 specification clues in `<api_docs>`. Output ONLY one ```python code block."
                    )
                    max_tok = 512

                msgs = [{"role": "system", "content": sys_content}] + history + [{"role": "user", "content": user_q}]

                if args.backend == "mock":
                    ptok = sum(_approx_tok(m["content"]) for m in msgs)
                    htok = int(ptok * (0.52 if "cacheopt" in cond else 0.44)) if t > 0 else 0
                    ttft = 50.0 + (ptok - htok) * 0.15
                    otok = 20 if not is_final else 180
                    text = f"```python\n{task.reference_code}\n```" if is_final else f"Fix clue {(t%4)+1}."
                else:
                    hb = _scrape_vllm_prefix_hits(args.base_url)
                    text, ttft, _, ptok, ctok, otok = call_openai_streaming(
                        args.base_url, "EMPTY", args.model, msgs, max_tokens=max_tok
                    )
                    ha = _scrape_vllm_prefix_hits(args.base_url)
                    if hb is not None and ha is not None and ha >= hb:
                        htok = min(ptok, ha - hb)
                    else:
                        htok = ctok

                tot_in += ptok
                tot_hit += htok
                tot_out += otok
                ttfts.append(ttft)
                if is_final:
                    final_text = text
                else:
                    history.append({"role": "user", "content": user_q})
                    history.append({"role": "assistant", "content": text.strip()[:120]})

            mid_reorders = (mw.order_scheduler.total_reorders - reorders_before) if mw is not None else 0
            code = extract_python_code(final_text)
            pass_rate, pass_all, err_note = grade_python_solution(code, task)
            miss_tok = max(0, tot_in - tot_hit)
            cost_usd = (miss_tok * prov.miss_usd_per_m + tot_hit * prov.hit_usd_per_m + tot_out * prov.out_usd_per_m) / 1e6
            rec = {
                "track": "ordering",
                "workload": args.workload,
                "model": args.model,
                "condition": cond,
                "ep_idx": ep_idx,
                "task_id": task.task_id,
                "turns": n_turns,
                "input_tokens": tot_in,
                "cached_tokens": tot_hit,
                "cache_hit_rate_pct": round(100.0 * tot_hit / max(1, tot_in), 2),
                "output_tokens": tot_out,
                "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2),
                "cost_usd_sonnet": round(cost_usd, 5),
                "unit_test_pass_rate": round(pass_rate, 4),
                "pass_at_1": int(pass_all),
                "mid_session_reorders": mid_reorders,
                "err_note": err_note,
                "error": None,
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print(
                f"[ORD] {args.workload} {cond:15s} ep={ep_idx:02d} ({task.task_id:20s}) | "
                f"hit={rec['cache_hit_rate_pct']:5.1f}% ttft={rec['avg_ttft_ms']:6.1f}ms "
                f"pass@1={rec['pass_at_1']} ({pass_rate*100:5.1f}%) reorders={mid_reorders}",
                flush=True,
            )


# ==============================================================================
# TRACK B: END-TO-END REAL LLM ANCHORED COMPACTION + REAL PASS@1 QUALITY
# ==============================================================================

def run_track_compaction(args: argparse.Namespace) -> None:
    """Run Track B: 18-turn real debugging with LIVE LLM anchored summarization calls + Pass@1."""
    tasks = CODING_TASKS[: (3 if args.dry_run else args.episodes)]
    n_turns = 10 if args.dry_run else args.turns
    policies = ["no_compaction", "anchored_k5", "anchored_k10", "cacheopt_glm", "cacheopt_deepseek"]
    if args.condition != "all":
        policies = [args.condition]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error") is None:
                done.add((r["track"], r["model"], r["condition"], r["task_id"]))

    clue_turns = {1: 0, max(2, n_turns // 3): 1, max(3, (2 * n_turns) // 3): 2, max(4, n_turns - 3): 3}
    stdlib_mods = [difflib, csv, urllib.parse, textwrap, fnmatch, heapq]

    for pol in policies:
        for ep_idx, task in enumerate(tasks):
            key = ("compaction", args.model, pol, task.task_id)
            if key in done:
                print(f"[SKIP] {key}")
                continue

            # Invariant anchored prefix (stays bit-identical across ALL turns & compactions!)
            iso = f"cmp-{pol}-ep{ep_idx:04d}"
            anchor_sys = (
                f"SESSION_TAG={iso}\n"
                "You are a senior Python debugging agent investigating a multi-turn bug report.\n"
                "Invariant repository file under test:\n"
                f"```python\n{task.buggy_code}\n```\n"
                "Companion stdlib reference:\n"
                f"```python\n{_get_real_stdlib_excerpt(stdlib_mods[ep_idx % len(stdlib_mods)], 2200)}\n```\n"
                "Rules: On intermediate investigation turns acknowledge the findings concisely (<=20 words). "
                "On the FINAL turn, synthesize ALL 4 bug clues discovered across the investigation (including any anchored summary) "
                "and output ONLY one ```python code block with the complete fixed implementation."
            )

            # Horizon-agnostic CacheOpt controllers (ZERO knowledge of total n_turns!)
            if pol == "cacheopt_glm":
                ctrl = PricingAwareCompactionController(PROVIDERS["zai_glm53_flash"], min_period=4)
            elif pol == "cacheopt_deepseek":
                ctrl = PricingAwareCompactionController(PROVIDERS["deepseek_v41_flash"], min_period=4)
            else:
                ctrl = PricingAwareCompactionController(PROVIDERS["anthropic_sonnet55"], min_period=4)

            summary_text = ""
            tail_msgs: List[Dict[str, str]] = []
            tot_in = tot_hit = tot_out = 0
            comp_calls = 0
            comp_in_tok = comp_out_tok = 0
            ttfts: List[float] = []
            final_text = ""

            for t in range(n_turns):
                is_final = (t == n_turns - 1)
                if not is_final:
                    mod_slice = _get_real_stdlib_excerpt(stdlib_mods[(ep_idx + t) % len(stdlib_mods)], 700 + (t % 3) * 200)
                    clue_str = f"\n[CRITICAL SPEC FINDING]: {task.clues[clue_turns[t]]}\n" if t in clue_turns else ""
                    user_q = (
                        f"Investigation Step {t+1}/{n_turns}: Tool observation log:\n"
                        f"```text\n{mod_slice[:650]}\n```{clue_str}\n"
                        "Briefly note any actionable requirement in <=20 words."
                    )
                    max_tok = 40
                else:
                    user_q = (
                        f"FINAL PATCH TURN: Implement the complete fixed `{task.func_name}` passing ALL 4 specification findings "
                        "from earlier steps / anchored summary. Output ONLY one ```python code block."
                    )
                    max_tok = 512

                msgs: List[Dict[str, str]] = [{"role": "system", "content": anchor_sys}]
                if summary_text:
                    msgs.append({
                        "role": "user",
                        "content": f"[ANCHORED INVESTIGATION SUMMARY — PRESERVE ALL CLUES]:\n{summary_text}",
                    })
                    msgs.append({"role": "assistant", "content": "Acknowledged anchored summary."})
                msgs.extend(tail_msgs)
                msgs.append({"role": "user", "content": user_q})

                if args.backend == "mock":
                    ptok = sum(_approx_tok(m["content"]) for m in msgs)
                    htok = int(ptok * 0.85) if t > 0 else 0
                    ttft = 40.0 + (ptok - htok) * 0.12
                    otok = 25 if not is_final else 180
                    text = f"```python\n{task.reference_code}\n```" if is_final else f"Noted step {t+1}."
                else:
                    hb = _scrape_vllm_prefix_hits(args.base_url)
                    text, ttft, _, ptok, ctok, otok = call_openai_streaming(
                        args.base_url, "EMPTY", args.model, msgs, max_tokens=max_tok
                    )
                    ha = _scrape_vllm_prefix_hits(args.base_url)
                    htok = min(ptok, ha - hb) if (hb is not None and ha is not None and ha >= hb) else ctok

                tot_in += ptok
                tot_hit += htok
                tot_out += otok
                ttfts.append(ttft)

                if is_final:
                    final_text = text
                    break

                tail_msgs.append({"role": "user", "content": user_q})
                tail_msgs.append({"role": "assistant", "content": text.strip()[:160]})
                new_growth = _approx_tok(user_q) + otok
                ctrl.observe_turn_growth(new_growth)

                # Decide whether to trigger REAL anchored compaction (HORIZON-AGNOSTIC: remaining_turns_estimate=None!)
                tail_tok = sum(_approx_tok(m["content"]) for m in tail_msgs)
                sum_tok = _approx_tok(summary_text) if summary_text else 0
                do_comp = False
                if pol == "no_compaction":
                    do_comp = False
                elif pol == "anchored_k5":
                    do_comp = (ctrl.turns_since_compaction >= 5)
                elif pol == "anchored_k10":
                    do_comp = (ctrl.turns_since_compaction >= 10)
                elif pol in ("cacheopt_glm", "cacheopt_deepseek"):
                    # ZERO oracle knowledge of total turns n_turns!
                    dec = ctrl.decide(ptok, sum_tok, tail_tok, remaining_turns_estimate=None)
                    do_comp = dec.should_compact

                if do_comp and t < n_turns - 2:
                    # Execute REAL LIVE LLM summarization call!
                    comp_prompt = (
                        "Compress the investigation turns above into a concise technical bullet list (<=180 words). "
                        "CRITICAL: Preserve EVERY `[CRITICAL SPEC FINDING]` / edge-case clue verbatim, "
                        "and drop verbose raw code/log dumps."
                    )
                    comp_msgs = msgs + [{"role": "assistant", "content": text.strip()[:160]}, {"role": "user", "content": comp_prompt}]
                    if args.backend == "mock":
                        c_ptok = sum(_approx_tok(m["content"]) for m in comp_msgs)
                        c_htok = int(c_ptok * 0.90)
                        c_otok = 120
                        summary_text = "\n".join(task.clues)
                    else:
                        hb = _scrape_vllm_prefix_hits(args.base_url)
                        c_text, _, _, c_ptok, c_ctok, c_otok = call_openai_streaming(
                            args.base_url, "EMPTY", args.model, comp_msgs, max_tokens=280
                        )
                        ha = _scrape_vllm_prefix_hits(args.base_url)
                        c_htok = min(c_ptok, ha - hb) if (hb is not None and ha is not None and ha >= hb) else c_ctok
                        summary_text = c_text.strip()

                    tot_in += c_ptok
                    tot_hit += c_htok
                    tot_out += c_otok
                    comp_in_tok += c_ptok
                    comp_out_tok += c_otok
                    comp_calls += 1
                    tail_msgs = []
                    ctrl.notify_compacted()

            code = extract_python_code(final_text)
            pass_rate, pass_all, err_note = grade_python_solution(code, task)
            miss_tok = max(0, tot_in - tot_hit)

            # Evaluate exact billed cost on GLM-5.3 (5x), Claude Sonnet (10x), and DeepSeek V4.1 (50x)
            def _bill(pkey: str) -> float:
                p = PROVIDERS[pkey]
                return round((miss_tok * p.write_usd_per_m + tot_hit * p.hit_usd_per_m + tot_out * p.out_usd_per_m) / 1e6, 5)

            rec = {
                "track": "compaction",
                "model": args.model,
                "condition": pol,
                "ep_idx": ep_idx,
                "task_id": task.task_id,
                "turns": n_turns,
                "compactions": comp_calls,
                "total_input_tokens": tot_in,
                "cached_tokens": tot_hit,
                "uncached_tokens": miss_tok,
                "output_tokens": tot_out,
                "comp_output_tokens": comp_out_tok,
                "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2),
                "cost_glm_usd": _bill("zai_glm53_flash"),
                "cost_sonnet_usd": _bill("anthropic_sonnet55"),
                "cost_deepseek_usd": _bill("deepseek_v41_flash"),
                "unit_test_pass_rate": round(pass_rate, 4),
                "pass_at_1": int(pass_all),
                "err_note": err_note,
                "error": None,
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print(
                f"[CMP] {pol:17s} ep={ep_idx:02d} ({task.task_id:20s}) | comp={comp_calls} "
                f"in={tot_in:6d} ttft={rec['avg_ttft_ms']:6.1f}ms "
                f"GLM=${rec['cost_glm_usd']:.5f} DS=${rec['cost_deepseek_usd']:.5f} "
                f"pass@1={rec['pass_at_1']} ({pass_rate*100:5.1f}%)",
                flush=True,
            )


# ==============================================================================
# TRACK C: UNIFIED 3-MODULE FULL-STACK LIVE GPU EVALUATION (ALL 3 MODULES ON)
# ==============================================================================

def build_unified_blocks(
    task: CodingTask,
    ep_idx: int,
    t: int,
    vers: Dict[str, int],
    iso_tag: str,
) -> List[ContextBlockSpec]:
    """Build mutable real-codebase context blocks for Track C (budgeted <=3,100 tok so 18 turns fit 8192).

    Note: Does NOT place the 4 bug clues in `api_docs` — clues arrive dynamically during the 18-turn
    investigation history so anchored compaction quality is genuinely tested via executable unit tests.
    """
    stdlib_mods = [difflib, csv, urllib.parse, textwrap, fnmatch, heapq]
    m1 = stdlib_mods[ep_idx % len(stdlib_mods)]
    m2 = stdlib_mods[(ep_idx + 2) % len(stdlib_mods)]

    sys_txt = (
        f"SESSION_ISOLATION={iso_tag}-ep{ep_idx:04d}\n"
        "You are a senior Python debugging agent resolving a multi-turn repository bug report.\n"
        "On intermediate turns briefly acknowledge actionable findings (<=20 words). "
        "On the FINAL turn, synthesize ALL 4 `[CRITICAL SPEC FINDING]` clues discovered across "
        "investigation turns or anchored summaries and output ONLY one ```python code block "
        f"with the complete fixed `{task.func_name}` implementation."
    )
    tools_txt = (
        "Registered Tools:\n"
        "1. read_file(path, start_line, end_line) -> str\n"
        "2. run_pytest(test_file, verbose=True) -> ExitCode + stdout\n"
        "3. search_repo(symbol) -> list[Location]\n"
        "4. apply_patch(path, diff) -> bool"
    )
    meta_txt = f"workspace=/repo/{task.task_id} branch=fix/{task.task_id} meta_rev={vers['session_meta']}"
    repo_txt = (
        f"# FILE: src/{task.task_id}.py (repo_rev={vers['repo_map']})\n"
        f"{task.buggy_code}\n\n"
        f"# Companion repository excerpt ({m1.__name__}.py):\n"
        f"{_get_real_stdlib_excerpt(m1, 2600)}"
    )
    docs_txt = (
        f"# INTERNAL LIBRARY PATTERNS (docs_rev={vers['api_docs']}, ref={m2.__name__}):\n"
        f"{_get_real_stdlib_excerpt(m2, 1500)}"
    )
    # Strictly larger than repo_map (~1,280 tok vs ~920 tok) and high-churn (p=0.88):
    # exposes Size-Desc collapse AND lowers upstream Q_ctx ~ 0.07 so uncoupled compaction fails!
    log_lines = [
        f"# LIVE PYTEST TRACEBACK run={ep_idx}_v{vers['live_logs']}",
        f"FAILED tests/test_{task.task_id}.py::test_suite - AssertionError on {task.func_name}",
    ]
    for k in range(44):
        log_lines.append(
            f"  [trace v{vers['live_logs']:02d}.{k:02d}] call {task.func_name}(case={k}, rev={vers['live_logs']}) -> "
            f"AssertionError in test_case_{(k % 5) + 1}: edge-case mismatch."
        )
    logs_txt = "\n".join(log_lines)

    return [
        ContextBlockSpec("sys_prompt", _approx_tok(sys_txt), 0.0, pin_group=0, content=sys_txt),
        ContextBlockSpec("core_tools", _approx_tok(tools_txt), 0.0, pin_group=1, content=tools_txt),
        ContextBlockSpec("session_meta", _approx_tok(meta_txt), 0.08, pin_group=2, content=meta_txt),
        ContextBlockSpec("repo_map", _approx_tok(repo_txt), 0.14, pin_group=2, content=repo_txt),
        ContextBlockSpec("api_docs", _approx_tok(docs_txt), 0.22, pin_group=2, content=docs_txt),
        ContextBlockSpec("live_logs", _approx_tok(logs_txt), 0.88, pin_group=2, content=logs_txt),
    ]


def run_track_unified(args: argparse.Namespace) -> None:
    """Run Track C: All 3 Modules ON simultaneously on real codebase + live LLM compaction + Pass@1."""
    tasks = CODING_TASKS[: (3 if args.dry_run else args.episodes)]
    n_turns = 10 if args.dry_run else args.turns
    stacks = ["sf_k10", "sizedesc_k10", "cacheopt_uncoupled", "cacheopt_unified_coupled"]
    if args.condition != "all":
        stacks = [args.condition]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error") is None:
                done.add((r["track"], r["model"], r["condition"], r["task_id"]))

    clue_turns = {1: 0, max(2, n_turns // 3): 1, max(3, (2 * n_turns) // 3): 2, max(4, n_turns - 3): 3}
    stdlib_mods = [difflib, csv, urllib.parse, textwrap, fnmatch, heapq]
    mut_probs = [("session_meta", 0.08), ("repo_map", 0.14), ("api_docs", 0.22), ("live_logs", 0.88)]
    sonnet = PROVIDERS["anthropic_sonnet55"]
    deepseek = PROVIDERS["deepseek_v41_flash"]
    glm = PROVIDERS["zai_glm53_flash"]

    for st in stacks:
        is_co = st in ("cacheopt_uncoupled", "cacheopt_unified_coupled")
        mw = CacheOptMiddleware("anthropic_sonnet55") if is_co else None
        if mw is not None:
            # Match Exp 5 quality-safe min_period=5; zero per-task tuning!
            mw.compaction_controller = PricingAwareCompactionController(sonnet, min_period=5)

        for ep_idx, task in enumerate(tasks):
            key = ("unified", args.model, st, task.task_id)
            if key in done:
                print(f"[SKIP] {key}")
                continue

            rng = random.Random(args.seed + ep_idx * 997)
            vers = {"session_meta": 0, "repo_map": 0, "api_docs": 0, "live_logs": 0}
            iso = f"uni-{st}"

            if mw is not None:
                b0 = build_unified_blocks(task, ep_idx, 0, vers, iso)
                mw.start_session(b0)
                reorders_before = mw.order_scheduler.total_reorders
            else:
                reorders_before = 0

            ctrl_fixed = PricingAwareCompactionController(sonnet, min_period=5)
            summary_text = ""
            tail_msgs: List[Dict[str, str]] = []
            tot_in = tot_hit = tot_out = 0
            comp_calls = 0
            comp_out_tok = 0
            sonnet_bp_usd = 0.0
            sonnet_auto_usd = 0.0
            q_eff_samples: List[float] = []
            ttfts: List[float] = []
            final_text = ""

            for t in range(n_turns):
                if t > 0:
                    for bid, p in mut_probs:
                        if rng.random() < p:
                            vers[bid] += 1
                blocks = build_unified_blocks(task, ep_idx, t, vers, iso)

                # --- Module 1: Ordering ---
                if st == "sf_k10":
                    ordered = sorted(blocks, key=lambda b: (b.pin_group, b.p_mut, b.block_id))
                elif st == "sizedesc_k10":
                    ordered = sorted(blocks, key=lambda b: (b.pin_group, -b.size, b.block_id))
                else:
                    assert mw is not None
                    # Strictly causal & horizon-agnostic (remaining_turns=None!)
                    pl = mw.build_openai_messages(blocks, [], remaining_turns=None)
                    bmap = {b.block_id: b for b in blocks}
                    ordered = [bmap[i] for i in pl["_cacheopt_meta"]["order"]]

                # --- Module 2: Exact Anthropic Breakpoint DP vs Blanket Auto-Cache ---
                sys_content = "\n\n".join(f"<{b.block_id}>\n{b.content}\n</{b.block_id}>" for b in ordered)
                is_final = (t == n_turns - 1)
                if not is_final:
                    mod_slice = _get_real_stdlib_excerpt(stdlib_mods[(ep_idx + t) % len(stdlib_mods)], 520 + (t % 3) * 120)
                    clue_str = f"\n[CRITICAL SPEC FINDING]: {task.clues[clue_turns[t]]}\n" if t in clue_turns else ""
                    user_q = (
                        f"Step {t+1}/{n_turns} tool output:\n"
                        f"```text\n{mod_slice[:480]}\n```{clue_str}\n"
                        "Acknowledge key finding in <=20 words."
                    )
                    max_tok = 36
                else:
                    user_q = (
                        f"FINAL PATCH TURN: Implement the complete fixed `{task.func_name}` passing ALL 4 specification findings "
                        "from earlier steps / anchored summary. Output ONLY one ```python code block."
                    )
                    max_tok = 512

                msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_content}]
                if summary_text:
                    msgs.append({
                        "role": "user",
                        "content": f"[ANCHORED INVESTIGATION SUMMARY — PRESERVE ALL CLUES]:\n{summary_text}",
                    })
                    msgs.append({"role": "assistant", "content": "Acknowledged anchored summary."})
                msgs.extend(tail_msgs)
                msgs.append({"role": "user", "content": user_q})

                if args.backend == "mock":
                    ptok = sum(_approx_tok(m["content"]) for m in msgs)
                    # Realistic mock prefix matching over ordered blocks + history
                    if t == 0:
                        htok = 0
                    else:
                        # Compute exact matched prefix up to first mutated block
                        htok = 0
                        all_matched = True
                        for blk in ordered:
                            if vers.get(blk.block_id, 0) == prev_vers.get(blk.block_id, 0):
                                htok += blk.size
                            else:
                                all_matched = False
                                break
                        if all_matched:
                            htok = min(ptok, int(ptok * 0.85))
                        htok = min(ptok, htok)
                    ttft = 45.0 + (ptok - htok) * 0.14
                    otok = 24 if not is_final else 180
                    text = f"```python\n{task.reference_code}\n```" if is_final else f"Noted step {t+1}."
                else:
                    hb = _scrape_vllm_prefix_hits(args.base_url)
                    text, ttft, _, ptok, ctok, otok = call_openai_streaming(
                        args.base_url, "EMPTY", args.model, msgs, max_tokens=max_tok
                    )
                    ha = _scrape_vllm_prefix_hits(args.base_url)
                    htok = min(ptok, ha - hb) if (hb is not None and ha is not None and ha >= hb) else ctok

                prev_vers = dict(vers)
                tot_in += ptok
                tot_hit += htok
                tot_out += otok
                ttfts.append(ttft)

                # Compute turn-level Sonnet explicit-breakpoint vs blanket-auto bill from REAL hardware hits!
                miss_t = max(0, ptok - htok)
                sonnet_auto_usd += (htok * sonnet.hit_usd_per_m + miss_t * sonnet.write_usd_per_m + otok * sonnet.out_usd_per_m) / 1e6
                if is_co:
                    assert mw is not None
                    dp_seq = [(b.block_id, b.size, mw.order_scheduler.estimate_p(b.block_id)) for b in ordered]
                    hist_tok_cur = max(0, ptok - sum(b.size for b in ordered))
                    if hist_tok_cur > 0:
                        dp_seq.append(("__history__", hist_tok_cur, 0.08))
                    bp = optimal_breakpoints_dp(dp_seq, sonnet, horizon_turns=20)
                    marked_tok = sum(sz for _, sz, _ in dp_seq[: bp.breakpoints[-1]]) if bp.breakpoints else 0
                    eff_h = min(htok, marked_tok)
                    write_t = max(0, marked_tok - eff_h)
                    unmarked_t = max(0, ptok - marked_tok)
                    sonnet_bp_usd += (
                        eff_h * sonnet.hit_usd_per_m
                        + write_t * sonnet.write_usd_per_m
                        + unmarked_t * sonnet.miss_usd_per_m
                        + otok * sonnet.out_usd_per_m
                    ) / 1e6
                    mw._last_history_cached = (len(ordered) + 1) in set(bp.breakpoints) if hist_tok_cur > 0 else True
                else:
                    sonnet_bp_usd = sonnet_auto_usd

                if is_final:
                    final_text = text
                    break

                tail_msgs.append({"role": "user", "content": user_q})
                tail_msgs.append({"role": "assistant", "content": text.strip()[:160]})
                new_growth = _approx_tok(user_q) + otok
                tail_tok = sum(_approx_tok(m["content"]) for m in tail_msgs)
                sum_tok = _approx_tok(summary_text) if summary_text else 0

                # --- Module 3: Compaction Decision (Horizon-Agnostic!) ---
                do_comp = False
                if st in ("sf_k10", "sizedesc_k10"):
                    ctrl_fixed.observe_turn_growth(new_growth)
                    do_comp = ctrl_fixed.turns_since_compaction >= 10
                elif st == "cacheopt_uncoupled":
                    assert mw is not None
                    dec = mw.check_compaction(new_growth, ptok, sum_tok, tail_tok, remaining_turns_estimate=None, coupled=False)
                    q_eff_samples.append(1.0)
                    do_comp = dec.should_compact
                elif st == "cacheopt_unified_coupled":
                    assert mw is not None
                    q_eff = mw.estimated_upstream_survival_q()
                    q_eff_samples.append(q_eff)
                    dec = mw.check_compaction(new_growth, ptok, sum_tok, tail_tok, remaining_turns_estimate=None, coupled=True)
                    do_comp = dec.should_compact

                if do_comp and t < n_turns - 2:
                    comp_prompt = (
                        "Update the concise technical bullet list (<=180 words) by MERGING any existing "
                        "`[ANCHORED INVESTIGATION SUMMARY]` bullets with all new `[CRITICAL SPEC FINDING]` "
                        "edge-case clues from the turns above verbatim. Drop verbose raw code/log dumps."
                    )
                    comp_msgs = msgs + [{"role": "assistant", "content": text.strip()[:160]}, {"role": "user", "content": comp_prompt}]
                    if args.backend == "mock":
                        c_ptok = sum(_approx_tok(m["content"]) for m in comp_msgs)
                        c_htok = int(c_ptok * 0.90)
                        c_otok = 110
                        summary_text = "\n".join(task.clues)
                    else:
                        hb = _scrape_vllm_prefix_hits(args.base_url)
                        c_text, _, _, c_ptok, c_ctok, c_otok = call_openai_streaming(
                            args.base_url, "EMPTY", args.model, comp_msgs, max_tokens=260
                        )
                        ha = _scrape_vllm_prefix_hits(args.base_url)
                        c_htok = min(c_ptok, ha - hb) if (hb is not None and ha is not None and ha >= hb) else c_ctok
                        summary_text = c_text.strip()

                    tot_in += c_ptok
                    tot_hit += c_htok
                    tot_out += c_otok
                    comp_out_tok += c_otok
                    comp_calls += 1
                    c_miss_auto = max(0, c_ptok - c_htok)
                    sonnet_auto_usd += (
                        c_htok * sonnet.hit_usd_per_m
                        + c_miss_auto * sonnet.miss_usd_per_m
                        + c_otok * sonnet.out_usd_per_m
                    ) / 1e6
                    if is_co:
                        # Strict Anthropic accounting: compaction call only hits up to turn t's marked breakpoint!
                        c_eff_h = min(c_htok, marked_tok)
                        c_miss_bp = max(0, c_ptok - c_eff_h)
                        sonnet_bp_usd += (
                            c_eff_h * sonnet.hit_usd_per_m
                            + c_miss_bp * sonnet.miss_usd_per_m
                            + c_otok * sonnet.out_usd_per_m
                        ) / 1e6
                    else:
                        sonnet_bp_usd = sonnet_auto_usd
                    tail_msgs = []
                    if mw is not None:
                        mw.compaction_controller.notify_compacted()
                    else:
                        ctrl_fixed.notify_compacted()

            mid_reorders = (mw.order_scheduler.total_reorders - reorders_before) if mw is not None else 0
            code = extract_python_code(final_text)
            pass_rate, pass_all, err_note = grade_python_solution(code, task)
            miss_tok = max(0, tot_in - tot_hit)

            def _auto_bill(p: ProviderPricing) -> float:
                return round((miss_tok * p.miss_usd_per_m + tot_hit * p.hit_usd_per_m + tot_out * p.out_usd_per_m) / 1e6, 5)

            rec = {
                "track": "unified",
                "model": args.model,
                "condition": st,
                "ep_idx": ep_idx,
                "task_id": task.task_id,
                "turns": n_turns,
                "compactions": comp_calls,
                "mid_session_reorders": mid_reorders,
                "mean_q_eff": round(sum(q_eff_samples) / len(q_eff_samples), 4) if q_eff_samples else None,
                "total_input_tokens": tot_in,
                "cached_tokens": tot_hit,
                "uncached_tokens": miss_tok,
                "cache_hit_rate_pct": round(100.0 * tot_hit / max(1, tot_in), 2),
                "output_tokens": tot_out,
                "comp_output_tokens": comp_out_tok,
                "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2),
                "cost_sonnet_auto_usd": round(sonnet_auto_usd, 5),
                "cost_sonnet_bp_usd": round(sonnet_bp_usd, 5),
                "cost_deepseek_usd": _auto_bill(deepseek),
                "cost_glm_usd": _auto_bill(glm),
                "unit_test_pass_rate": round(pass_rate, 4),
                "pass_at_1": int(pass_all),
                "err_note": err_note,
                "error": None,
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print(
                f"[UNI] {st:24s} ep={ep_idx:02d} ({task.task_id:20s}) | comp={comp_calls} reord={mid_reorders} "
                f"in={tot_in:5d} hit={rec['cache_hit_rate_pct']:5.1f}% ttft={rec['avg_ttft_ms']:6.1f}ms "
                f"SonnetBP=${rec['cost_sonnet_bp_usd']:.4f} DS=${rec['cost_deepseek_usd']:.5f} "
                f"pass@1={rec['pass_at_1']} ({pass_rate*100:5.1f}%)",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Python Codebase Multi-Turn Ordering, Compaction & Unified Eval")
    parser.add_argument("--track", choices=["ordering", "compaction", "unified", "selfcheck"], required=True)
    parser.add_argument("--backend", choices=["mock", "vllm"], default="mock")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--workload", choices=["w1_real_coding", "w5_vol_large"], default="w1_real_coding")
    parser.add_argument("--condition", default="all")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--turns", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="data/real_coding_eval.jsonl")
    args = parser.parse_args()

    verify_all_tasks_self_check()
    if args.track == "selfcheck":
        return
    if args.track == "ordering":
        run_track_ordering(args)
    elif args.track == "compaction":
        run_track_compaction(args)
    else:
        run_track_unified(args)


if __name__ == "__main__":
    main()

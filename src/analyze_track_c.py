#!/usr/bin/env python3
"""Single-source statistical analyzer for Track C2, Track C3, and R4 pricing sensitivity.

Eliminates hardcoded prose/caption percentages and CIs (Codex R2: R3, R5, U1, U2):
  - Derives n_tasks, episode counts, main/auxiliary request counts dynamically from JSONL.
  - Computes task-paired percentile bootstrap 95% CIs (10,000 resamples, seed=42, mean of
    task-paired relative percentage deltas) for BOTH full-sample (all tasks, primary) and
    post-warmup (ep_idx >= 1, secondary) slices.
  - Computes episode-cumulative compaction/validator time AND per-call duration (s/call)
    separately so denominators are never conflated (U1).
  - Deterministically re-grades archived Track C2 final codes under PYTHONHASHSEED in {0,1,2}
    without mutating the raw archive (R3).
  - Exports machine-readable `data/track_c_unified_analysis.json` and LaTeX macro dicts.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_real_coding_eval import grade_python_solution_detailed
from run_track_c_v2 import ALL_16_TASKS

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_JSON = DATA_DIR / "track_c_unified_analysis.json"

BOOTSTRAP_SPEC = (
    "mean of task-paired relative percentage deltas ((B - A) / A * 100), "
    "percentile bootstrap, 10000 resamples, seed=42"
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_rel_bootstrap(
    rows_a: List[dict],
    rows_b: List[dict],
    key: str,
    min_ep: int = 0,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute task-paired relative delta mean (%) and 95% percentile bootstrap CI."""
    map_a = {r["task_id"]: float(r[key]) for r in rows_a if int(r.get("ep_idx", 0)) >= min_ep}
    map_b = {r["task_id"]: float(r[key]) for r in rows_b if int(r.get("ep_idx", 0)) >= min_ep}
    common = sorted(set(map_a) & set(map_b))
    deltas = []
    for tid in common:
        va = map_a[tid]
        vb = map_b[tid]
        if abs(va) > 1e-12:
            deltas.append((vb - va) / va * 100.0)
    if not deltas:
        return {"n": 0, "mean_pct": 0.0, "ci95": [0.0, 0.0], "estimator": BOOTSTRAP_SPEC}
    mean_d = statistics.mean(deltas)
    rng = random.Random(seed)
    m = len(deltas)
    boots = [sum(deltas[rng.randrange(m)] for _ in range(m)) / m for _ in range(n_boot)]
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "n": m,
        "mean_pct": round(mean_d, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "estimator": BOOTSTRAP_SPEC,
    }


def analyze_track_c2() -> Optional[Dict[str, Any]]:
    ep_path = DATA_DIR / "real_coding_unified_v2_vllm.jsonl"
    tr_path = DATA_DIR / "real_coding_unified_v2_turns.jsonl"
    if not ep_path.exists():
        return None

    eps = [json.loads(l) for l in ep_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    turns = (
        [json.loads(l) for l in tr_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if tr_path.exists()
        else []
    )
    by_cond: Dict[str, List[dict]] = defaultdict(list)
    for r in eps:
        by_cond[r["condition"]].append(r)

    task_map = {t.task_id: t for t in ALL_16_TASKS}
    regrade_by_cond: Dict[str, List[dict]] = defaultdict(list)
    unstable_episodes: List[dict] = []
    for r in eps:
        t = task_map[r["task_id"]]
        g = grade_python_solution_detailed(r["final_code"], t, hash_seeds=(0, 1, 2))
        regrade_by_cond[r["condition"]].append(g)
        if not g["seed_stable"]:
            unstable_episodes.append({
                "task_id": r["task_id"],
                "condition": r["condition"],
                "archived_ut": r["unit_test_pass_rate"],
                "seed0_ut": g["unit_test_pass_rate"],
                "ut_by_seed": g["ut_by_seed"],
                "pass_at_1_archived": bool(r["pass_at_1"]),
                "pass_at_1_seed0": bool(g["pass_at_1"]),
            })

    n_tasks = len({r["task_id"] for r in eps})
    n_main_turns = len(turns)
    n_aux_calls = sum(1 for x in turns if x.get("compaction_triggered"))

    conds = ["sf_k10", "sf_token_thresh", "cacheopt_coupled_qsafe", "tokenpilot_b8", "cacheopt_plus_lifecycle"]
    summary: Dict[str, Any] = {}
    for c in conds:
        rs = by_cond[c]
        if not rs:
            continue
        solved = sum(1 for x in rs if x["pass_at_1"])
        rg = regrade_by_cond[c]
        solved_s0 = sum(1 for x in rg if x["pass_at_1"])
        tot_comp_calls = sum(int(x["compactions"]) for x in rs)
        tot_comp_wall_s = sum(float(x["comp_wall_ms"]) for x in rs) / 1000.0
        tot_son = sum(float(x["cost_sonnet_bp_usd"]) for x in rs)
        tot_wall_s = sum(float(x["episode_wall_ms"]) for x in rs) / 1000.0
        summary[c] = {
            "n": len(rs),
            "solved": solved,
            "solved_seed0": solved_s0,
            "pass_pct": round(100.0 * solved / len(rs), 1),
            "ut_archived_pct": round(statistics.mean(x["unit_test_pass_rate"] for x in rs) * 100.0, 2),
            "ut_seed0_pct": round(statistics.mean(x["unit_test_pass_rate"] for x in rg) * 100.0, 2),
            "seed_stable_count": sum(1 for x in rg if x["seed_stable"]),
            "hit_pct": round(statistics.mean(x["cache_hit_rate_pct"] for x in rs), 1),
            "main_ttft_ms": round(statistics.mean(x["main_avg_ttft_ms"] for x in rs), 1),
            "episode_wall_s": round(statistics.mean(x["episode_wall_ms"] for x in rs) / 1000.0, 1),
            "comp_wall_per_ep_s": round(statistics.mean(x["comp_wall_ms"] for x in rs) / 1000.0, 1),
            "comp_calls_total": tot_comp_calls,
            "comp_calls_per_ep": round(tot_comp_calls / len(rs), 2),
            "comp_sec_per_call": round(tot_comp_wall_s / tot_comp_calls, 2) if tot_comp_calls > 0 else 0.0,
            "late_comp_total": sum(int(x["wasted_late_comp"]) for x in rs),
            "sonnet_usd": round(statistics.mean(x["cost_sonnet_bp_usd"] for x in rs), 4),
            "deepseek_usd": round(statistics.mean(x["cost_deepseek_usd"] for x in rs), 5),
            "glm_usd": round(statistics.mean(x["cost_glm_usd"] for x in rs), 5),
            "sonnet_per_solved_usd": round(tot_son / solved, 3) if solved > 0 else None,
            "wall_s_per_solved": round(tot_wall_s / solved, 1) if solved > 0 else None,
        }

    pairs = {}
    for pname, ca, cb in [
        ("qsafe_vs_sfk10", "sf_k10", "cacheopt_coupled_qsafe"),
        ("qsafe_vs_tokthresh", "sf_token_thresh", "cacheopt_coupled_qsafe"),
        ("cl_vs_tpb8", "tokenpilot_b8", "cacheopt_plus_lifecycle"),
        ("cl_vs_sfk10", "sf_k10", "cacheopt_plus_lifecycle"),
    ]:
        pairs[pname] = {
            "all": {
                m: paired_rel_bootstrap(by_cond[ca], by_cond[cb], m, min_ep=0)
                for m in ("main_avg_ttft_ms", "episode_wall_ms", "cost_sonnet_bp_usd", "cost_deepseek_usd", "cost_glm_usd")
            },
            "post_warmup": {
                m: paired_rel_bootstrap(by_cond[ca], by_cond[cb], m, min_ep=1)
                for m in ("main_avg_ttft_ms", "episode_wall_ms", "cost_sonnet_bp_usd", "cost_deepseek_usd", "cost_glm_usd")
            },
        }

    # Exact ratio deltas from unrounded totals (avoiding rounding drift on $/solved and s/solved)
    def _unrounded_ratio(cond: str, field: str, scale: float = 1.0) -> float:
        rs_c = by_cond[cond]
        sol = sum(1 for x in rs_c if x["pass_at_1"])
        return (sum(float(x[field]) for x in rs_c) / scale) / sol

    cps_q = _unrounded_ratio("cacheopt_coupled_qsafe", "cost_sonnet_bp_usd")
    cps_sf = _unrounded_ratio("sf_k10", "cost_sonnet_bp_usd")
    cps_tt = _unrounded_ratio("sf_token_thresh", "cost_sonnet_bp_usd")
    wps_q = _unrounded_ratio("cacheopt_coupled_qsafe", "episode_wall_ms", 1000.0)
    wps_tt = _unrounded_ratio("sf_token_thresh", "episode_wall_ms", 1000.0)

    return {
        "source_sha256": {
            "episodes": _sha256_file(ep_path),
            "turns": _sha256_file(tr_path) if tr_path.exists() else None,
        },
        "n_tasks": n_tasks,
        "n_episodes": len(eps),
        "n_main_turns": n_main_turns,
        "n_aux_calls": n_aux_calls,
        "n_total_model_calls": n_main_turns + n_aux_calls,
        "unstable_episodes": unstable_episodes,
        "conditions": summary,
        "paired_bootstrap": pairs,
        "ratio_deltas_pct": {
            "qsafe_vs_sfk10_cost_per_solved": round((cps_q - cps_sf) / cps_sf * 100.0, 1),
            "qsafe_vs_tokthresh_cost_per_solved": round((cps_q - cps_tt) / cps_tt * 100.0, 1),
            "qsafe_vs_tokthresh_wall_per_solved": round((wps_q - wps_tt) / wps_tt * 100.0, 1),
        },
    }


def analyze_track_c3() -> Optional[Dict[str, Any]]:
    ep_path = DATA_DIR / "real_coding_v3_episodes.jsonl"
    req_path = DATA_DIR / "real_coding_v3_requests.jsonl"
    man_path = DATA_DIR / "real_coding_v3_manifest.json"
    if not ep_path.exists():
        return None

    eps = [json.loads(l) for l in ep_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    reqs = (
        [json.loads(l) for l in req_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if req_path.exists()
        else []
    )
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}

    by_cond: Dict[str, List[dict]] = defaultdict(list)
    for r in eps:
        by_cond[r["condition"]].append(r)

    n_tasks = len({r["task_id"] for r in eps})
    n_main = sum(1 for x in reqs if x.get("request_kind") == "main")
    n_val = sum(1 for x in reqs if x.get("request_kind") == "validator")
    n_oracle_ev = sum(1 for x in reqs if x.get("request_kind") == "oracle_diagnostic_evict")

    conds = [
        "no_comp_sf",
        "no_comp_cacheopt",
        "oracle_evict_sf_b3",
        "oracle_evict_cacheopt",
        "tp_safegate_sf_b3",
        "tp_safegate_cacheopt",
    ]
    summary: Dict[str, Any] = {}
    for c in conds:
        rs = by_cond[c]
        if not rs:
            continue
        solved = sum(1 for x in rs if x["pass_at_1"])
        tot_val_calls = sum(int(x["validator_calls"]) for x in rs)
        tot_val_ok = sum(int(x["validator_parse_ok_calls"]) for x in rs)
        tot_val_wall_s = sum(float(x["validator_wall_ms"]) for x in rs) / 1000.0
        tot_son = sum(float(x["cost_sonnet_bp_usd"]) for x in rs)
        tot_son_v2 = sum(float(x["cost_sonnet_v2_bp_usd"]) for x in rs)
        tot_wall_s = sum(float(x["episode_wall_ms"]) for x in rs) / 1000.0
        summary[c] = {
            "n": len(rs),
            "is_diagnostic_oracle": bool(rs[0].get("is_diagnostic_oracle", False)),
            "solved": solved,
            "pass_pct": round(100.0 * solved / len(rs), 1),
            "ut_seed0_pct": round(statistics.mean(x["unit_test_pass_rate"] for x in rs) * 100.0, 2),
            "seed_stable_count": sum(1 for x in rs if x.get("seed_stable", True)),
            "clues_retained_mean": round(statistics.mean(x["clues_retained_final"] for x in rs), 2),
            "clues_full_4of4_count": sum(1 for x in rs if int(x["clues_retained_final"]) == 4),
            "noise_evicted_mean": round(statistics.mean(x["noise_evicted_count"] for x in rs), 2),
            "noise_total_mean": round(statistics.mean(x["noise_steps_total"] for x in rs), 2),
            "eviction_checks_mean": round(statistics.mean(x["eviction_checks"] for x in rs), 2),
            "val_calls_total": tot_val_calls,
            "val_parse_ok_pct": round(100.0 * tot_val_ok / tot_val_calls, 1) if tot_val_calls > 0 else 100.0,
            "val_wall_per_ep_s": round(tot_val_wall_s / len(rs), 2),
            "val_sec_per_call": round(tot_val_wall_s / tot_val_calls, 2) if tot_val_calls > 0 else 0.0,
            "hit_pct": round(statistics.mean(x["cache_hit_rate_pct"] for x in rs), 1),
            "main_ttft_ms": round(statistics.mean(x["main_avg_ttft_ms"] for x in rs), 1),
            "episode_wall_s": round(statistics.mean(x["episode_wall_ms"] for x in rs) / 1000.0, 1),
            "sonnet_usd": round(statistics.mean(x["cost_sonnet_bp_usd"] for x in rs), 4),
            "sonnet_v2_usd": round(statistics.mean(x["cost_sonnet_v2_bp_usd"] for x in rs), 4),
            "deepseek_usd": round(statistics.mean(x["cost_deepseek_usd"] for x in rs), 5),
            "glm_usd": round(statistics.mean(x["cost_glm_usd"] for x in rs), 5),
            "sonnet_per_solved_usd": round(tot_son / solved, 6) if solved > 0 else None,
            "sonnet_v2_per_solved_usd": round(tot_son_v2 / solved, 6) if solved > 0 else None,
            "wall_s_per_solved": round(tot_wall_s / solved, 1) if solved > 0 else None,
        }

    pairs = {}
    for pname, ca, cb in [
        ("pair_a_nocomp_co_vs_sf", "no_comp_sf", "no_comp_cacheopt"),
        ("pair_b_oracle_co_vs_sf", "oracle_evict_sf_b3", "oracle_evict_cacheopt"),
        ("pair_b_oracle_co_vs_nocomp", "no_comp_sf", "oracle_evict_cacheopt"),
        ("pair_c_safegate_co_vs_sf", "tp_safegate_sf_b3", "tp_safegate_cacheopt"),
        ("pair_c_safegate_co_vs_nocomp", "no_comp_sf", "tp_safegate_cacheopt"),
    ]:
        if by_cond.get(ca) and by_cond.get(cb):
            pairs[pname] = {
                "all": {
                    m: paired_rel_bootstrap(by_cond[ca], by_cond[cb], m, min_ep=0)
                    for m in (
                        "main_avg_ttft_ms",
                        "episode_wall_ms",
                        "cost_sonnet_bp_usd",
                        "cost_sonnet_v2_bp_usd",
                        "cost_deepseek_usd",
                        "cost_glm_usd",
                    )
                },
                "post_warmup": {
                    m: paired_rel_bootstrap(by_cond[ca], by_cond[cb], m, min_ep=1)
                    for m in (
                        "main_avg_ttft_ms",
                        "episode_wall_ms",
                        "cost_sonnet_bp_usd",
                        "cost_sonnet_v2_bp_usd",
                        "cost_deepseek_usd",
                        "cost_glm_usd",
                    )
                },
            }

    return {
        "source_sha256": {
            "episodes": _sha256_file(ep_path),
            "requests": _sha256_file(req_path) if req_path.exists() else None,
            "manifest": _sha256_file(man_path) if man_path.exists() else None,
        },
        "manifest_summary": {
            "gpu_name": manifest.get("gpu_name"),
            "vllm_version": manifest.get("vllm_version"),
            "python_version": manifest.get("python_version"),
            "cache_reset_verified": manifest.get("cache_reset_verified"),
        },
        "n_tasks": n_tasks,
        "n_episodes": len(eps),
        "n_main_requests": n_main,
        "n_validator_requests": n_val,
        "n_oracle_evict_events": n_oracle_ev,
        "n_total_model_calls": n_main + n_val,
        "conditions": summary,
        "paired_bootstrap": pairs,
    }


def build_all_analysis() -> Dict[str, Any]:
    r4_path = DATA_DIR / "pricing_update_sensitivity.json"
    out = {
        "bootstrap_spec": BOOTSTRAP_SPEC,
        "track_c2": analyze_track_c2(),
        "track_c3": analyze_track_c3(),
        "r4_pricing_sensitivity": json.loads(r4_path.read_text(encoding="utf-8")) if r4_path.exists() else None,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = build_all_analysis()
    print(json.dumps(res, indent=2))
    print(f"[OK] Saved {OUT_JSON}")

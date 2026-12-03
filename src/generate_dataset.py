"""
Rollout Generation & Filtering Pipeline (LAB 19 Part 2).

Runs N tasks x k rollouts through SQLiteLabEnv, verifies every rollout with
`verify_hardened`, and writes:
- data/rollouts_all.jsonl       (all N*k rollouts with full trajectories & verifier results)
- data/dataset_sft.jsonl        (filtered PASS trajectories)
- data/dataset_dpo.jsonl        (preference pairs from tasks having BOTH PASS and FAIL)
- data/rejected_samples.jsonl   (all FAIL rollouts with exact reason_code & detail)
- data/stats.json               (exact, reproducible summary metrics)

Usage:
  python -m src.generate_dataset --provider offline --tasks 40 --k 4
  python -m src.generate_dataset --provider gemini --model gemini-2.0-flash --tasks 10 --k 4
  python -m src.generate_dataset --provider openai --model llama-3.1-8b-instant --base-url https://api.groq.com/openai/v1 --tasks 10 --k 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .agents import (
    BaseSQLAgent,
    GeminiSQLAgent,
    OfflineSQLAgent,
    OpenAICompatibleSQLAgent,
    load_dotenv_file,
)
from .sql_env import SCHEMA_DDL, SQLiteLabEnv, TaskSpec, generate_task_bank
from .verifier import verify_hardened


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_agent(args: argparse.Namespace) -> BaseSQLAgent:
    load_dotenv_file()
    if args.provider == "offline":
        return OfflineSQLAgent(global_seed=args.seed)
    if args.provider == "gemini":
        return GeminiSQLAgent(model=args.model or "gemini-2.0-flash", temperature=args.temperature)
    if args.provider in ("openai", "openrouter"):
        default_model = os.environ.get("MODEL_FAST") or os.environ.get("MODEL_STRONG") or "openai/gpt-4o-mini"
        base_url = args.base_url
        if args.provider == "openrouter" and not base_url:
            base_url = "https://openrouter.ai/api/v1"
        return OpenAICompatibleSQLAgent(
            model=args.model or default_model,
            base_url=base_url,
            temperature=args.temperature,
        )
    raise ValueError(f"Unsupported provider: {args.provider}")


def compute_stats(
    rollouts: List[Dict[str, Any]],
    sft_rows: List[Dict[str, Any]],
    dpo_rows: List[Dict[str, Any]],
    rejected_rows: List[Dict[str, Any]],
    agent_name: str,
    num_tasks: int,
    k: int,
    base_seed: int,
) -> Dict[str, Any]:
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_tier = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0})
    fail_reasons: Counter[str] = Counter()

    for r in rollouts:
        by_task[r["task_id"]].append(r)
        tier = r["difficulty"]
        by_tier[tier]["total"] += 1
        if r["verifier"]["passed"]:
            by_tier[tier]["passed"] += 1
        else:
            by_tier[tier]["failed"] += 1
            fail_reasons[r["verifier"]["reason_code"]] += 1

    tasks_all_pass = 0
    tasks_all_fail = 0
    tasks_mixed = 0
    tasks_at_least_one_pass = 0

    for tid, items in by_task.items():
        n_pass = sum(1 for x in items if x["verifier"]["passed"])
        if n_pass > 0:
            tasks_at_least_one_pass += 1
        if n_pass == len(items):
            tasks_all_pass += 1
        elif n_pass == 0:
            tasks_all_fail += 1
        else:
            tasks_mixed += 1

    total = len(rollouts)
    passed = sum(1 for r in rollouts if r["verifier"]["passed"])
    failed = total - passed

    tier_summary = {}
    for tier in ("easy", "medium", "hard"):
        t = by_tier[tier]
        tier_summary[tier] = {
            "total": t["total"],
            "passed": t["passed"],
            "failed": t["failed"],
            "pass_rate": round(t["passed"] / t["total"], 4) if t["total"] else 0.0,
        }

    return {
        "agent": agent_name,
        "config": {"num_tasks": num_tasks, "k_rollouts_per_task": k, "base_seed": base_seed},
        "totals": {
            "rollouts_generated": total,
            "rollouts_passed": passed,
            "rollouts_failed": failed,
            "overall_pass_rate": round(passed / total, 4) if total else 0.0,
        },
        "task_signal_breakdown": {
            "total_tasks": len(by_task),
            "tasks_with_at_least_one_pass_sft": tasks_at_least_one_pass,
            "tasks_with_both_pass_and_fail_dpo": tasks_mixed,
            "tasks_all_pass_zero_signal": tasks_all_pass,
            "tasks_all_fail_zero_signal": tasks_all_fail,
        },
        "dataset_sizes": {
            "sft_trajectories_kept": len(sft_rows),
            "dpo_preference_pairs": len(dpo_rows),
            "rejected_samples_logged": len(rejected_rows),
        },
        "pass_rate_by_difficulty": tier_summary,
        "failure_reason_counts": dict(fail_reasons.most_common()),
    }


def _run_single_rollout(
    agent: BaseSQLAgent, task: TaskSpec, rollout_idx: int
) -> Tuple[int, str, Dict[str, Any]]:
    env = SQLiteLabEnv(max_steps=4)
    try:
        env.reset(task)
        agent.run_episode(env, task, rollout_idx)
        vres = verify_hardened(env)
        record = {
            "rollout_id": f"{task.task_id}_r{rollout_idx}",
            "task_id": task.task_id,
            "template_id": task.template_id,
            "difficulty": task.difficulty,
            "seed": task.seed,
            "rollout_idx": rollout_idx,
            "agent": agent.name,
            "question": task.question,
            "expected_columns": list(task.expected_columns),
            "trajectory": env.export_trajectory(),
            "submitted_sql": env.submitted_sql,
            "verifier": vres.to_dict(),
        }
        return rollout_idx, task.task_id, record
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and verify LAB 19 SQL synthetic dataset.")
    parser.add_argument("--provider", choices=["offline", "gemini", "openai", "openrouter"], default="offline")
    parser.add_argument("--model", type=str, default=None, help="Model name for gemini/openai/openrouter providers")
    parser.add_argument("--base-url", type=str, default=None, help="Optional OpenAI-compatible base URL")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--tasks", type=int, default=40, help="Number of tasks N")
    parser.add_argument("--k", type=int, default=4, help="Rollouts per task k")
    parser.add_argument("--base-seed", type=int, default=100, help="Base seed for task bank")
    parser.add_argument("--seed", type=int, default=2026, help="Agent RNG seed (offline mode)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker threads for API calls")
    parser.add_argument("--out-dir", type=str, default="data", help="Output directory")
    args = parser.parse_args()

    agent = build_agent(args)
    tasks = generate_task_bank(num_tasks=args.tasks, base_seed=args.base_seed)
    out_dir = Path(args.out_dir)

    jobs: List[Tuple[int, TaskSpec, int]] = []
    idx = 0
    for task in tasks:
        for rollout_idx in range(args.k):
            jobs.append((idx, task, rollout_idx))
            idx += 1

    ordered_results: List[Dict[str, Any]] = [None] * len(jobs)  # type: ignore[list-item]
    total_jobs = len(jobs)

    if args.workers <= 1:
        for order_i, task, rollout_idx in jobs:
            _, _, rec = _run_single_rollout(agent, task, rollout_idx)
            ordered_results[order_i] = rec
            if (order_i + 1) % 10 == 0 or (order_i + 1) == total_jobs:
                status = "PASS" if rec["verifier"]["passed"] else rec["verifier"]["reason_code"]
                print(f"[{order_i + 1}/{total_jobs}] {rec['rollout_id']} -> {status}", file=sys.stderr, flush=True)
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_map = {
                pool.submit(_run_single_rollout, agent, task, rollout_idx): order_i
                for order_i, task, rollout_idx in jobs
            }
            for fut in as_completed(future_map):
                order_i = future_map[fut]
                _, _, rec = fut.result()
                ordered_results[order_i] = rec
                completed += 1
                if completed % 10 == 0 or completed == total_jobs:
                    status = "PASS" if rec["verifier"]["passed"] else rec["verifier"]["reason_code"]
                    print(f"[{completed}/{total_jobs}] {rec['rollout_id']} -> {status}", file=sys.stderr, flush=True)

    all_rollouts: List[Dict[str, Any]] = ordered_results
    sft_rows: List[Dict[str, Any]] = []
    rejected_rows: List[Dict[str, Any]] = []
    by_task_pass: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_task_fail: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for record in all_rollouts:
        vres_dict = record["verifier"]
        if vres_dict["passed"]:
            sft_row = {
                "rollout_id": record["rollout_id"],
                "task_id": record["task_id"],
                "difficulty": record["difficulty"],
                "prompt": f"Schema:\n{SCHEMA_DDL}\n\nQuestion:\n{record['question']}",
                "trajectory": record["trajectory"],
                "final_sql": record["submitted_sql"],
                "verifier_reason": vres_dict["reason_code"],
            }
            sft_rows.append(sft_row)
            by_task_pass[record["task_id"]].append(record)
        else:
            rej_row = {
                "rollout_id": record["rollout_id"],
                "task_id": record["task_id"],
                "difficulty": record["difficulty"],
                "question": record["question"],
                "submitted_sql": record["submitted_sql"],
                "reason_code": vres_dict["reason_code"],
                "detail": vres_dict["detail"],
            }
            rejected_rows.append(rej_row)
            by_task_fail[record["task_id"]].append(record)

    # Build DPO preference pairs (1 chosen + 1 rejected per mixed task, up to all unique pairs capped at 2 per task)
    dpo_rows: List[Dict[str, Any]] = []
    for task in tasks:
        passes = by_task_pass.get(task.task_id, [])
        fails = by_task_fail.get(task.task_id, [])
        if passes and fails:
            # Pair best/first passing rollout with each distinct failing rollout (max 2 per task to avoid overweighting)
            chosen = passes[0]
            for rej in fails[:2]:
                dpo_rows.append({
                    "pair_id": f"{task.task_id}__{chosen['rollout_id']}_vs_{rej['rollout_id']}",
                    "task_id": task.task_id,
                    "difficulty": task.difficulty,
                    "prompt": f"Schema:\n{SCHEMA_DDL}\n\nQuestion:\n{task.question}",
                    "chosen_sql": chosen["submitted_sql"],
                    "chosen_trajectory": chosen["trajectory"],
                    "rejected_sql": rej["submitted_sql"],
                    "rejected_reason_code": rej["verifier"]["reason_code"],
                    "rejected_detail": rej["verifier"]["detail"],
                })

    stats = compute_stats(
        rollouts=all_rollouts,
        sft_rows=sft_rows,
        dpo_rows=dpo_rows,
        rejected_rows=rejected_rows,
        agent_name=agent.name,
        num_tasks=args.tasks,
        k=args.k,
        base_seed=args.base_seed,
    )

    _write_jsonl(out_dir / "rollouts_all.jsonl", all_rollouts)
    _write_jsonl(out_dir / "dataset_sft.jsonl", sft_rows)
    _write_jsonl(out_dir / "dataset_dpo.jsonl", dpo_rows)
    _write_jsonl(out_dir / "rejected_samples.jsonl", rejected_rows)
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

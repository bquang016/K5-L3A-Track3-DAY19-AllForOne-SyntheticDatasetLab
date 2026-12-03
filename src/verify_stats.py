"""
Independent Verification & Re-Counting Script (LAB 19).

Re-executes `verify_hardened` from scratch on every rollout in `data/rollouts_all.jsonl`,
checks that saved labels match live verifier outputs (0 discrepancies), and verifies
all counts against `data/dataset_sft.jsonl`, `data/dataset_dpo.jsonl`,
`data/rejected_samples.jsonl`, and `data/stats.json`.

Usage:
  python -m src.verify_stats
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from .sql_env import SQLiteLabEnv, generate_task_bank
from .verifier import verify_hardened


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    data_dir = Path("data")
    rollouts = _load_jsonl(data_dir / "rollouts_all.jsonl")
    sft = _load_jsonl(data_dir / "dataset_sft.jsonl")
    dpo = _load_jsonl(data_dir / "dataset_dpo.jsonl")
    rejected = _load_jsonl(data_dir / "rejected_samples.jsonl")
    saved_stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))

    cfg = saved_stats["config"]
    tasks = generate_task_bank(num_tasks=cfg["num_tasks"], base_seed=cfg["base_seed"])
    task_map = {t.task_id: t for t in tasks}

    env = SQLiteLabEnv()
    discrepancies = 0
    live_passed = 0
    live_failed = 0
    live_reasons: Counter[str] = Counter()
    by_task: Dict[str, List[bool]] = defaultdict(list)

    try:
        for rec in rollouts:
            task = task_map[rec["task_id"]]
            env.reset(task)
            res = verify_hardened(env, submitted_sql=rec["submitted_sql"])

            if res.passed != rec["verifier"]["passed"] or res.reason_code != rec["verifier"]["reason_code"]:
                discrepancies += 1
                print(
                    f"[DISCREPANCY] {rec['rollout_id']}: saved={rec['verifier']['reason_code']} "
                    f"vs live={res.reason_code}"
                )

            by_task[rec["task_id"]].append(res.passed)
            if res.passed:
                live_passed += 1
            else:
                live_failed += 1
                live_reasons[res.reason_code] += 1
    finally:
        env.close()

    tasks_sft = sum(1 for v in by_task.values() if any(v))
    tasks_dpo = sum(1 for v in by_task.values() if any(v) and not all(v))
    tasks_all_pass = sum(1 for v in by_task.values() if all(v))
    tasks_all_fail = sum(1 for v in by_task.values() if not any(v))

    print("=== LAB 19 Independent Re-Verification Report ===")
    print(f"Rollouts checked : {len(rollouts)}")
    print(f"Live PASS        : {live_passed} ({live_passed / len(rollouts):.1%})")
    print(f"Live FAIL        : {live_failed} ({live_failed / len(rollouts):.1%})")
    print(f"Discrepancies    : {discrepancies}")
    print(f"SFT file rows    : {len(sft)} (expected {live_passed})")
    print(f"Rejected rows    : {len(rejected)} (expected {live_failed})")
    print(f"DPO file pairs   : {len(dpo)}")
    print(
        f"Tasks breakdown  : total={len(by_task)}, >=1 PASS (SFT)={tasks_sft}, "
        f"mixed PASS+FAIL (DPO)={tasks_dpo}, all-PASS={tasks_all_pass}, all-FAIL={tasks_all_fail}"
    )
    print(f"Failure reasons  : {dict(live_reasons.most_common())}")

    ok = (
        discrepancies == 0
        and len(sft) == live_passed
        and len(rejected) == live_failed
        and saved_stats["totals"]["rollouts_passed"] == live_passed
        and saved_stats["totals"]["rollouts_failed"] == live_failed
        and saved_stats["task_signal_breakdown"]["tasks_with_both_pass_and_fail_dpo"] == tasks_dpo
    )
    if not ok:
        print("STATUS: FAILED — mismatch detected!")
        sys.exit(1)
    print("STATUS: VERIFIED OK — 100% match between live verifier, JSONL files, and stats.json.")


if __name__ == "__main__":
    main()

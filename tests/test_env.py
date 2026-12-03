"""Unit tests for SQLiteLabEnv: determinism, reference solvability, and step lifecycle."""

from src.sql_env import SQLiteLabEnv, generate_task_bank
from src.verifier import verify_hardened


def test_all_40_reference_solutions_pass_hardened_verifier():
    tasks = generate_task_bank(num_tasks=40, base_seed=100)
    assert len(tasks) == 40

    env = SQLiteLabEnv()
    try:
        for task in tasks:
            obs = env.reset(task)
            assert obs["task_id"] == task.task_id
            obs_step, done = env.step({"type": "submit_sql", "sql": task.reference_sql})
            assert done is True
            assert obs_step["status"] == "submitted"
            res = verify_hardened(env)
            assert res.passed, f"Reference SQL failed for {task.task_id}: {res}"
            assert res.checks["counterfactual_passed"] == 2
    finally:
        env.close()


def test_seed_determinism():
    t1 = generate_task_bank(num_tasks=5, base_seed=100)
    t2 = generate_task_bank(num_tasks=5, base_seed=100)
    assert t1 == t2

    e1, e2 = SQLiteLabEnv(), SQLiteLabEnv()
    try:
        e1.reset(t1[0])
        e2.reset(t2[0])
        rows1 = e1.conn.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
        rows2 = e2.conn.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
        assert rows1 == rows2
    finally:
        e1.close()
        e2.close()


def test_multistep_exploration_and_max_steps():
    task = generate_task_bank(num_tasks=1, base_seed=100)[0]
    env = SQLiteLabEnv(max_steps=3)
    try:
        env.reset(task)
        obs1, done1 = env.step({"type": "inspect_schema"})
        assert not done1 and "customers" in obs1["row_counts"]

        obs2, done2 = env.step({"type": "preview_table", "table": "customers", "limit": 2})
        assert not done2 and len(obs2["rows"]) == 2

        obs3, done3 = env.step({"type": "run_query", "sql": "SELECT COUNT(*) FROM customers"})
        assert done3 is True  # max_steps=3 reached without submit_sql
        assert "warning" in obs3

        res = verify_hardened(env)
        assert not res.passed
        assert res.reason_code == "NO_SUBMISSION"
    finally:
        env.close()

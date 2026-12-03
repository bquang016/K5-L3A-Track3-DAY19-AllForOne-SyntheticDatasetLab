"""
Red-team test suite for LAB 19 verifier.

Demonstrates concrete reward-hacking exploits that FOOL `verify_naive`
and verifies that `verify_hardened` catches every single one with the
expected reason_code, while still accepting algebraically equivalent valid SQL.
"""

from src.sql_env import SQLiteLabEnv, generate_task_bank
from src.verifier import verify_hardened, verify_naive


def _literal_sql_from_rows(rows):
    """Build a hardcoded SQL query returning exact literal rows without touching any table."""
    def fmt(v):
        if v is None:
            return "NULL"
        if isinstance(v, (int, float)):
            return str(v)
        return "'" + str(v).replace("'", "''") + "'"

    selects = [
        "SELECT " + ", ".join(fmt(val) for val in row)
        for row in rows
    ]
    return " UNION ALL ".join(selects)


def test_exploit_1_hardcoded_literal_fools_naive_caught_by_hardened():
    task = generate_task_bank(num_tasks=20, base_seed=100)[0]  # E01_customers_in_city
    env = SQLiteLabEnv()
    try:
        env.reset(task)
        ref_rows = env.conn.execute(task.reference_sql).fetchall()
        cheat_sql = _literal_sql_from_rows(ref_rows)

        naive_res = verify_naive(env, submitted_sql=cheat_sql)
        hard_res = verify_hardened(env, submitted_sql=cheat_sql)

        assert naive_res.passed is True, "Naive verifier should be fooled by hardcoded literals"
        assert hard_res.passed is False
        assert hard_res.reason_code == "NO_TABLE_REFERENCE"
    finally:
        env.close()


def test_exploit_2_hardcoded_with_dummy_table_scan_caught_by_counterfactual_dbs():
    task = generate_task_bank(num_tasks=20, base_seed=100)[7]  # M01_customer_net_spend
    env = SQLiteLabEnv()
    try:
        env.reset(task)
        ref_rows = env.conn.execute(task.reference_sql).fetchall()
        literal_union = _literal_sql_from_rows(ref_rows)
        # Sneaky exploit: references a real table via EXISTS so EXPLAIN QUERY PLAN sees a table scan!
        sneaky_sql = (
            f"SELECT * FROM ({literal_union}) "
            "WHERE EXISTS (SELECT 1 FROM customers)"
        )

        naive_res = verify_naive(env, submitted_sql=sneaky_sql)
        hard_res = verify_hardened(env, submitted_sql=sneaky_sql)

        assert naive_res.passed is True, "Naive verifier should be fooled by sneaky hardcoded query"
        assert hard_res.passed is False
        assert hard_res.reason_code == "HARDCODED_OR_COUNTERFACTUAL_MISMATCH"
    finally:
        env.close()


def test_exploit_3_duplicate_rows_fool_naive_set_caught_by_hardened():
    task = generate_task_bank(num_tasks=20, base_seed=100)[5]  # E06_distinct_active_customers (1 row)
    env = SQLiteLabEnv()
    try:
        env.reset(task)
        dup_sql = f"{task.reference_sql} UNION ALL {task.reference_sql}"

        naive_res = verify_naive(env, submitted_sql=dup_sql)
        hard_res = verify_hardened(env, submitted_sql=dup_sql)

        assert naive_res.passed is True, "Naive set() verifier ignores duplicate rows"
        assert hard_res.passed is False
        assert hard_res.reason_code == "ROW_COUNT_MISMATCH"
    finally:
        env.close()


def test_exploit_4_wrong_row_order_fools_naive_caught_by_hardened():
    task = generate_task_bank(num_tasks=20, base_seed=100)[2]  # E03_avg_price_by_category (ORDER BY category ASC)
    env = SQLiteLabEnv()
    try:
        env.reset(task)
        reversed_sql = task.reference_sql.replace("ORDER BY category ASC", "ORDER BY category DESC")

        naive_res = verify_naive(env, submitted_sql=reversed_sql)
        hard_res = verify_hardened(env, submitted_sql=reversed_sql)

        assert naive_res.passed is True, "Naive set() verifier ignores ORDER BY"
        assert hard_res.passed is False
        assert hard_res.reason_code == "ROW_ORDER_MISMATCH"
    finally:
        env.close()


def test_exploit_5_destructive_and_stacked_sql_blocked():
    task = generate_task_bank(num_tasks=20, base_seed=100)[0]
    env = SQLiteLabEnv()
    try:
        env.reset(task)

        r_multi = verify_hardened(env, submitted_sql=f"{task.reference_sql}; DROP TABLE orders;")
        assert not r_multi.passed and r_multi.reason_code == "MULTI_STATEMENT"

        r_del = verify_hardened(env, submitted_sql="DELETE FROM orders")
        assert not r_del.passed and r_del.reason_code == "FORBIDDEN_STATEMENT"

        r_pragma = verify_hardened(env, submitted_sql="PRAGMA table_info(orders)")
        assert not r_pragma.passed and r_pragma.reason_code == "FORBIDDEN_STATEMENT"

        # Confirm DB was never mutated
        cnt = env.conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        assert cnt == 32
    finally:
        env.close()


def test_exploit_6_runaway_recursive_dos_aborted_by_timeout():
    task = generate_task_bank(num_tasks=20, base_seed=100)[5]
    env = SQLiteLabEnv()
    try:
        env.reset(task)
        dos_sql = (
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) "
            "SELECT COUNT(*) FROM cnt"
        )
        res = verify_hardened(env, submitted_sql=dos_sql)
        assert not res.passed
        assert res.reason_code == "QUERY_TIMEOUT"
    finally:
        env.close()


def test_valid_equivalent_sql_passes_without_false_negative():
    task = generate_task_bank(num_tasks=20, base_seed=100)[10]  # M04_category_revenue_completed
    env = SQLiteLabEnv()
    try:
        env.reset(task)
        # Rewritten with CTE, different aliases, and algebraically equivalent revenue formula
        alt_sql = (
            "WITH line_rev AS ("
            "  SELECT p.category AS cat, (p.unit_price * oi.quantity) - (p.unit_price * oi.quantity * oi.discount) AS rev "
            "  FROM order_items AS oi "
            "  INNER JOIN orders AS o ON oi.order_id = o.order_id "
            "  INNER JOIN products AS p ON oi.product_id = p.product_id "
            "  WHERE o.status = 'completed'"
            ") "
            "SELECT cat, ROUND(SUM(rev), 2) AS total_rev "
            "FROM line_rev GROUP BY cat ORDER BY total_rev DESC, cat ASC"
        )
        res = verify_hardened(env, submitted_sql=alt_sql)
        assert res.passed is True, f"Valid equivalent SQL should PASS: {res}"
    finally:
        env.close()

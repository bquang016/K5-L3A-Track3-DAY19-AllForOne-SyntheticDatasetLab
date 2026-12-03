"""
SQLite Query & Schema Synthesis Environment (LAB 19).

Implements a deterministic, multi-step environment with:
- reset(seed): builds a seeded in-memory SQLite database (plus hidden counterfactual DBs)
  and selects a structured SQL synthesis task.
- actions: inspect_schema, preview_table, run_query, submit_sql
- step(action): applies an action, records the trajectory, and returns an observation.
"""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


SCHEMA_DDL = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    tier TEXT NOT NULL,
    signup_year INTEGER NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL,
    stock INTEGER NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    discount REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
""".strip()

VALID_TABLES = ("customers", "products", "orders", "order_items")

CITIES = ["Hanoi", "HCMC", "Danang", "Haiphong", "Cantho"]
TIERS = ["Bronze", "Silver", "Gold", "Platinum"]
CATEGORIES = ["Electronics", "Books", "Home", "Fashion", "Sports"]
STATUSES = ["completed", "pending", "cancelled"]
FIRST_NAMES = [
    "An", "Binh", "Chi", "Dung", "Giang", "Ha", "Hung", "Khanh",
    "Lan", "Minh", "Nam", "Oanh", "Phuc", "Quang", "Trang", "Vy",
]
LAST_NAMES = [
    "Nguyen", "Tran", "Le", "Pham", "Hoang", "Vu", "Dang", "Bui",
]
PRODUCT_PREFIXES = {
    "Electronics": ["USB Hub", "Mouse", "Keyboard", "Headset", "Webcam", "Charger"],
    "Books": ["SQL Guide", "ML Handbook", "Python Cook", "Algo Notes", "Data Eng", "Systems"],
    "Home": ["Lamp", "Mug", "Kettle", "Fan", "Clock", "Pillow"],
    "Fashion": ["Jacket", "Sneakers", "Backpack", "Cap", "Watch", "Scarf"],
    "Sports": ["Yoga Mat", "Dumbbell", "Bottle", "Jump Rope", "Gloves", "Helmet"],
}


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    template_id: str
    difficulty: str  # "easy" | "medium" | "hard"
    seed: int
    question: str
    reference_sql: str
    order_sensitive: bool
    required_tables: Tuple[str, ...]
    expected_columns: Tuple[str, ...]


def build_seeded_db(seed: int) -> sqlite3.Connection:
    """Create a deterministic in-memory SQLite database for a given seed."""
    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_DDL)

    # 1. Customers (14 customers; guarantee coverage across cities & tiers)
    customers = []
    for cid in range(1, 15):
        name = f"{rng.choice(LAST_NAMES)} {rng.choice(FIRST_NAMES)} {cid}"
        city = CITIES[(cid - 1) % len(CITIES)] if cid <= len(CITIES) else rng.choice(CITIES)
        tier = TIERS[(cid - 1) % len(TIERS)] if cid <= len(TIERS) else rng.choice(TIERS)
        signup_year = rng.choice([2022, 2023, 2024, 2025])
        customers.append((cid, name, city, tier, signup_year))
    conn.executemany(
        "INSERT INTO customers (customer_id, name, city, tier, signup_year) VALUES (?, ?, ?, ?, ?)",
        customers,
    )

    # 2. Products (15 products; 3 per category)
    products = []
    pid = 1
    for cat in CATEGORIES:
        choices = rng.sample(PRODUCT_PREFIXES[cat], 3)
        for label in choices:
            price = round(rng.uniform(12.0, 280.0), 2)
            stock = rng.randint(0, 60)
            products.append((pid, f"{label} #{pid}", cat, price, stock))
            pid += 1
    conn.executemany(
        "INSERT INTO products (product_id, name, category, unit_price, stock) VALUES (?, ?, ?, ?, ?)",
        products,
    )

    # 3. Orders (32 orders; leave last 2 customers with 0 orders so LEFT JOIN tasks are non-trivial)
    active_cids = list(range(1, 13))
    orders = []
    for oid in range(1, 33):
        cid = active_cids[(oid - 1) % len(active_cids)] if oid <= len(active_cids) else rng.choice(active_cids)
        year = rng.choice([2024, 2025])
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        order_date = f"{year}-{month:02d}-{day:02d}"
        # ~65% completed, ~20% pending, ~15% cancelled
        r = rng.random()
        status = "completed" if r < 0.65 else ("pending" if r < 0.85 else "cancelled")
        orders.append((oid, cid, order_date, status))
    conn.executemany(
        "INSERT INTO orders (order_id, customer_id, order_date, status) VALUES (?, ?, ?, ?)",
        orders,
    )

    # 4. Order items (1..3 items per order; leave product 15 unsold so zero-sales tasks are non-trivial)
    sellable_pids = list(range(1, 15))
    items = []
    item_id = 1
    for oid in range(1, 33):
        n_items = rng.randint(1, 3)
        chosen_pids = rng.sample(sellable_pids, n_items)
        for p in chosen_pids:
            qty = rng.randint(1, 5)
            discount = rng.choice([0.0, 0.0, 0.05, 0.10, 0.15, 0.20])
            items.append((item_id, oid, p, qty, discount))
            item_id += 1
    conn.executemany(
        "INSERT INTO order_items (item_id, order_id, product_id, quantity, discount) VALUES (?, ?, ?, ?, ?)",
        items,
    )

    conn.commit()
    return conn


def _make_task_from_template(template_idx: int, seed: int) -> TaskSpec:
    """Build one of 20 structured SQL tasks parameterized by seed."""
    rng = random.Random(seed * 97 + template_idx)
    city = rng.choice(CITIES)
    category = rng.choice(CATEGORIES)
    year = rng.choice([2024, 2025])
    top_n = rng.choice([3, 5])
    min_orders = rng.choice([2, 3])
    price_thresh = rng.choice([50, 100, 150])

    templates: List[Dict[str, Any]] = [
        # --- EASY (0..6) ---
        {
            "template_id": "E01_customers_in_city",
            "difficulty": "easy",
            "question": f"List customer_id and name of all customers living in '{city}', ordered by customer_id ascending.",
            "reference_sql": (
                f"SELECT customer_id, name FROM customers "
                f"WHERE city = '{city}' ORDER BY customer_id ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("customers",),
            "expected_columns": ("customer_id", "name"),
        },
        {
            "template_id": "E02_count_by_tier",
            "difficulty": "easy",
            "question": "Count how many customers belong to each tier. Return (tier, customer_count), ordered by customer_count descending then tier ascending.",
            "reference_sql": (
                "SELECT tier, COUNT(*) AS customer_count FROM customers "
                "GROUP BY tier ORDER BY customer_count DESC, tier ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("customers",),
            "expected_columns": ("tier", "customer_count"),
        },
        {
            "template_id": "E03_avg_price_by_category",
            "difficulty": "easy",
            "question": "Compute the average unit_price (rounded to 2 decimals) for each product category. Return (category, avg_price) ordered by category ascending.",
            "reference_sql": (
                "SELECT category, ROUND(AVG(unit_price), 2) AS avg_price "
                "FROM products GROUP BY category ORDER BY category ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("products",),
            "expected_columns": ("category", "avg_price"),
        },
        {
            "template_id": "E04_orders_by_status_year",
            "difficulty": "easy",
            "question": f"Count the number of orders placed in year {year} grouped by status. Return (status, order_count) ordered by status ascending.",
            "reference_sql": (
                f"SELECT status, COUNT(*) AS order_count FROM orders "
                f"WHERE order_date LIKE '{year}-%' GROUP BY status ORDER BY status ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("orders",),
            "expected_columns": ("status", "order_count"),
        },
        {
            "template_id": "E05_expensive_products",
            "difficulty": "easy",
            "question": f"Find product_id, name, and unit_price of products with unit_price > {price_thresh} and stock > 0, ordered by unit_price descending, product_id ascending.",
            "reference_sql": (
                f"SELECT product_id, name, unit_price FROM products "
                f"WHERE unit_price > {price_thresh} AND stock > 0 "
                f"ORDER BY unit_price DESC, product_id ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("products",),
            "expected_columns": ("product_id", "name", "unit_price"),
        },
        {
            "template_id": "E06_distinct_active_customers",
            "difficulty": "easy",
            "question": "Return a single row with the count of distinct customers who have at least one 'completed' order.",
            "reference_sql": (
                "SELECT COUNT(DISTINCT customer_id) AS active_customers "
                "FROM orders WHERE status = 'completed'"
            ),
            "order_sensitive": False,
            "required_tables": ("orders",),
            "expected_columns": ("active_customers",),
        },
        {
            "template_id": "E07_category_stock_sum",
            "difficulty": "easy",
            "question": "Return (category, total_stock) for all product categories, ordered by total_stock descending, category ascending.",
            "reference_sql": (
                "SELECT category, SUM(stock) AS total_stock FROM products "
                "GROUP BY category ORDER BY total_stock DESC, category ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("products",),
            "expected_columns": ("category", "total_stock"),
        },
        # --- MEDIUM (7..13) ---
        {
            "template_id": "M01_customer_net_spend",
            "difficulty": "medium",
            "question": (
                f"Find the top {top_n} customers by total net spend on 'completed' orders "
                "(net spend = SUM(quantity * unit_price * (1 - discount))). "
                "Return (customer_id, name, net_spend) rounded to 2 decimals, ordered by net_spend DESC, customer_id ASC."
            ),
            "reference_sql": (
                "SELECT c.customer_id, c.name, "
                "ROUND(SUM(oi.quantity * p.unit_price * (1.0 - oi.discount)), 2) AS net_spend "
                "FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id "
                "JOIN order_items oi ON oi.order_id = o.order_id "
                "JOIN products p ON p.product_id = oi.product_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.customer_id, c.name "
                f"ORDER BY net_spend DESC, c.customer_id ASC LIMIT {top_n}"
            ),
            "order_sensitive": True,
            "required_tables": ("customers", "orders", "order_items", "products"),
            "expected_columns": ("customer_id", "name", "net_spend"),
        },
        {
            "template_id": "M02_customers_without_orders",
            "difficulty": "medium",
            "question": "Find customer_id and name of all customers who have NEVER placed any order, ordered by customer_id ascending.",
            "reference_sql": (
                "SELECT c.customer_id, c.name FROM customers c "
                "LEFT JOIN orders o ON o.customer_id = c.customer_id "
                "WHERE o.order_id IS NULL ORDER BY c.customer_id ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("customers", "orders"),
            "expected_columns": ("customer_id", "name"),
        },
        {
            "template_id": "M03_unsold_products",
            "difficulty": "medium",
            "question": "Find product_id and name of products that have never appeared in order_items, ordered by product_id ascending.",
            "reference_sql": (
                "SELECT p.product_id, p.name FROM products p "
                "LEFT JOIN order_items oi ON oi.product_id = p.product_id "
                "WHERE oi.item_id IS NULL ORDER BY p.product_id ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("products", "order_items"),
            "expected_columns": ("product_id", "name"),
        },
        {
            "template_id": "M04_category_revenue_completed",
            "difficulty": "medium",
            "question": (
                "Compute total net revenue (SUM(quantity * unit_price * (1 - discount)), rounded to 2 decimals) "
                "per product category across 'completed' orders only. Return (category, revenue) ordered by revenue DESC, category ASC."
            ),
            "reference_sql": (
                "SELECT p.category, "
                "ROUND(SUM(oi.quantity * p.unit_price * (1.0 - oi.discount)), 2) AS revenue "
                "FROM products p "
                "JOIN order_items oi ON oi.product_id = p.product_id "
                "JOIN orders o ON o.order_id = oi.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY p.category ORDER BY revenue DESC, p.category ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("products", "order_items", "orders"),
            "expected_columns": ("category", "revenue"),
        },
        {
            "template_id": "M05_city_completed_orders",
            "difficulty": "medium",
            "question": (
                "For each customer city, count the number of 'completed' orders and total items sold (SUM(quantity)). "
                "Return (city, completed_orders, total_qty) ordered by city ascending."
            ),
            "reference_sql": (
                "SELECT c.city, COUNT(DISTINCT o.order_id) AS completed_orders, "
                "SUM(oi.quantity) AS total_qty "
                "FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id "
                "JOIN order_items oi ON oi.order_id = o.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.city ORDER BY c.city ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("customers", "orders", "order_items"),
            "expected_columns": ("city", "completed_orders", "total_qty"),
        },
        {
            "template_id": "M06_frequent_buyers",
            "difficulty": "medium",
            "question": (
                f"Find customer_id, name, and order_count for customers who have at least {min_orders} orders (any status), "
                "ordered by order_count DESC, customer_id ASC."
            ),
            "reference_sql": (
                "SELECT c.customer_id, c.name, COUNT(o.order_id) AS order_count "
                "FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id "
                f"GROUP BY c.customer_id, c.name HAVING COUNT(o.order_id) >= {min_orders} "
                "ORDER BY order_count DESC, c.customer_id ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("customers", "orders"),
            "expected_columns": ("customer_id", "name", "order_count"),
        },
        {
            "template_id": "M07_category_buyer_count",
            "difficulty": "medium",
            "question": (
                f"Count distinct customers who bought at least one product in category '{category}' "
                "in a 'completed' order. Return a single column (buyer_count)."
            ),
            "reference_sql": (
                "SELECT COUNT(DISTINCT o.customer_id) AS buyer_count "
                "FROM orders o "
                "JOIN order_items oi ON oi.order_id = o.order_id "
                "JOIN products p ON p.product_id = oi.product_id "
                f"WHERE o.status = 'completed' AND p.category = '{category}'"
            ),
            "order_sensitive": False,
            "required_tables": ("orders", "order_items", "products"),
            "expected_columns": ("buyer_count",),
        },
        # --- HARD (14..19) ---
        {
            "template_id": "H01_above_avg_order_value",
            "difficulty": "hard",
            "question": (
                "Find order_id and order_total (ROUND(SUM(quantity * unit_price * (1 - discount)), 2)) "
                "for all 'completed' orders whose order_total is strictly greater than the average order_total "
                "of all 'completed' orders. Order by order_total DESC, order_id ASC."
            ),
            "reference_sql": (
                "WITH order_totals AS ("
                "  SELECT o.order_id, "
                "  ROUND(SUM(oi.quantity * p.unit_price * (1.0 - oi.discount)), 2) AS order_total "
                "  FROM orders o "
                "  JOIN order_items oi ON oi.order_id = o.order_id "
                "  JOIN products p ON p.product_id = oi.product_id "
                "  WHERE o.status = 'completed' "
                "  GROUP BY o.order_id"
                ") "
                "SELECT order_id, order_total FROM order_totals "
                "WHERE order_total > (SELECT AVG(order_total) FROM order_totals) "
                "ORDER BY order_total DESC, order_id ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("orders", "order_items", "products"),
            "expected_columns": ("order_id", "order_total"),
        },
        {
            "template_id": "H02_top_product_per_category",
            "difficulty": "hard",
            "question": (
                "For each product category, find the single highest-revenue product across 'completed' orders "
                "(revenue = ROUND(SUM(quantity * unit_price * (1 - discount)), 2); break ties by product_id ASC). "
                "Return (category, product_id, name, revenue) ordered by category ASC."
            ),
            "reference_sql": (
                "WITH prod_rev AS ("
                "  SELECT p.category, p.product_id, p.name, "
                "  ROUND(SUM(oi.quantity * p.unit_price * (1.0 - oi.discount)), 2) AS revenue "
                "  FROM products p "
                "  JOIN order_items oi ON oi.product_id = p.product_id "
                "  JOIN orders o ON o.order_id = oi.order_id "
                "  WHERE o.status = 'completed' "
                "  GROUP BY p.category, p.product_id, p.name"
                "), ranked AS ("
                "  SELECT *, ROW_NUMBER() OVER (PARTITION BY category ORDER BY revenue DESC, product_id ASC) AS rn "
                "  FROM prod_rev"
                ") "
                "SELECT category, product_id, name, revenue FROM ranked "
                "WHERE rn = 1 ORDER BY category ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("products", "order_items", "orders"),
            "expected_columns": ("category", "product_id", "name", "revenue"),
        },
        {
            "template_id": "H03_customer_spend_rank_by_tier",
            "difficulty": "hard",
            "question": (
                "Rank customers within each tier by their total completed net spend descending "
                "(use DENSE_RANK; include customers with 0 completed spend as 0.0). "
                "Return (tier, customer_id, net_spend, tier_rank) ordered by tier ASC, tier_rank ASC, customer_id ASC."
            ),
            "reference_sql": (
                "WITH cust_spend AS ("
                "  SELECT c.tier, c.customer_id, "
                "  ROUND(COALESCE(SUM(CASE WHEN o.status = 'completed' THEN oi.quantity * p.unit_price * (1.0 - oi.discount) END), 0.0), 2) AS net_spend "
                "  FROM customers c "
                "  LEFT JOIN orders o ON o.customer_id = c.customer_id "
                "  LEFT JOIN order_items oi ON oi.order_id = o.order_id "
                "  LEFT JOIN products p ON p.product_id = oi.product_id "
                "  GROUP BY c.tier, c.customer_id"
                ") "
                "SELECT tier, customer_id, net_spend, "
                "DENSE_RANK() OVER (PARTITION BY tier ORDER BY net_spend DESC) AS tier_rank "
                "FROM cust_spend "
                "ORDER BY tier ASC, tier_rank ASC, customer_id ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("customers", "orders", "order_items", "products"),
            "expected_columns": ("tier", "customer_id", "net_spend", "tier_rank"),
        },
        {
            "template_id": "H04_multi_category_customers",
            "difficulty": "hard",
            "question": (
                "Find customer_id, name, and distinct_categories for customers who purchased products from at least 3 distinct categories "
                "across 'completed' orders. Order by distinct_categories DESC, customer_id ASC."
            ),
            "reference_sql": (
                "SELECT c.customer_id, c.name, COUNT(DISTINCT p.category) AS distinct_categories "
                "FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id "
                "JOIN order_items oi ON oi.order_id = o.order_id "
                "JOIN products p ON p.product_id = oi.product_id "
                "WHERE o.status = 'completed' "
                "GROUP BY c.customer_id, c.name "
                "HAVING COUNT(DISTINCT p.category) >= 3 "
                "ORDER BY distinct_categories DESC, c.customer_id ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("customers", "orders", "order_items", "products"),
            "expected_columns": ("customer_id", "name", "distinct_categories"),
        },
        {
            "template_id": "H05_discount_impact_by_category",
            "difficulty": "hard",
            "question": (
                "For each category on 'completed' orders, compute gross_rev (SUM(quantity * unit_price)), "
                "net_rev (SUM(quantity * unit_price * (1 - discount))), and discount_loss (gross_rev - net_rev), "
                "all rounded to 2 decimals. Order by discount_loss DESC, category ASC."
            ),
            "reference_sql": (
                "SELECT p.category, "
                "ROUND(SUM(oi.quantity * p.unit_price), 2) AS gross_rev, "
                "ROUND(SUM(oi.quantity * p.unit_price * (1.0 - oi.discount)), 2) AS net_rev, "
                "ROUND(SUM(oi.quantity * p.unit_price * oi.discount), 2) AS discount_loss "
                "FROM products p "
                "JOIN order_items oi ON oi.product_id = p.product_id "
                "JOIN orders o ON o.order_id = oi.order_id "
                "WHERE o.status = 'completed' "
                "GROUP BY p.category "
                "ORDER BY discount_loss DESC, p.category ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("products", "order_items", "orders"),
            "expected_columns": ("category", "gross_rev", "net_rev", "discount_loss"),
        },
        {
            "template_id": "H06_cancel_rate_by_city",
            "difficulty": "hard",
            "question": (
                "For each city with at least 1 order, compute total_orders and cancel_rate "
                "(ROUND(100.0 * SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) / COUNT(*), 2)). "
                "Order by cancel_rate DESC, city ASC."
            ),
            "reference_sql": (
                "SELECT c.city, COUNT(o.order_id) AS total_orders, "
                "ROUND(100.0 * SUM(CASE WHEN o.status = 'cancelled' THEN 1 ELSE 0 END) / COUNT(o.order_id), 2) AS cancel_rate "
                "FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id "
                "GROUP BY c.city "
                "ORDER BY cancel_rate DESC, c.city ASC"
            ),
            "order_sensitive": True,
            "required_tables": ("customers", "orders"),
            "expected_columns": ("city", "total_orders", "cancel_rate"),
        },
    ]

    tpl = templates[template_idx % len(templates)]
    return TaskSpec(
        task_id=f"{tpl['template_id']}_s{seed}",
        template_id=tpl["template_id"],
        difficulty=tpl["difficulty"],
        seed=seed,
        question=tpl["question"],
        reference_sql=tpl["reference_sql"],
        order_sensitive=tpl["order_sensitive"],
        required_tables=tpl["required_tables"],
        expected_columns=tpl["expected_columns"],
    )


def generate_task_bank(num_tasks: int = 40, base_seed: int = 100) -> List[TaskSpec]:
    """Generate a deterministic bank of `num_tasks` tasks cycling evenly across all 20 templates."""
    tasks: List[TaskSpec] = []
    for i in range(num_tasks):
        template_idx = i % 20
        seed = base_seed + i
        tasks.append(_make_task_from_template(template_idx, seed))
    return tasks


@dataclass
class StepRecord:
    step_idx: int
    action: Dict[str, Any]
    observation: Dict[str, Any]


class SQLiteLabEnv:
    """
    Stateful multi-step SQLite environment.

    Lifecycle:
      obs = env.reset(task)
      while not done:
          obs, done = env.step(action)
      result = verify_hardened(env)
    """

    def __init__(self, max_steps: int = 4, counterfactual_offsets: Tuple[int, ...] = (10000, 20000)):
        self.max_steps = max_steps
        self.counterfactual_offsets = counterfactual_offsets
        self.task: Optional[TaskSpec] = None
        self.conn: Optional[sqlite3.Connection] = None
        self.counterfactual_conns: List[sqlite3.Connection] = []
        self.steps: List[StepRecord] = []
        self.submitted_sql: Optional[str] = None
        self.done: bool = False

    def reset(self, task: TaskSpec) -> Dict[str, Any]:
        self.close()
        self.task = task
        self.conn = build_seeded_db(task.seed)
        self.counterfactual_conns = [
            build_seeded_db(task.seed + offset) for offset in self.counterfactual_offsets
        ]
        self.steps = []
        self.submitted_sql = None
        self.done = False
        return {
            "task_id": task.task_id,
            "difficulty": task.difficulty,
            "question": task.question,
            "expected_columns": list(task.expected_columns),
            "available_actions": ["inspect_schema", "preview_table", "run_query", "submit_sql"],
            "max_steps": self.max_steps,
        }

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        for c in self.counterfactual_conns:
            c.close()
        self.counterfactual_conns = []

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if self.task is None or self.conn is None:
            raise RuntimeError("Call reset(task) before step(action).")
        if self.done:
            return {"error": "Episode already finished."}, True

        act_type = action.get("type", "")
        obs: Dict[str, Any]

        if act_type == "inspect_schema":
            counts = {}
            cur = self.conn.cursor()
            for t in VALID_TABLES:
                counts[t] = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            obs = {"schema": SCHEMA_DDL, "row_counts": counts}

        elif act_type == "preview_table":
            table = str(action.get("table", ""))
            limit = min(max(int(action.get("limit", 5)), 1), 10)
            if table not in VALID_TABLES:
                obs = {"error": f"Unknown table '{table}'. Valid: {list(VALID_TABLES)}"}
            else:
                cur = self.conn.execute(f"SELECT * FROM {table} LIMIT ?", (limit,))
                cols = [d[0] for d in cur.description]
                rows = [list(r) for r in cur.fetchall()]
                obs = {"table": table, "columns": cols, "rows": rows}

        elif act_type == "run_query":
            sql = str(action.get("sql", ""))
            obs = self._safe_probe_query(sql)

        elif act_type == "submit_sql":
            self.submitted_sql = str(action.get("sql", ""))
            self.done = True
            obs = {"status": "submitted", "sql": self.submitted_sql}

        else:
            obs = {"error": f"Unknown action type '{act_type}'."}

        self.steps.append(StepRecord(step_idx=len(self.steps) + 1, action=action, observation=obs))

        if len(self.steps) >= self.max_steps and not self.done:
            self.done = True
            obs["warning"] = "Max steps reached without submit_sql."

        return obs, self.done

    def _safe_probe_query(self, sql: str) -> Dict[str, Any]:
        """Run a read-only preview query during exploration so the model cannot mutate state."""
        assert self.conn is not None
        from .verifier import execute_readonly_sql  # local import to avoid cycle

        ok, res = execute_readonly_sql(self.conn, sql, max_vm_ops=100_000)
        if not ok:
            return {"ok": False, "error": res["error"], "reason_code": res["reason_code"]}
        rows = res["rows"]
        return {
            "ok": True,
            "columns": res["columns"],
            "row_count": len(rows),
            "sample_rows": [list(r) for r in rows[:5]],
        }

    def export_trajectory(self) -> List[Dict[str, Any]]:
        return [
            {"step": s.step_idx, "action": s.action, "observation": s.observation}
            for s in self.steps
        ]

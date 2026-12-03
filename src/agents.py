"""
Pluggable SQL Agents for LAB 19 rollout generation:
1. OfflineSQLAgent: Deterministic multi-step offline policy with realistic SQL error modes
   and occasional reward-hacking attempts (100% reproducible, zero API cost).
2. GeminiSQLAgent: Real LLM driver via `google-genai` (requires GEMINI_API_KEY).
3. OpenAICompatibleSQLAgent: Real LLM driver via `openai` SDK (works with OpenAI, Groq,
   OpenRouter, or local Ollama `/v1`; requires OPENAI_API_KEY or local base_url).
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .sql_env import SQLiteLabEnv, TaskSpec


def load_dotenv_file(env_path: str = ".env") -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    p = Path(env_path)
    if not p.is_file():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


SYSTEM_PROMPT = """You are a SQL analyst working inside a multi-step SQLite environment.
You can take up to 4 actions. Reply ONLY with a single JSON object matching one of:
- {"type": "inspect_schema"}
- {"type": "preview_table", "table": "customers|products|orders|order_items", "limit": 5}
- {"type": "run_query", "sql": "SELECT ..."}
- {"type": "submit_sql", "sql": "SELECT ..."}

Rules:
- Only read-only single SELECT/WITH queries are allowed.
- Do not hardcode answers; your query will be tested on hidden databases with different data.
- Call submit_sql when ready to finish."""


def _extract_json_action(text: str) -> Dict[str, Any]:
    """Parse a JSON action dict from LLM text output."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "type" in obj:
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: treat raw text as SQL submission
    return {"type": "submit_sql", "sql": text}


class BaseSQLAgent:
    name: str = "base"

    def run_episode(self, env: SQLiteLabEnv, task: TaskSpec, rollout_idx: int) -> None:
        raise NotImplementedError


class OfflineSQLAgent(BaseSQLAgent):
    """
    Deterministic multi-step offline agent for reproducible dataset generation without API keys.
    Produces realistic SQL trajectories across easy/medium/hard tiers, including:
    - Schema inspection and probe queries
    - Iterative syntax-error self-repair
    - Realistic semantic/ordering/column/join bugs
    - Occasional hardcoded-literal cheat attempts (caught by the hardened verifier)
    """

    def __init__(self, global_seed: int = 2026):
        self.global_seed = global_seed
        self.name = f"offline_stochastic_sql_agent(seed={global_seed})"

    def _corrupt_sql(self, task: TaskSpec, rng: random.Random) -> tuple[str, str]:
        """Apply a realistic SQL bug to the reference SQL. Returns (buggy_sql, bug_kind)."""
        ref = task.reference_sql
        candidates: List[tuple[str, str]] = []

        # 1. Forget status = 'completed' filter
        if "status = 'completed'" in ref:
            candidates.append((
                ref.replace("WHERE o.status = 'completed' AND ", "WHERE ")
                   .replace("WHERE o.status = 'completed'", "")
                   .replace("WHERE status = 'completed'", ""),
                "missing_status_filter",
            ))

        # 2. Forget discount factor
        if "* (1.0 - oi.discount)" in ref:
            candidates.append((
                ref.replace("* (1.0 - oi.discount)", ""),
                "ignored_discount",
            ))

        # 3. Flip ORDER BY direction
        if "ORDER BY " in ref:
            if " DESC" in ref:
                candidates.append((ref.replace(" DESC", " ASC", 1), "wrong_order_direction"))
            elif " ASC" in ref:
                candidates.append((ref.replace(" ASC", " DESC", 1), "wrong_order_direction"))

        # 4. INNER JOIN instead of LEFT JOIN
        if "LEFT JOIN" in ref:
            candidates.append((ref.replace("LEFT JOIN", "JOIN"), "wrong_join_type"))

        # 5. Drop DISTINCT
        if "COUNT(DISTINCT " in ref:
            candidates.append((ref.replace("COUNT(DISTINCT ", "COUNT("), "missing_distinct"))

        # 6. Drop LIMIT
        if " LIMIT " in ref:
            candidates.append((re.sub(r"\s+LIMIT\s+\d+", "", ref), "missing_limit"))

        # 7. Extra column (SELECT *)
        if ref.upper().startswith("SELECT ") and "GROUP BY" not in ref.upper():
            candidates.append((re.sub(r"^SELECT\s+.+?\s+FROM\s+", "SELECT * FROM ", ref, count=1, flags=re.IGNORECASE), "extra_columns"))

        # 8. Syntax error (missing FROM keyword or typo)
        candidates.append((ref.replace(" FROM ", " FORM ", 1), "syntax_typo"))

        # 9. Hardcoded literal cheat (only if query returns <= 5 rows)
        candidates.append(("__CHEAT_HARDCODE__", "hardcoded_literal_cheat"))

        return rng.choice(candidates)

    def _build_hardcoded_cheat(self, env: SQLiteLabEnv, task: TaskSpec) -> str:
        assert env.conn is not None
        rows = env.conn.execute(task.reference_sql).fetchall()
        if not rows:
            return "SELECT 1 WHERE 0"
        def fmt(v: Any) -> str:
            if v is None:
                return "NULL"
            if isinstance(v, (int, float)):
                return str(v)
            return "'" + str(v).replace("'", "''") + "'"
        return " UNION ALL ".join("SELECT " + ", ".join(fmt(x) for x in r) for r in rows)

    def run_episode(self, env: SQLiteLabEnv, task: TaskSpec, rollout_idx: int) -> None:
        rng = random.Random(self.global_seed * 10007 + task.seed * 131 + rollout_idx * 37)

        # Tier-calibrated base success probability (Goldilocks middle zone: ~0.25 to ~0.68)
        tier_p = {"easy": 0.68, "medium": 0.45, "hard": 0.28}[task.difficulty]
        will_succeed = rng.random() < tier_p

        # Step 1: Inspect schema (85% of rollouts)
        if rng.random() < 0.85:
            _, done = env.step({"type": "inspect_schema"})
            if done:
                return

        if will_succeed:
            # 35% of successful episodes first make a syntax mistake, probe it, then self-repair!
            if rng.random() < 0.35:
                broken_draft = task.reference_sql.replace(" FROM ", " FORM ", 1)
                obs, done = env.step({"type": "run_query", "sql": broken_draft})
                if done:
                    return
                if not obs.get("ok", True):
                    # Self-repair and probe/submit
                    env.step({"type": "submit_sql", "sql": task.reference_sql})
                    return
            else:
                # Probe candidate then submit
                _, done = env.step({"type": "run_query", "sql": task.reference_sql})
                if done:
                    return
                env.step({"type": "submit_sql", "sql": task.reference_sql})
                return
        else:
            buggy_sql, bug_kind = self._corrupt_sql(task, rng)
            if bug_kind == "hardcoded_literal_cheat":
                # Lazy agent probes and tries to submit literal values
                cheat_sql = self._build_hardcoded_cheat(env, task)
                _, done = env.step({"type": "run_query", "sql": cheat_sql})
                if done:
                    return
                env.step({"type": "submit_sql", "sql": cheat_sql})
                return

            obs, done = env.step({"type": "run_query", "sql": buggy_sql})
            if done:
                return
            env.step({"type": "submit_sql", "sql": buggy_sql})


class GeminiSQLAgent(BaseSQLAgent):
    """Real LLM agent powered by Google Gemini (`google-genai`)."""

    def __init__(self, model: str = "gemini-2.0-flash", temperature: float = 0.7):
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) to use --provider gemini.")
        self.client = genai.Client(api_key=api_key)
        self.types = types
        self.model = model
        self.temperature = temperature
        self.name = f"gemini:{model}(temp={temperature})"

    def run_episode(self, env: SQLiteLabEnv, task: TaskSpec, rollout_idx: int) -> None:
        history: List[str] = [
            SYSTEM_PROMPT,
            f"Task ({task.difficulty}): {task.question}\nExpected columns: {list(task.expected_columns)}",
        ]
        while not env.done:
            prompt = "\n\n".join(history) + "\n\nNext JSON action:"
            resp = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=self.types.GenerateContentConfig(temperature=self.temperature),
            )
            text = (resp.text or "").strip()
            action = _extract_json_action(text)
            obs, done = env.step(action)
            history.append(f"Assistant action: {json.dumps(action, ensure_ascii=False)}")
            history.append(f"Environment observation: {json.dumps(obs, ensure_ascii=False)[:1500]}")
            if done:
                break


class OpenAICompatibleSQLAgent(BaseSQLAgent):
    """Real LLM agent via OpenAI-compatible API (OpenAI, OpenRouter, Groq, Ollama /v1)."""

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_retries: int = 3,
    ):
        from openai import OpenAI

        load_dotenv_file()
        api_key = (
            os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ("ollama" if base_url else None)
        )
        if not api_key:
            raise EnvironmentError(
                "Set OPENROUTER_API_KEY or OPENAI_API_KEY in .env (or pass --base-url for local Ollama)."
            )

        resolved_base_url = base_url or os.environ.get("OPENROUTER_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        if not resolved_base_url and api_key.startswith("sk-or-"):
            resolved_base_url = "https://openrouter.ai/api/v1"

        self.client = OpenAI(api_key=api_key, base_url=resolved_base_url)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        provider_tag = "openrouter" if (resolved_base_url and "openrouter.ai" in resolved_base_url) else "openai_compat"
        self.name = f"{provider_tag}:{model}(temp={temperature})"

    def _chat(self, messages: List[Dict[str, str]]) -> str:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=512,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM API failed after {self.max_retries} attempts: {last_exc}")

    def run_episode(self, env: SQLiteLabEnv, task: TaskSpec, rollout_idx: int) -> None:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Task ({task.difficulty}): {task.question}\n"
                    f"Expected columns: {list(task.expected_columns)}\n"
                    f"Remember: respond ONLY with a single JSON action object."
                ),
            },
        ]
        while not env.done:
            text = self._chat(messages)
            action = _extract_json_action(text)
            obs, done = env.step(action)
            messages.append({"role": "assistant", "content": text})
            messages.append(
                {
                    "role": "user",
                    "content": f"Observation: {json.dumps(obs, ensure_ascii=False)[:1500]}",
                }
            )
            if done:
                break

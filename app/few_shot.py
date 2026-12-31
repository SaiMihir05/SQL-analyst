"""Few-shot SQL example retriever.

Retrieves the most relevant verified (question -> SQL) pairs for a user's
question so the SQL generator sees concrete dialect patterns (CTEs, window
functions, date formatting, percentage calculations) without bloating the prompt.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from app.schema_rag import tokenize


@dataclass(frozen=True)
class SQLExample:
    question: str
    sql: str


DEFAULT_EXAMPLES: tuple[SQLExample, ...] = (
    SQLExample(
        question="Monthly revenue trend for delivered orders in 2025",
        sql=(
            "SELECT strftime('%Y-%m', o.order_date) AS month, "
            "ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue "
            "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
            "WHERE o.status = 'delivered' AND o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01' "
            "GROUP BY month ORDER BY month"
        ),
    ),
    SQLExample(
        question="Cancellation rate percentage by payment method",
        sql=(
            "SELECT payment_method, "
            "ROUND(100.0 * SUM(status = 'cancelled') / COUNT(*), 2) AS cancellation_rate_pct "
            "FROM orders GROUP BY payment_method ORDER BY cancellation_rate_pct DESC"
        ),
    ),
    SQLExample(
        question="Which product category has the highest gross profit margin?",
        sql=(
            "SELECT p.category, "
            "ROUND(SUM(oi.quantity * (oi.unit_price - p.cost)), 2) AS gross_profit, "
            "ROUND(100.0 * SUM(oi.quantity * (oi.unit_price - p.cost)) / SUM(oi.quantity * oi.unit_price), 2) "
            "AS profit_margin_pct "
            "FROM order_items oi "
            "JOIN products p ON p.product_id = oi.product_id "
            "JOIN orders o ON o.order_id = oi.order_id "
            "WHERE o.status = 'delivered' "
            "GROUP BY p.category ORDER BY profit_margin_pct DESC"
        ),
    ),
    SQLExample(
        question="Year-over-year revenue growth percentage",
        sql=(
            "WITH yearly AS ("
            "SELECT strftime('%Y', o.order_date) AS year, "
            "ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue "
            "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
            "WHERE o.status = 'delivered' GROUP BY year"
            ") "
            "SELECT year, revenue, "
            "ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY year)) "
            "/ LAG(revenue) OVER (ORDER BY year), 2) AS yoy_growth_pct "
            "FROM yearly ORDER BY year"
        ),
    ),
    SQLExample(
        question="Top 5 customers by total spend on delivered orders",
        sql=(
            "SELECT c.name, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_spend "
            "FROM customers c "
            "JOIN orders o ON o.customer_id = c.customer_id "
            "JOIN order_items oi ON oi.order_id = o.order_id "
            "WHERE o.status = 'delivered' "
            "GROUP BY c.customer_id ORDER BY total_spend DESC LIMIT 5"
        ),
    ),
    SQLExample(
        question="Average order value comparing prime and non-prime customers",
        sql=(
            "WITH order_totals AS ("
            "SELECT o.order_id, c.is_prime, SUM(oi.quantity * oi.unit_price) AS order_total "
            "FROM orders o "
            "JOIN customers c ON c.customer_id = o.customer_id "
            "JOIN order_items oi ON oi.order_id = o.order_id "
            "WHERE o.status = 'delivered' GROUP BY o.order_id, c.is_prime"
            ") "
            "SELECT is_prime, ROUND(AVG(order_total), 2) AS avg_order_value "
            "FROM order_totals GROUP BY is_prime"
        ),
    ),
    SQLExample(
        question="How many customers have never placed an order?",
        sql="SELECT COUNT(*) AS customers_without_orders FROM customers WHERE customer_id NOT IN "
        "(SELECT customer_id FROM orders)",
    ),
)


class FewShotRetriever:
    """Rank verified question -> SQL examples using BM25 over question tokens."""

    def __init__(self, examples: tuple[SQLExample, ...] | list[SQLExample] = DEFAULT_EXAMPLES, *, top_k: int = 3):
        self.examples = list(examples)
        self.top_k = top_k
        self._docs: list[Counter[str]] = [Counter(tokenize(ex.question)) for ex in self.examples]
        self._df: Counter[str] = Counter()
        for doc in self._docs:
            for term in doc:
                self._df[term] += 1
        self._avg_len = sum(sum(d.values()) for d in self._docs) / max(len(self._docs), 1) or 1.0

    def retrieve(self, question: str) -> list[SQLExample]:
        """Return up to `top_k` examples relevant to `question`."""
        q_tokens = tokenize(question)
        if not q_tokens or not self.examples:
            return []

        n_docs = len(self.examples)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for idx, doc in enumerate(self._docs):
            dl = sum(doc.values())
            score = 0.0
            for term in q_tokens:
                tf = doc.get(term, 0)
                if not tf:
                    continue
                df = self._df[term]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * dl / self._avg_len)
                score += idf * (tf * (k1 + 1.0)) / max(denom, 1e-9)
            if score > 0:
                scored.append((score, idx))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self.examples[idx] for _, idx in scored[: self.top_k]]

    def format_examples(self, question: str) -> str:
        """Render retrieved examples as a compact prompt section (empty if none match)."""
        hits = self.retrieve(question)
        if not hits:
            return ""
        blocks = [f"Q: {ex.question}\n```sql\n{ex.sql}\n```" for ex in hits]
        return "\n\nSIMILAR VERIFIED EXAMPLES\n-------------------------\n" + "\n\n".join(blocks)

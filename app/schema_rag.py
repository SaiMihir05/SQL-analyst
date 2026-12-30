"""Lightweight Schema RAG for large databases (100+ tables).

When a database has more than `threshold` tables, sending every table + sample
rows in the SQL prompt wastes tokens and lowers accuracy. This retriever ranks
tables with Okapi BM25 (table names, columns, and sample values), then expands
1 hop along foreign keys so join paths stay intact — with zero external deps.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from app.db import Database

_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "count", "did", "do",
    "each", "for", "from", "get", "give", "has", "have", "how", "in", "is", "it",
    "last", "list", "many", "me", "more", "most", "my", "no", "not", "of", "on",
    "or", "our", "per", "show", "some", "tell", "than", "that", "the", "their",
    "there", "this", "to", "top", "total", "was", "we", "were", "what", "when",
    "where", "which", "who", "with",
})

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def _stem(token: str) -> str:
    """Minimal plural stemmer suitable for SQL table/column identifiers."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("es") and token[-3] in "sxzho":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Split text/identifiers (snake_case, camelCase) into normalized stems."""
    split = _CAMEL_RE.sub(r"\1 \2", text)
    tokens = []
    for raw in _TOKEN_RE.findall(split):
        tok = raw.lower()
        if len(tok) <= 1 or tok in _STOP_WORDS:
            continue
        tokens.append(_stem(tok))
    return tokens


class SchemaRetriever:
    """BM25 + foreign-key-expansion retriever over a Database's tables."""

    def __init__(
        self,
        db: Database,
        *,
        threshold: int = 10,
        top_k: int = 8,
        max_tables: int = 12,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.db = db
        self.threshold = threshold
        self.top_k = top_k
        self.max_tables = max(max_tables, top_k)
        self.k1 = k1
        self.b = b

        self._meta: dict[str, dict[str, Any]] = {}
        self._docs: dict[str, Counter[str]] = {}
        self._doc_len: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._table_tokens: dict[str, set[str]] = {}
        self._reverse_fks: dict[str, set[str]] = {}
        self._avg_len: float = 1.0
        self._indexed = False

    def _build_index(self) -> None:
        if self._indexed:
            return
        meta = self.db.table_metadata
        self._meta = meta
        self._reverse_fks = {t: set() for t in meta}

        for table, info in meta.items():
            name_toks = tokenize(table)
            col_toks = tokenize(" ".join(info["columns"]))
            fk_toks = tokenize(" ".join(info["referred_tables"]))
            sample_toks = tokenize(
                " ".join(str(v)[:40] for row in info["sample_rows"] for v in row if v is not None)
            )[:40]

            # Boost table names (3x) and column names (2x) over sample values.
            weighted = (name_toks * 3) + (col_toks * 2) + fk_toks + sample_toks
            counts = Counter(weighted)
            self._docs[table] = counts
            self._doc_len[table] = sum(counts.values())
            self._table_tokens[table] = set(name_toks)
            for term in counts:
                self._df[term] += 1

            for ref in info["referred_tables"]:
                if ref in self._reverse_fks:
                    self._reverse_fks[ref].add(table)

        n_docs = len(self._docs)
        self._avg_len = sum(self._doc_len.values()) / max(n_docs, 1) or 1.0
        self._indexed = True

    def _bm25(self, table: str, query_tokens: list[str], n_docs: int) -> float:
        counts = self._docs[table]
        dl = self._doc_len[table]
        score = 0.0
        for term in query_tokens:
            tf = counts.get(term, 0)
            if not tf:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avg_len)
            score += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)
        return score

    def select_tables(self, question: str) -> list[str]:
        """Return the most relevant table names for `question` (plus FK neighbors)."""
        table_names = self.db.table_names
        if len(table_names) <= self.threshold:
            return list(table_names)

        self._build_index()
        query_tokens = tokenize(question)
        if not query_tokens:
            return list(table_names[: self.top_k])

        n_docs = len(self._docs)
        q_set = set(query_tokens)
        scored: list[tuple[float, str]] = []
        for table in table_names:
            score = self._bm25(table, query_tokens, n_docs)
            # Bonus for exact table-name token overlap.
            name_overlap = len(q_set & self._table_tokens[table])
            if name_overlap:
                score += 1.5 * name_overlap
            scored.append((score, table))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        positive = [t for s, t in scored if s > 0]
        if not positive:
            return list(table_names[: self.top_k])

        selected = list(positive[: self.top_k])
        selected_set = set(selected)

        # Expand 1 hop along outgoing FKs first (most critical for JOINs),
        # then incoming FKs if budget allows.
        for seed in list(selected):
            for ref in self._meta[seed]["referred_tables"]:
                if len(selected) >= self.max_tables:
                    return selected
                if ref not in selected_set and ref in self._meta:
                    selected.append(ref)
                    selected_set.add(ref)

        for seed in list(selected[: self.top_k]):
            for child in sorted(self._reverse_fks.get(seed, ())):
                if len(selected) >= self.max_tables:
                    return selected
                if child not in selected_set and child in self._meta:
                    selected.append(child)
                    selected_set.add(child)

        return selected

    def retrieve_schema(self, question: str) -> str:
        """Return the formatted schema string for the selected tables."""
        selected = self.select_tables(question)
        return self.db.schema_for_tables(selected)

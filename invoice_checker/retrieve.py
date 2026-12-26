"""Clause search: keyword (BM25), meaning (embeddings) and both combined.

Clauses and their vectors live in DuckDB. A search always stays inside one customer's
contract, because the right clause from the wrong contract is a wrong answer.
"""
import json
import math
import os
import re
import urllib.request
from collections import Counter

import duckdb


def split_clauses(text: str) -> list[tuple[str, str]]:
    """One chunk per numbered clause, so that a result can be cited by its number."""
    parts = re.split(r"^(A?\d+)\. (?=[A-Z])", text, flags=re.M)
    return [(cid, re.sub(r"\n+AMENDMENT NO\..*", "", body, flags=re.S).strip()) for cid, body in zip(parts[1::2], parts[2::2])]


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+|\d[\d,.]*", text.lower()):
        for end in ("ing", "ed", "es", "s"):  # crude stemming: "charged" and "charges" should meet
            if w.endswith(end) and len(w) - len(end) >= 4:
                w = w[: -len(end)]
                break
        out.append(w)
    return out


class Embedder:
    """Any /v1/embeddings server. nomic-embed-text wants a prefix that says which side a text is on."""

    def __init__(self, url=None, model=None):
        self.url = (url or os.environ.get("EMBED_URL", "http://localhost:8082")).rstrip("/")
        self.model = model or os.environ.get("EMBED_MODEL", "nomic-embed-text")

    def __call__(self, texts: list[str], kind: str) -> list[list[float]]:
        body = {"model": self.model, "input": [f"search_{kind}: {t}" for t in texts]}
        req = urllib.request.Request(f"{self.url}/v1/embeddings", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.load(r)["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]


class ClauseIndex:
    def __init__(self, contracts: dict[str, str], embed=None):
        self.embed = embed
        self.clauses = {c: split_clauses(t) for c, t in contracts.items()}
        if embed:
            rows = [(c, i, b) for c, cl in self.clauses.items() for i, b in cl]
            vectors = [v for k in range(0, len(rows), 64) for v in embed([b for *_, b in rows[k:k + 64]], "document")]
            self.db = duckdb.connect()
            self.db.execute(f"CREATE TABLE clauses (customer_id TEXT, clause_id TEXT, vector FLOAT[{len(vectors[0])}])")
            self.db.executemany("INSERT INTO clauses VALUES (?, ?, ?)", [(c, i, v) for (c, i, _), v in zip(rows, vectors)])

    def bm25(self, customer_id: str, query: str) -> list[str]:
        docs = {i: Counter(words(b)) for i, b in self.clauses[customer_id]}
        avg = sum(d.total() for d in docs.values()) / len(docs)
        scores = dict.fromkeys(docs, 0.0)
        for w in set(words(query)):
            n = sum(w in d for d in docs.values())
            idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
            for i, d in docs.items():
                scores[i] += idf * d[w] * 2.5 / (d[w] + 1.5 * (0.25 + 0.75 * d.total() / avg))
        return sorted(docs, key=lambda i: -scores[i])

    def by_meaning(self, customer_id: str, query: str) -> list[str]:
        v = self.embed([query], "query")[0]
        return [r[0] for r in self.db.cursor().execute(
            f"SELECT clause_id FROM clauses WHERE customer_id = ? ORDER BY array_cosine_similarity(vector, ?::FLOAT[{len(v)}]) DESC",
            [customer_id, v]).fetchall()]

    def hybrid(self, customer_id: str, query: str) -> list[str]:
        """Reciprocal rank fusion: add 1 / (60 + rank) from each list."""
        score = Counter()
        for ranking in (self.bm25(customer_id, query), self.by_meaning(customer_id, query)):
            for rank, i in enumerate(ranking, 1):
                score[i] += 1 / (60 + rank)
        return [i for i, _ in score.most_common()]

    def search(self, customer_id: str, query: str, k=3) -> list[tuple[str, str]]:
        # On the dev set, embeddings alone beat the combination, so they are the default (see README).
        ranked = (self.by_meaning if self.embed else self.bm25)(customer_id, query)
        text = dict(self.clauses[customer_id])
        return [(i, text[i]) for i in ranked[:k]]

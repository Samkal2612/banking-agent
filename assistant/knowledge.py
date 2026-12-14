"""Tiny, dependency-free retrieval over the FAQ knowledge base (BM25).

Why BM25 here: zero setup, deterministic and fully explainable. Production would use
Mistral embeddings (mistral-embed) with hybrid search (BM25 + vectors), a reranker, document
versioning/freshness and per-document access rights.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from assistant import config
from assistant.guardrails import normalize

STOPWORDS = set("""le la les un une des de du d l a au aux et ou en est sont pour par sur dans avec
ce ces cette mon ma mes ton ta tes son sa ses votre vos notre nos je tu il elle on nous vous ils
elles que qui quoi quel quelle quels quelles comment combien ne pas plus se y qu est-ce the an of
to is are what how my do i""".split())


def tokenize(text: str) -> list[str]:
    """Accent-free lowercase words, stopwords removed, naive plural stripping ('frais' ~ 'frai')."""
    tokens = re.findall(r"[a-z0-9]+", normalize(text))
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t
            for t in tokens if t not in STOPWORDS and len(t) > 1]


@dataclass
class FAQEntry:
    title: str
    content: str


class KnowledgeBase:
    def __init__(self, path: Path = config.DATA_DIR / "faq.md", k1: float = 1.5, b: float = 0.75):
        self.entries = self._parse(Path(path).read_text(encoding="utf-8"))
        # Titles are phrased like customer questions, so they are indexed twice (more weight).
        self._docs = [Counter(tokenize(f"{e.title} {e.title} {e.content}")) for e in self.entries]
        self._lengths = [sum(doc.values()) for doc in self._docs]
        self._avg_len = sum(self._lengths) / len(self._lengths)
        n = len(self._docs)
        df = Counter(term for doc in self._docs for term in doc)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    @staticmethod
    def _parse(markdown: str) -> list[FAQEntry]:
        """One entry per '## ' section; the section heading is the source title."""
        entries = []
        for block in re.split(r"^## ", markdown, flags=re.M)[1:]:
            title, _, body = block.partition("\n")
            entries.append(FAQEntry(title.strip(), body.strip()))
        return entries

    def _score(self, query_terms: list[str], i: int) -> float:
        doc, norm = self._docs[i], 1 - self.b + self.b * self._lengths[i] / self._avg_len
        return sum(self._idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + self.k1 * norm)
                   for t in query_terms if t in doc)

    def search(self, query: str, k: int = config.FAQ_TOP_K) -> list[dict]:
        terms = tokenize(query)
        scored = [(self._score(terms, i), e) for i, e in enumerate(self.entries)]
        scored = sorted((s for s in scored if s[0] > 0), key=lambda s: s[0], reverse=True)[:k]
        return [{"source": e.title, "content": e.content, "score": round(s, 2)} for s, e in scored]

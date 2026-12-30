"""Hybrid BM25 + TF-IDF retrieval over chunked documents (stdlib only)."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the is are was were be been to of in on for and or with at by from "
    "what how when where who why do does did can could should i you we it "
    "this that these those as if then than so such into about over under".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    title: str
    text: str
    tokens: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}#{self.chunk_id}]"


def chunk_document(doc_id: str, title: str, text: str, max_words: int = 60) -> list[Chunk]:
    """Split on sentence boundaries, packing sentences up to max_words."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks: list[Chunk] = []
    buf: list[str] = []
    words = 0
    for sent in sentences:
        n = len(sent.split())
        if buf and words + n > max_words:
            chunks.append(_make(doc_id, title, len(chunks), " ".join(buf)))
            buf, words = [], 0
        buf.append(sent)
        words += n
    if buf:
        chunks.append(_make(doc_id, title, len(chunks), " ".join(buf)))
    return chunks


def _make(doc_id: str, title: str, idx: int, text: str) -> Chunk:
    return Chunk(doc_id=doc_id, chunk_id=f"c{idx}", title=title, text=text,
                 tokens=tokenize(title + " " + text))


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25: float
    tfidf: float


class HybridIndex:
    """BM25 (lexical, exact-term) fused with TF-IDF cosine via normalised sum."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75,
                 bm25_weight: float = 0.6):
        if not chunks:
            raise ValueError("index needs at least one chunk")
        self.chunks = chunks
        self.k1, self.b, self.w = k1, b, bm25_weight
        self.tf = [Counter(c.tokens) for c in chunks]
        self.doc_len = [max(len(c.tokens), 1) for c in chunks]
        self.avg_len = sum(self.doc_len) / len(chunks)
        df: Counter[str] = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.vectors = [self._tfidf_vec(counts) for counts in self.tf]

    def _tfidf_vec(self, counts: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def _bm25(self, query_terms: list[str], i: int) -> float:
        score = 0.0
        for t in query_terms:
            f = self.tf[i].get(t, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
            score += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
        return score

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        terms = tokenize(query)
        if not terms:
            return []
        qvec = self._tfidf_vec(Counter(terms))
        raw = []
        for i, chunk in enumerate(self.chunks):
            bm = self._bm25(terms, i)
            cos = sum(qvec.get(t, 0.0) * v for t, v in self.vectors[i].items())
            raw.append((chunk, bm, cos))
        max_bm = max((bm for _, bm, _ in raw), default=0.0) or 1.0
        scored = [
            ScoredChunk(chunk=c, bm25=bm, tfidf=cos,
                        score=self.w * (bm / max_bm) + (1 - self.w) * cos)
            for c, bm, cos in raw
        ]
        scored = [s for s in scored if s.score > 0]
        scored.sort(key=lambda s: (-s.score, s.chunk.doc_id, s.chunk.chunk_id))
        return scored[:top_k]

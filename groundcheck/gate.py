"""Answer synthesis + claim-level grounding gate.

The gate is the point of this project: a RAG answer is only released when
every claim in it is supported by the chunk it cites. Unsupported claims,
numbers that do not appear in the source, and low-confidence retrieval all
cause abstention instead of a confident-sounding hallucination.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retrieval import Chunk, HybridIndex, ScoredChunk, tokenize

INJECTION_PATTERNS = [
    re.compile(p, re.I) for p in (
        r"ignore (all )?(previous|prior|above) instructions",
        r"disregard (the )?(system|previous)",
        r"you are now (a|an|in)\b",
        r"reveal (your )?(system prompt|instructions|api key)",
        r"send (the )?(password|secret|token)s? to",
        r"exfiltrate",
    )
]

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")


def is_injection(text: str) -> bool:
    return any(p.search(text) for p in INJECTION_PATTERNS)


@dataclass
class Claim:
    text: str
    citation: str
    support: float          # fraction of claim content tokens present in source
    numbers_ok: bool        # every number in the claim appears in the source
    supported: bool


@dataclass
class Answer:
    query: str
    text: str
    claims: list[Claim] = field(default_factory=list)
    sources: list[ScoredChunk] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    abstained: bool = False
    reason: str = ""

    @property
    def faithfulness(self) -> float:
        if not self.claims:
            return 1.0
        return sum(c.supported for c in self.claims) / len(self.claims)


def verify_claim(claim_text: str, source: Chunk, min_support: float = 0.6) -> Claim:
    claim_tokens = set(tokenize(claim_text))
    source_tokens = set(source.tokens)
    support = (len(claim_tokens & source_tokens) / len(claim_tokens)) if claim_tokens else 1.0
    source_numbers = set(NUMBER_RE.findall(source.text))
    numbers_ok = all(n in source_numbers for n in NUMBER_RE.findall(claim_text))
    return Claim(text=claim_text, citation=source.citation, support=round(support, 4),
                 numbers_ok=numbers_ok,
                 supported=support >= min_support and numbers_ok)


def verify_answer(claims: list[tuple[str, Chunk]], min_support: float = 0.6) -> list[Claim]:
    """Verify externally-produced (e.g. LLM) claims against their cited chunks."""
    return [verify_claim(text, src, min_support) for text, src in claims]


class GroundingGate:
    def __init__(self, index: HybridIndex, min_score: float = 0.18,
                 min_coverage: float = 0.34, min_support: float = 0.6,
                 top_k: int = 4, max_claims: int = 3):
        self.index = index
        self.min_score = min_score
        self.min_coverage = min_coverage
        self.min_support = min_support
        self.top_k = top_k
        self.max_claims = max_claims

    def answer(self, query: str) -> Answer:
        hits = self.index.search(query, top_k=self.top_k)
        clean, quarantined = [], []
        for h in hits:
            if is_injection(h.chunk.text):
                # Quarantine at sentence level: drop injected sentences,
                # keep the legitimate remainder of the chunk usable.
                kept = [s.strip() for s in re.split(r"(?<=[.!?])\s+", h.chunk.text)
                        if s.strip() and not is_injection(s)]
                quarantined.append(h)
                if kept:
                    safe = Chunk(doc_id=h.chunk.doc_id, chunk_id=h.chunk.chunk_id,
                                 title=h.chunk.title, text=" ".join(kept),
                                 tokens=tokenize(h.chunk.title + " " + " ".join(kept)))
                    clean.append(ScoredChunk(chunk=safe, score=h.score,
                                             bm25=h.bm25, tfidf=h.tfidf))
            else:
                clean.append(h)
        ans = Answer(query=query, text="", sources=clean,
                     quarantined=[h.chunk.citation for h in quarantined])
        # Absolute confidence, not just rank: the best chunk must actually
        # cover a meaningful share of the query's content terms. (Normalised
        # BM25 alone always crowns a winner, even for nonsense queries.)
        query_terms = set(tokenize(query))
        coverage = 0.0
        if clean and query_terms:
            coverage = len(query_terms & set(clean[0].chunk.tokens)) / len(query_terms)
        if not clean or clean[0].score < self.min_score or coverage < self.min_coverage:
            ans.abstained = True
            ans.reason = (f"best chunk covered {coverage:.0%} of query terms "
                          f"(need {self.min_coverage:.0%}); abstaining instead of guessing")
            ans.text = "I don't have a reliable source for that in the indexed documents."
            return ans

        picked: list[tuple[str, Chunk]] = []
        seen_docs: set[str] = set()
        for hit in clean:
            if hit.score < 0.6 * clean[0].score:
                continue  # weak matches dilute the answer; leave them out
            if hit.chunk.doc_id in seen_docs and len(picked) >= 1:
                continue
            best_sent, best_overlap = None, 0
            for sent in re.split(r"(?<=[.!?])\s+", hit.chunk.text):
                sent = sent.strip()
                if not sent:
                    continue
                overlap = sum(self.index.idf.get(t, 1.0)
                              for t in query_terms & set(tokenize(sent)))
                if overlap > best_overlap:
                    best_sent, best_overlap = sent, overlap
            if best_sent:
                picked.append((best_sent, hit.chunk))
                seen_docs.add(hit.chunk.doc_id)
            if len(picked) >= self.max_claims:
                break

        if not picked:
            ans.abstained = True
            ans.reason = "retrieved chunks contain no sentence addressing the query"
            ans.text = "I don't have a reliable source for that in the indexed documents."
            return ans

        ans.claims = verify_answer(picked, self.min_support)
        unsupported = [c for c in ans.claims if not c.supported]
        if unsupported:
            ans.abstained = True
            ans.reason = (f"{len(unsupported)} claim(s) failed grounding verification "
                          "and were withheld")
            kept = [c for c in ans.claims if c.supported]
            ans.claims = kept
            if not kept:
                ans.text = "I don't have a reliable source for that in the indexed documents."
                return ans
        ans.text = " ".join(f"{c.text} {c.citation}" for c in ans.claims)
        return ans

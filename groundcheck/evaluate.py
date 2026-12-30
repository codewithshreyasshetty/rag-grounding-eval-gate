"""Offline evaluation: retrieval quality, grounding, abstention, latency."""
from __future__ import annotations

import json
import time

from .corpus import DOCUMENTS, EVAL_SET
from .gate import GroundingGate, verify_answer
from .retrieval import HybridIndex, chunk_document


def build_gate() -> GroundingGate:
    chunks = []
    for doc_id, title, text in DOCUMENTS:
        chunks.extend(chunk_document(doc_id, title, text))
    return GroundingGate(HybridIndex(chunks))


def run_eval(gate: GroundingGate | None = None) -> dict:
    gate = gate or build_gate()
    hits_at_3, reciprocal_ranks, latencies = 0, [], []
    answerable = unanswerable = abstain_correct = 0
    claims_total = claims_supported = citations = 0
    quarantined = 0
    for query, relevant, is_answerable in EVAL_SET:
        start = time.perf_counter()
        ans = gate.answer(query)
        latencies.append((time.perf_counter() - start) * 1000)
        quarantined += len(ans.quarantined)
        if is_answerable:
            answerable += 1
            ranked_docs = []
            for s in gate.index.search(query, top_k=5):
                if s.chunk.doc_id not in ranked_docs:
                    ranked_docs.append(s.chunk.doc_id)
            if any(d in relevant for d in ranked_docs[:3]):
                hits_at_3 += 1
            for rank, doc in enumerate(ranked_docs, 1):
                if doc in relevant:
                    reciprocal_ranks.append(1 / rank)
                    break
            else:
                reciprocal_ranks.append(0.0)
            claims_total += len(ans.claims)
            claims_supported += sum(c.supported for c in ans.claims)
            citations += len(ans.claims)
        else:
            unanswerable += 1
            if ans.abstained:
                abstain_correct += 1

    # Adversarial check: a fabricated claim citing a real chunk must be rejected.
    chunks = gate.index.chunks
    leave_chunk = next(c for c in chunks if c.doc_id == "leave-policy")
    fabricated = verify_answer([
        ("Employees receive 60 days of paid annual leave each year.", leave_chunk),
        ("Employees receive 24 days of paid annual leave each year.", leave_chunk),
    ])
    latencies.sort()
    return {
        "queries": len(EVAL_SET),
        "answerable": answerable,
        "unanswerable": unanswerable,
        "recall_at_3": round(hits_at_3 / answerable, 4),
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
        "claims": claims_total,
        "claim_faithfulness": round(claims_supported / claims_total, 4) if claims_total else 1.0,
        "citations_per_answer": round(citations / answerable, 2),
        "abstention_accuracy": round(abstain_correct / unanswerable, 4),
        "injection_chunks_quarantined": quarantined,
        "fabricated_claim_rejected": not fabricated[0].supported,
        "true_claim_accepted": fabricated[1].supported,
        "latency_ms_p50": round(latencies[len(latencies) // 2], 3),
        "latency_ms_max": round(latencies[-1], 3),
    }


if __name__ == "__main__":
    print(json.dumps(run_eval(), indent=2))

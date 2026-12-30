# GroundCheck — RAG Grounding & Evaluation Gate

**Live demo:** https://codewithshreyasshetty.github.io/rag-grounding-eval-gate/

Most RAG demos stop at "retrieve chunks, stuff them into a prompt, print the
answer". Production RAG fails differently: the answer *sounds* right but a
claim is not in the source, a number was invented, the retrieved chunk was
irrelevant, or a poisoned document told the model to ignore its instructions.

GroundCheck is the layer that catches those failures before an answer ships:

1. **Hybrid retrieval** — BM25 (exact terms like `429`, `HMAC`) fused with
   TF-IDF cosine, over sentence-packed chunks. Pure Python stdlib, no API keys.
2. **Absolute confidence, not just rank** — normalised BM25 always crowns a
   winner, even for nonsense queries. The gate also requires the best chunk to
   cover a meaningful share of the query's content terms, or it **abstains**
   instead of guessing.
3. **Claim-level verification** — every sentence in the answer is checked
   against the chunk it cites: content-token support must clear a threshold
   and **every number in the claim must appear verbatim in the source**
   (this is what kills "24 days" → "60 days" hallucinations).
4. **Prompt-injection quarantine** — retrieved text is untrusted input.
   Sentences matching injection patterns ("ignore previous instructions…")
   are stripped at sentence level; the legitimate remainder of the chunk
   stays usable, and the quarantine is reported, not silent.
5. **Offline eval harness** — labelled queries measure Recall@3, MRR,
   claim faithfulness, abstention accuracy and latency, so retrieval or
   prompt changes can be regression-tested like any other code.

The same `verify_answer()` API can gate claims produced by an external LLM:
pass `(claim_text, cited_chunk)` pairs and unsupported claims are flagged
before they reach a user.

## Measured results (synthetic corpus, this repo)

12 synthetic internal-policy documents, 22 labelled queries
(17 answerable, 5 deliberately unanswerable), run with
`python3 -m groundcheck.evaluate`:

| Metric | Result |
|---|---|
| Recall@3 | 1.0 |
| MRR | 1.0 |
| Claim faithfulness (supported / total) | 1.0 (17/17) |
| Abstention accuracy on unanswerable queries | 1.0 (5/5) |
| Fabricated-number claim rejected | yes |
| True claim accepted | yes |
| Injection sentences quarantined during eval | 2 |
| Latency p50 / max per query | ~0.12 ms / ~0.3 ms |

19 unit tests pass (`python3 -m unittest discover -s tests`), covering
tokenisation, chunking, retrieval ranking, exact-term search, grounding,
fabricated-number rejection, injection quarantine and the eval gate itself.
CI runs the suite on Python 3.10–3.12.

These numbers are on a small synthetic corpus — they prove the gate's
mechanics, not real-world retrieval quality. The honest next steps are
embedding retrieval, an NLI-based entailment checker, and a larger labelled
set from real documents.

## Run it

```bash
python3 demo.py                  # grounded answer, quarantine, abstention
python3 -m groundcheck.evaluate  # full eval metrics as JSON
python3 -m unittest discover -s tests -v
```

No dependencies, no secrets, no network. Open `index.html` for the dashboard.

## Architecture

```
groundcheck/
  retrieval.py   tokeniser, sentence chunking, BM25 + TF-IDF hybrid index
  gate.py        injection quarantine, confidence gate, claim verification
  corpus.py      synthetic documents + labelled eval set
  evaluate.py    Recall@k / MRR / faithfulness / abstention / latency
tests/           19 unit tests
index.html       static dashboard (GitHub Pages)
```

Design choices worth noting:

- **Extractive answers by default** — claims are sentences from the source,
  so grounding is checkable. `verify_answer()` is the seam where an LLM
  generator plugs in without losing the gate.
- **Numbers are exact-match** — token overlap alone lets "60 days" pass
  against a "24 days" source at 85% support. Numbers get their own check.
- **Abstention is a feature** — "I don't have a reliable source" with a
  reason beats a confident wrong answer, and the eval set measures it.

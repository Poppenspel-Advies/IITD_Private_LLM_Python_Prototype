# Private LLM Case Prototype (CPU-only)

## Run
```bash
python -m unittest discover -s tests -v
python prototype.py
```

## What is real
- 28 synthetic source documents (12 fee notices across six colleges/two sessions, four bond rules, 12 noise documents).
- Hybrid lexical BM25 + character/word n-gram cosine retrieval, session-year filtering and deterministic score fusion.
- Citation IDs, abstention for unanswerable questions, numeric guard, 40-question evaluation.
- 30 synthetic doctor resumes, five job descriptions, explainable skills/specialty/experience scoring and aggregate synthetic-group fairness report.
- Unit tests for numeric guard, session filter, dataset size and maternity-gap invariance.

## What is stubbed / limitations
- No production LLM is called. The answer generator returns a retrieved synthetic source verbatim.
- Character/word n-gram cosine is a CPU-friendly dense-like proxy, not a neural multilingual embedding model.
- No PDF OCR, cross-encoder, authentication, production DPDP workflow or clinical credential verification.
- Synthetic group labels are for fairness demonstration only and are never ranking features.

## Next two weeks
Add multilingual sentence-transformer embeddings and a cross-encoder locally; ingest versioned official PDFs with OCR/table extraction; add human-reviewed 500-question golden set, adversarial numeric tests, access controls, audit logs, deletion propagation and load tests. Do not deploy until release gates in the design note pass.

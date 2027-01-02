# Architecture decision records

Why the project is built as it is: the context, the decision as numbered rules, its consequences and
the alternatives. A decision that changes later gets a dated update in the same file rather than a
rewrite.

| ADR | Decides | Status |
|---|---|---|
| [0001](0001-retrieval-storage-providers-chunking.md) Retrieval storage, provider abstraction, chunking | PostgreSQL with pgvector and an exact scan, a local embedding model, own Protocols around the providers, heading-aware chunks. Updated with the measured chunk size and how to switch the embedding model | Accepted 2026-12-07 |
| [0002](0002-access-control-and-api-keys.md) Access control and API keys | Access is a condition of the SQL query, forbidden answers like missing, how keys are stored, errors that never quote the request. Updated for document updates, and why there is still no row-level security | Accepted 2026-12-08 |
| [0003](0003-answer-contract.md) Answer contract: citations, abstention, injection containment | The server verifies every quote or abstains, sources are fenced, the model has no tools, links are neutralised, `query_log` holds no text | Accepted 2026-12-14 |
| [0004](0004-evaluation-method.md) Evaluation method: corpus, golden set, metrics, run records | A committed corpus and golden set, literal grading, a cost cap, committed run records. Updated with what the first runs showed | Accepted 2026-12-18 |
| [0005](0005-provider-failures-and-budgets.md) Provider failures, retries and cost budgets | Four provider failures told apart, bounded retries, a worst-case reservation before every attempt, an unreachable database is 503. Updated with the cost and timings of 46 questions | Accepted 2026-12-21 |

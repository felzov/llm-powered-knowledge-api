# llm-powered-knowledge-api

A document-grounded knowledge API: tenants upload Markdown documents, and the API answers questions
only from documents the caller is allowed to read, with citations the server has verified against
the retrieved text, or abstains when the documents do not contain the answer. Retrieval and answer
quality are measured against a versioned golden set.

The goal is explicit, tested behaviour on the risky paths (access control before retrieval, prompt
injection from documents, citation correctness, provider failures, cost limits), not feature
breadth. It is a learning portfolio project, not a production service.

## Status

Phase 1 (contracts) in progress. Nothing described above is implemented yet.

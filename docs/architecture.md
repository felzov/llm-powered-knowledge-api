# Architecture

> **Built in phases 1 to 7**; phase 8 (documentation and measurements) is left. What exists: the
> contracts (answer and error shapes, the citation verifier, the provider Protocols with their
> fakes, the golden-set schema), plus the app skeleton (error handlers, the request log, `/health`
> and `/ready`), the tables for tenants, groups, keys and documents, and for chunks and their
> vectors (`chunks`, `chunk_embeddings`), API-key authentication, uploading, listing, reading,
> updating and deleting documents (`/documents`), chunking and embedding each upload and update
> (with a fake embedder by default, or the local model), re-indexing for another embedding model,
> searching what the caller may read (`/search`), and asking (`/ask`: retrieval, threshold,
> prompt, verification, link escaping and `query_log`; the model always abstains unless
> `ANSWER_MODEL=anthropic` puts the real one behind retries and budgets). The "Built in" column
> says which phase builds each part. Vector storage, the embedding source and chunking are decided
> in [ADR 0001](adr/0001-retrieval-storage-providers-chunking.md): PostgreSQL with pgvector and an
> exact scan, a local embedding model, heading-aware chunks. The embedding model therefore runs
> in-process; the diagram's "Embedding provider" is that model, not a second vendor.

## Components

```mermaid
flowchart LR
    Client -->|API key| API[FastAPI routers<br/>auth, error envelope]
    API --> SVC[Services<br/>ingest, search, ask<br/>own every transaction]
    SVC --> DOM[Domain<br/>contracts, chunking,<br/>prompt, citation check]
    SVC --> DATA[Data<br/>the one ACL-filtered<br/>retrieval query]
    DATA --> PG[(PostgreSQL + pgvector<br/>documents, chunks, vectors,<br/>budgets, usage, query_log)]
    SVC --> PROV[Providers<br/>Embedder, AnswerModel<br/>Protocols]
    PROV -->|timeout, retries,<br/>token cap| EXT[Embedding provider,<br/>Anthropic API]
```

| Component | Responsibility | Built in |
|---|---|---|
| `domain/answers.py`, `domain/errors.py` | Answer, citation and error contracts | Phase 1 |
| `domain/citations.py` | Pure citation verifier | Phase 1 |
| `providers/` Protocols and fakes | The only boundary tests replace | Phase 1 |
| `api/` auth, `/documents` | API keys, upload, list, get, delete, tenant and group isolation; update (`PUT`) | Phases 2, 7 |
| `domain/chunking.py`, `data/retrieval.py`, `/search` | Heading-aware chunks; the only query that reads vectors | Phase 3 |
| `domain/prompt.py`, `services/ask.py`, `/ask` | Prompt with fenced sources, answer, verification, abstention | Phase 4 |
| `eval/` | Golden set, harness, metrics, run records | Phase 5 (schema in phase 1) |
| Retry and deadline wrapper, budgets, log audit | Provider failures, cost limits, safe logs | Phase 6 |
| Document update, re-index, isolation matrix | Lifecycle and deletion guarantees | Phase 7 |

## Asking a question

Every numbered step is a point where the request can stop (`services/ask.py`, `api/ask.py`,
`services/budget.py`). By default the app's model is a fake that always abstains, so step 5
never answers and nothing is reserved; with `ANSWER_MODEL=anthropic` the real model answers,
each attempt reserved against the tenant's budget and settled after (ADR 0005). A valid question writes
one `query_log` row once its outcome is decided, a 502 / 503 / 504 included (ids, outcome,
counts, prompt version, model, tokens; no text); a refused request, a database failure before
the answer and a cancelled request write none, and a failed write is logged and the answer still
returned.
The answer's text has
its Markdown escaped and bare addresses checked against the cited passages (ADR 0003, rule 8).

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant B as Budget
    participant R as Retrieval
    participant M as AnswerModel
    participant V as Verifier
    C->>A: POST /ask (API key, question)
    A->>A: 1. authenticate
    A->>B: 2. reserve estimated cost
    A->>R: 3. embed question, retrieve top-k<br/>WHERE tenant AND caller's groups
    R-->>A: chunks the caller may read
    A->>A: 4. best score below threshold?
    A->>M: 5. fenced sources + question
    M-->>A: structured reply
    A->>V: 6. verify each citation
    V-->>A: verified citations
    A->>B: 7. record actual cost, release reservation
    A-->>C: 200 answered or abstained
```

| # | Failure point | Outcome | Built in |
|---|---|---|---|
| 1 | Missing, malformed, unknown or revoked key | 401 `unauthorized`, one body for all four | Phase 2 |
| 2 | Budget exhausted, or no budget for the period | 429 `budget_exceeded`, no provider call | Phase 6 |
| 3 | Embedding model slow or failing | 504 `provider_timeout` / 503 `provider_unavailable` (as `/search` already answers) | Phase 3 (deadline `EMBED_TIMEOUT_S`); never retried, not budgeted (ADR 0005, local embedding costs nothing) |
| 3 | A document the caller may not read | Never retrieved: the filter is in the SQL query, not applied after it | Phase 3 |
| 4 | Nothing close enough | 200 abstained `insufficient_evidence`, no model call | Phase 4 |
| 5 | Model slow, rate-limited or down | Up to `ASK_MAX_ATTEMPTS` (3) attempts of 30 s each within `ASK_DEADLINE_S` (60 s); 503 when retries do not fit, 504 on a timeout (never retried) | Phase 6 (ADR 0005) |
| 5 | Provider refuses the request (4xx other than 408/409/429), or its reply cannot be read | 502 `provider_error`, never retried (ADR 0005) | Phase 6 |
| 5 | Model refuses, or hits the token cap | 200 abstained `refused` / `truncated` | Phase 4 |
| 5 | Reply does not match the schema | 200 abstained `invalid_model_output` | Phase 4 |
| 5 | Model says the sources do not answer it | 200 abstained `insufficient_evidence` | Phase 4 |
| 6 | No citation survives verification | 200 abstained `no_verified_citation` | Phase 4 |
| any | Database out of reach (refused, lost, no pooled connection, shutting down) | 503 `not_ready`, logged with type, SQLSTATE and frames; a slow or failing query stays 500 (ADR 0005, rule 7) | Phase 6 |
| 7 | Process dies after reserving, or settling fails | The reservation stays until the period resets or `make budget … RELEASE=1` (fail closed; documented limitation) | Phase 6 |

Errors use one envelope, `{"error": {"code": ..., "message": ...}}`. Each code has one fixed
message and the envelope refuses any other message or field, and validation errors hide their
input (`tests/unit/test_errors.py`), so an error cannot carry document text, a question or a
key. Unknown routes, wrong methods, invalid input and unexpected exceptions get the same envelope
(`tests/api/test_errors.py`); each new route adds its own cases.

## Uploading a document

Validate the bytes (size cap, UTF-8, media type), split into chunks by heading, embed the chunks,
then store the document, chunks and vectors in one transaction. If any step fails, nothing is
stored. Built in phases 2 (upload without chunks) and 3 (chunks and vectors).

The order inside the service (`services/documents.py`): a read-only check of the named groups
and of an existing copy, so a request that cannot store anything costs no embedding; then the
chunks (`domain/chunking.py`, at most `MAX_CHUNKS_PER_DOCUMENT`) are embedded outside any
transaction, so no connection is held while the embedder works; then one transaction repeats
both checks, because either can change while the embedder runs, and writes the document, its
group links, its chunks and one vector per chunk. A vector of the wrong number or size, or one
that cannot be stored, is refused before that transaction: the column has no fixed size, so a
wrong one would be stored and its chunk never found. Unless `EMBEDDER=local`, the app embeds
with the deterministic fake, whose vectors carry no meaning (§ Embedding).

The size cap is enforced while reading: the body is counted chunk by chunk and reading stops
with the chunk that crosses the cap (`api/body.py`). The caller is authenticated and the headers
are checked before the application reads the first byte of the body.

Bytes that every named group can already read are not stored again: the existing document is
returned. The named groups are the caller's own, so only a document the caller may read can
match, and the same bytes in a hidden document are stored as a new one: the answer is no
different from a first upload. A copy that lacks one of the named groups does not match
either, so the answer "already there" never means less sharing than was asked for. There is
deliberately no unique constraint on the checksum: it would make a hidden document's existence
visible as a conflict.

The queries are hand-written SQL in `data/`, run through SQLAlchemy's engine; there are no ORM
models. The migrations are the one description of the schema, and each query that decides who
may read what can be read as the statement PostgreSQL runs.

## Listing, reading and deleting documents

One SQL condition says what a caller may read: the document is in the caller's tenant and
linked to at least one of the caller's groups. The list, the single read and the delete all
use that same condition, in the statement that selects or deletes the rows (`data/documents.py`).
There is no "load, then check" step, so a document the caller may not read and a document that
does not exist are the same thing to the code, an empty result, and get the same 404. An id
that is not an id is turned into that 404 before any query.

The delete is one statement: the condition and the deletion cannot come apart, and the
document's group links go with it in the same transaction.

An update (`PUT /documents/{id}`, `DocumentService.update`) follows the upload's steps: a
read-only check, chunking and embedding outside any transaction, then one transaction. Its first
statement is an `UPDATE … WHERE` the same condition, which checks, locks the row and counts the
version up; the old chunks are deleted with their vectors of every model and the new ones stored
under the new version. A search running meanwhile reads either the old set or, after the commit,
the new one (`tests/integration/test_update.py`). The groups never change in an update.

Reads return a description, never the text. Of a document's groups, a reader is shown only
those they are in.

## Retrieving chunks

One function searches chunks and reads vectors, `retrieve_visible_chunks` (`data/retrieval.py`),
and it cannot be called without the caller. Its query applies the same condition as the document
reads (`data/visibility.py`) before it orders by cosine distance and takes the first `k`. A chunk
the caller may not read is therefore neither returned nor takes the place of one they may read,
however well it matches. A unit test reads the source and fails if another module starts to query
chunks or vectors. Its exceptions are pinned to what they read and who may import them: the
eval loader's inventory, the re-index (§ Re-indexing) and the startup count.

Only vectors of the named embedding model, with as many dimensions as the query, are compared.
PostgreSQL refuses to compare vectors of different sizes, so without that condition one wrong row
would fail every search that reaches it. The cost is that such a chunk is never found. One
without any vector for the model in use is counted in a warning at startup; one with a vector of
the wrong size is reported by nothing: the checks at upload and re-index keep those out of the
table.

`/search` (`services/search.py`) and `/ask` (`services/ask.py`, through
`retrieve_visible_passages`, the same statement with the chunk text) are its callers. It embeds the query before taking a
connection, and checks the vector first: one of another size than the embedder's would match
nothing, and the search would answer 200 with no results while the embedder is broken, so it is
answered 503 and logged instead. A caller in no group gets no results without an embedding or a
query. The request body is read by the route only after authentication, up to 16 KiB, and parsed
strictly (`domain/search.py`). Results are references and a score, never chunk text.

## Embedding

`EMBEDDER` picks the embedder at startup: `fake` (the default, so tests and CI never need the
model) or `local`, `BAAI/bge-small-en-v1.5` through fastembed (`providers/local_embedder.py`,
[ADR 0001](adr/0001-retrieval-storage-providers-chunking.md)). The local model is loaded from
`MODEL_CACHE_DIR` before the database engine is made, with downloads off; `make model` is the
only thing that downloads it. Its size is measured on a probe text at load. A missing or damaged
model, or one of another size, stops the app from starting. A model that cannot be loaded from
the cache names its cause and the fix (`make model`); one that loads but fails the probe text
stops with its cause only.

The model is CPU work, so it runs on the embedder's own single worker thread and never on the
event loop or the default thread pool. One deadline, `EMBED_TIMEOUT_S`, covers both the wait for
that thread and the model's work:

| What happens | Answer |
|---|---|
| The deadline passes | 504 `provider_timeout`; nothing is stored |
| The model raises, or a query gets other than one vector | 503 `provider_unavailable`; nothing is stored |
| A vector of the wrong number or size, `NaN`, or all zeros | 503 `provider_unavailable` (checked by the upload and search services, for any embedder) |

All three are logged without the text (a model failure by its exception's type name), and the
responses carry fixed messages, so the model's own message cannot reach one. A call that timed
out cannot be stopped: Python cannot kill a thread, so the model finishes it, and the next call
waits behind it. The chunk cap (`CHUNK_MAX_CHARS`, 1000)
keeps chunks under the model's 512-token input; it was measured with `make chunk-tokens` on
real Markdown and holds for those files, not for any text (ADR 0001, update 2026-12-13).

## Re-indexing

`EMBEDDER=<target> make reindex` (`scripts/reindex.py`, `services/reindex.py`) gives every chunk
a vector for another model beside the ones it has, while the app keeps serving. It reads the text
of every tenant's chunks, which nothing the app serves may do, so its statements are in their own
module (`data/reindex.py`), and a test fails if anything but the script reaches it.

- Chunks without a vector for the model are read in batches by id, embedded with no connection
  held, and stored in one short transaction per batch. A failed run keeps what it stored.
- Only a chunk that still exists gets a vector. One that a delete or an update is removing at
  that moment is locked by it and skipped, not waited for: waiting could deadlock with that
  request. The run ends by counting what is left and exits 3 if there is any.
- `PRUNE=<model-id>` deletes one model's vectors in batches, skipping locked rows for the same
  reason. It refuses the configured model, and any other while a chunk lacks a vector for the
  configured one.

At startup the app counts the chunks without a vector for its own model, in a task beside the
running app (`services/coverage.py`), and logs a warning if there are any. A count that fails is
logged by its error's type; shutdown cancels one still running. How to switch models is in the
README and ADR 0001 (update 2026-12-27).

## Invariants

The rules every phase keeps, and the tests that will prove them:

| Invariant | Proven by | Built in |
|---|---|---|
| Authorization before retrieval: tenant and groups are parameters of the only retrieval query | Leak test: a forbidden chunk that is the nearest match is never returned (`tests/integration/test_retrieval.py`) | Phase 3 |
| A document the caller may not read looks exactly like a missing one | Status, body bytes and headers compared for every way of being hidden or missing, for read and delete (`tests/integration/test_documents_read.py`) and update (`tests/integration/test_update_api.py`); every endpoint × another tenant, another group, no group (`tests/integration/test_isolation.py`) | Phases 2, 7 |
| The model only sees chunks the caller may read, and has no tools | Prompt and request tests against fakes | Phase 4 |
| A citation is returned only if the server verified it | Verifier unit tests; abstention when none survives | Phases 1, 4 |
| Deleted means unretrievable once the delete commits | After the delete, every endpoint answers as for a missing id, search finds only the other document, and the model is sent none of its passages; `query_log` holds ids only (`tests/integration/test_isolation.py`) | Phase 7 |
| Every provider call has a timeout, bounded retries, a token cap and a budget reservation | Fault-mode tests with fake providers | Phase 6 |
| No document text, question, prompt or key in logs, errors or `query_log` | Canary strings across the API test suite; `tests/integration/test_log_audit.py` at DEBUG over the phase 6 paths | Phase 6 (errors: phase 1) |

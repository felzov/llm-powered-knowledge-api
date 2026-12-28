# llm-powered-knowledge-api

[![CI](https://github.com/felzov/llm-powered-knowledge-api/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/felzov/llm-powered-knowledge-api/actions/workflows/ci.yml)

A document-grounded knowledge API: tenants upload Markdown documents, and the API answers questions
only from documents the caller is allowed to read, with citations the server has verified against
the retrieved text, or abstains when the documents do not contain the answer. Retrieval and answer
quality are measured against a versioned golden set.

> **Status: phase 7 of 8 (updates, deletion, re-indexing). The API authenticates API keys;
> stores, lists, describes, updates and deletes documents (`/documents`), chunking and embedding
> each upload and update (`make reindex` adds vectors for another embedding model); searches the
> documents a caller may read (`/search`); and takes questions (`/ask`), next to `/health`,
> `/ready` and FastAPI's generated documentation (`/docs`, `/redoc`, `/openapi.json`). Embedding
> uses a fake model unless the local one is switched on (below). `/ask` answers with a fake model
> that always abstains unless the real one is switched on (`ANSWER_MODEL=anthropic`), which then
> runs behind bounded retries and each tenant's budget; the evaluation runs' results are
> [below](#evaluation-results).** A portfolio project, not a
> production service. The goal is explicit, tested behaviour on the risky paths (access control
> before retrieval, prompt injection from documents, citation correctness, provider failures,
> cost limits), not feature breadth. It will not claim that hallucinations or prompt injection
> are eliminated.

**Stack:** Python 3.12+, Pydantic v2, SQLAlchemy 2 (async, asyncpg), PostgreSQL with pgvector,
FastAPI, Alembic, Docker Compose, pytest, Ruff, mypy, uv, GitHub Actions, a local embedding model
(fastembed, `bge-small-en-v1.5`) and the Anthropic SDK (`anthropic` 2.20.0). Why these, and what a spike measured
before choosing: [ADR 0001](docs/adr/0001-retrieval-storage-providers-chunking.md). Who may read
what, how API keys are stored and why errors never quote the request:
[ADR 0002](docs/adr/0002-access-control-and-api-keys.md). How answers are measured:
[ADR 0004](docs/adr/0004-evaluation-method.md). How provider failures and spending are bounded:
[ADR 0005](docs/adr/0005-provider-failures-and-budgets.md); what fails how is listed under
[Failure modes and limits](#failure-modes-and-limits). What is guaranteed, by which test, and
what is not: [guarantees](docs/guarantees.md).

## Getting started

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12) and GNU Make.

```bash
make install   # uv sync
make check     # lint, format check, mypy --strict, unit tests, as CI runs them
```

The integration tests need Docker. They run against a real PostgreSQL and touch only the
`knowledge_api_test` database:

```bash
make up                # PostgreSQL (pgvector image) on 127.0.0.1:5435
make test-integration
make down              # stops it; the data volume stays
```

To run the API against that database:

```bash
make db-migrate        # Alembic: upgrade to the latest revision
make run               # http://127.0.0.1:8000
curl http://127.0.0.1:8000/health   # 200 while the process serves HTTP
curl http://127.0.0.1:8000/ready    # 200 once the database is reachable and migrated, else 503
```

`/ready` also compares the database's migration revision with the one the code expects, so it
answers 503 until `make db-migrate` has run, and again after a deploy whose code expects a newer
revision than the database has.

Settings come from environment variables or a local `.env`; `.env.example` lists them with their
defaults. No setting is needed for the commands above.

## Uploading a document

There is no sign-up and no key endpoint: a key is issued from the command line, printed once, and
stored only as a SHA-256 hash.

```bash
KEY=$(make -s seed TENANT=acme PRINCIPAL=alice GROUPS=staff)   # creates what is missing

curl -X POST http://127.0.0.1:8000/documents \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: text/markdown" \
  -H "Document-Title: Runbook" \
  -H "Document-Groups: staff" \
  --data-binary @README.md
# 201 {"id": "...", "checksum_sha256": "...", "byte_size": ...}
# 200 with the same body if the named groups can already read a document with these bytes
```

The body is the document, stored byte for byte as sent. The title and the groups that may read
it travel in headers, not in the URL, because URLs end up in logs.

| Answer | When |
|---|---|
| 401 `unauthorized` | no key, a malformed, unknown or revoked key, or a wrong secret: one identical response |
| 413 `payload_too_large` | a body over `MAX_DOCUMENT_BYTES` (default 1 MiB, an assumption, not a measured value) |
| 413 `too_many_chunks` | a document that splits into more than `MAX_CHUNKS_PER_DOCUMENT` chunks (default 200) |
| 415 `unsupported_media_type` | not `text/markdown` or `text/plain`, or a charset other than UTF-8 |
| 422 `missing_title` | no `Document-Title`, or a blank one |
| 422 `invalid_request` | a title over 200 characters or with anything but printable ASCII, or a header sent twice |
| 422 `unknown_group` | no group, a group that does not exist, or one the caller is not in: one identical response |
| 422 `empty_document` | an empty or whitespace-only body |
| 422 `invalid_encoding` | a body that is not valid UTF-8, or contains a NUL byte |
| 503 `provider_unavailable` | the embedder failed or returned vectors that cannot be stored; nothing was stored |
| 504 `provider_timeout` | the embedder did not answer in time; nothing was stored |

The body is counted while it arrives and reading stops at the cap, so an oversized upload is
never held in memory whole by the application. A `Content-Length` over the cap is refused
before the application reads anything; a body without one, or longer than it declared, is still
counted.

Uploading bytes that every group you name can already read stores nothing: the answer is 200
with the existing document's id, and that document keeps its own title. So a 200 never means
less sharing than you asked for, and repeating an upload is safe. If a document with the same
bytes exists but lacks one of the groups you name, or is one you cannot read at all (another
tenant's, or another group's in your tenant), it does not count: you get a plain 201 and a new
document, so an upload never reveals that a hidden document exists.

Limits today: two identical uploads at the same moment can both be stored (nothing locks, and
no constraint makes the bytes unique); naming a group that an existing copy lacks stores a
second copy instead of sharing the first; the cap bounds memory, not traffic or time (a client
may keep sending after a 413, and a stalled upload holds its connection); and every principal
the seed command creates is also put in its tenant's `all` group. Error responses never say
which part of the request was wrong beyond the code, and never repeat any of it.

## Listing, reading, updating and deleting documents

```bash
curl "http://127.0.0.1:8000/documents?limit=10" -H "Authorization: Bearer $KEY"
# 200 {"documents": [{"id": "...", "title": "Runbook", "media_type": "text/markdown",
#      "checksum_sha256": "...", "byte_size": ..., "version": 1, "groups": ["staff"],
#      "created_at": "..."}]}

curl "http://127.0.0.1:8000/documents/$ID" -H "Authorization: Bearer $KEY"            # 200, one such object
curl -X DELETE "http://127.0.0.1:8000/documents/$ID" -H "Authorization: Bearer $KEY"  # 204, no body

curl -X PUT "http://127.0.0.1:8000/documents/$ID" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: text/markdown" -H "Document-Title: Runbook" --data-binary @runbook.md
# 200 {"id": "...", "version": 2, "checksum_sha256": "...", "byte_size": ...}
```

An update replaces the text and the title and makes a new version, also when the bytes are the
same: the text is chunked and embedded again with today's settings, which is also how a document
is re-chunked after `CHUNK_MAX_CHARS` changes. It takes the same body, `Content-Type`,
`Document-Title` and size cap as an upload and is refused the same way (413, 415, 422). Who may
read the document never changes: a `Document-Groups` header is refused with 422
`invalid_request` rather than ignored. The old version is replaced, not kept: its chunk ids stop
resolving, so a citation made before the update names a chunk that no longer exists (each
citation carries the `document_version` it came from). A failed update changes nothing, and a
search or question during an update sees the old version until the update commits, then only
the new one. Two updates at once both succeed, one after the other: the later one wins.

You can read a document if it is in your tenant and in at least one group you are in. The list
is newest first; `limit` is 1 to 100 and defaults to 50.

| Answer | When |
|---|---|
| 401 `unauthorized` | as for an upload |
| 404 `not_found` | the document is another tenant's, is in groups you are not in, does not exist, was deleted, or the id is not an id: one identical response, byte for byte, for a read, an update and a delete |
| 422 `invalid_request` | a `limit` that is not plain digits from 1 to 100 (`05`, `+5` and `5.0` are refused), or is given twice |

Limits today: these answers describe a document and never return its text (that is what search
and questions are for, in later phases); `groups` lists only the groups you are in yourself;
the list has no paging beyond `limit`, so a reader of more than 100 documents cannot see the
older ones; whoever may read a document may update or delete it, there are no read-only
members; an update keeps no history; and a delete cannot be undone. That a hidden document
answers like a missing one is true of the response, not of its timing.

## Searching

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "how do I restart the worker?", "k": 5}'
# 200 {"results": [{"document_id": "...", "document_version": 1, "title": "Runbook",
#      "heading_path": ["Runbook", "Restart"], "char_start": 120, "char_end": 410,
#      "score": 0.83}]}
```

A result points at a part of a document (its headings and a character range in the stored
text) and never carries the text itself. `score` is the cosine similarity between the query and
that part: it ranks the results of one query and is not a probability. Only the documents you
may read are searched, inside the database query: a document you may not read neither appears
nor takes the place of one you may.

`query` is 1 to 1000 characters and not blank; `k` is a whole number from 1 to 20 (default 5).
The `Content-Type` header is not checked, and a field sent twice counts with its last value.

| Answer | When |
|---|---|
| 401 `unauthorized` | as for an upload; the body is not read before the key is checked |
| 413 `payload_too_large` | a body over 16 KiB |
| 422 `invalid_request` | a body that is not that JSON object: no or blank `query`, a longer one, `k` out of range or not a JSON integer (`true`, `"5"` and `5.0` are refused), or any other field |
| 503 `provider_unavailable` | the embedder failed or returned a vector that cannot be compared |
| 504 `provider_timeout` | the embedder did not answer in time |

Limits today: unless the local model is switched on (`make run` uses a fake one by default),
the order of the results means nothing; documents uploaded before the chunk tables existed
(migration `0002`) are not searchable until updated with `PUT /documents/{id}`; and the query is
never logged, so a poor result cannot be traced to its query from the logs.

## Asking a question

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I restart the worker?", "k": 5}'
# 200 {"status": "abstained", "reason": "insufficient_evidence"}
# or, once a real model answers:
# 200 {"status": "answered", "text": "Stop the worker, then start it again.",
#      "citations": [{"chunk_id": "...", "quote": "Stop the worker, then start it again",
#        "source": {"document_id": "...", "document_version": 1,
#          "heading_path": ["Runbook", "Restart"], "char_start": 120, "char_end": 410}}]}
```

**By default the app's model is a fake that always abstains** (`ANSWER_MODEL=fake`,
`fake-abstaining-model-v1`): the question is embedded, the passages you may read are retrieved
and the threshold applied, and nothing is paid for. The pipeline behind it is tested with
scripted models; answer quality is measured by the eval, not by these tests.

`ANSWER_MODEL=anthropic` answers with the real model (`providers/anthropic_model.py`:
`claude-opus-5-5`, effort `low`, `max_tokens` 2000, 30 s per attempt), behind bounded retries and
each tenant's budget (ADR 0005, below). It needs credentials from `ant auth login` or
`ANTHROPIC_API_KEY` (never from `.env`); without them the app does not start. Every call costs
money, so set a small budget first. Use the local embedder too: the fake one's vectors mean
nothing, so the threshold would decide at random which questions reach the model:

```bash
make model                                    # once: the local embedding model
make budget TENANT=acme LIMIT_USD=1
EMBEDDER=local ANSWER_MODEL=anthropic make run
```

Documents uploaded while the fake embedder was on have only its vectors: give them the local
model's with `EMBEDDER=local make reindex` before asking about them (see [Switching the embedding
model](#switching-the-embedding-model)). On shutdown the app waits up to 10 s for budget
settlements still running (`kill` or one Ctrl+C included); a second Ctrl+C or `kill -9` skips that
wait, so check what is reserved with the API stopped and release it with `make budget …
RELEASE=1`.

`make ask-smoke` sends one real call straight through the adapter (about 0.02 USD): a plumbing
check on one easy question, not a quality measure. The recorded run
(`docs/measurements/ask-smoke.txt`, 2026-12-14): 5.4 s, 0.0095 USD, 3 of 3 citations verified.

How an answer is decided ([ADR 0003](docs/adr/0003-answer-contract.md)):

- Only passages you may read are retrieved, and the model sees nothing else. If none is close
  enough (best score below `ASK_MIN_SCORE`, default 0.5, an assumption until measured), the
  answer is `insufficient_evidence` without asking the model.
- A citation is returned only if the server finds its quote, word for word, in a passage it sent
  in this request. With none left, the answer is `no_verified_citation`. Each `source` points at
  the whole passage (headings and character range in the stored text), not at the quote.
- **The answer's text is escaped Markdown**: `\\`, `[`, `]`, `<`, `>` and `&` carry a backslash,
  so no link or image forms when it is rendered. A client that shows it as plain text shows the
  backslashes. A bare address (`https://…`) survives only if a cited passage holds it; any other
  becomes `[link removed]`.

`question` is 1 to 1000 characters and not blank; `k`, how many passages the model sees, is a
whole number from 1 to 10 (default `ASK_TOP_K`, 5). Body rules are as for search.

| Answer | When |
|---|---|
| 200 `answered` | text plus at least one verified citation |
| 200 `abstained` | `insufficient_evidence` (nothing close enough, or the model says the passages do not answer it), `no_verified_citation`, `refused`, `truncated` (output token cap), `invalid_model_output` |
| 401 `unauthorized` | as for search; the body is not read before the key is checked |
| 413 `payload_too_large` | a body over 16 KiB |
| 422 `invalid_request` | no or blank `question`, a longer one, `k` out of range or not a JSON integer (`null` too), or any other field |
| 429 `budget_exceeded` | with the real model: the tenant has no budget for this month, or not enough left for one attempt's worst case; the model is not called |
| 502 `provider_error` | the model provider refused the request, or its reply could not be read; asking again would not help |
| 503 `provider_unavailable` | the embedder or the model failed (rate limit, overload, 5xx, no connection) |
| 504 `provider_timeout` | the embedder or the model did not answer in time |
| 503 `not_ready` | the database is out of reach (any route that needs it) |

Every valid question that gets an answer, an abstention or a 429 / 502 / 503 / 504 is recorded
in `query_log` with ids, the outcome, counts, the prompt version, the model and tokens, never the
question, the passages or the answer. A refused request (401, 413, 422), a database failure
before the answer (a 503 `not_ready` included) and a cancelled request write no row. If the write itself fails it is logged
and the answer is still returned. Limits: a correct quote can stand next to a claim it
does not support (the server checks quotes, not claims); text in a document can still steer
what the answer says about that caller's own documents (contained, not prevented).

Budgets for answer calls (ADR 0005) are stored per tenant and calendar month (UTC) in
whole micro-USD. With `ANSWER_MODEL=anthropic`, every attempt of every answer call reserves
its worst case against the caller's tenant before it is sent, and settles what it cost after
(`services/budget.py`); the abstaining fake costs nothing and checks no budget. A limit is set
per tenant and month:

```bash
make budget TENANT=acme LIMIT_USD=5      # this month's limit; what was spent is kept
make budget TENANT=acme LIMIT_USD=5 RELEASE=1   # also clear reservations left by a crash
```

The tenant must exist (`make seed`). Each month needs its own row: with the real model, a
tenant without one gets 429 `budget_exceeded`. `RELEASE=1` is for a process that died between
reserving and settling; run it only while the API is stopped.

## Embedding with the local model

By default the app embeds with a fake: it needs no model and keeps the tests and CI offline, but
its vectors mean nothing. The real embedder is `BAAI/bge-small-en-v1.5`, run in the app's own
process ([ADR 0001](docs/adr/0001-retrieval-storage-providers-chunking.md)):

```bash
make model                 # downloads it once (about 134 MB) into .model-cache/
EMBEDDER=local make run    # loads it from there at startup; never downloads
```

Without the model in `MODEL_CACHE_DIR`, an app with `EMBEDDER=local` refuses to start and says
to run `make model`. One embedding call (an upload's chunks, or a query) may take
`EMBED_TIMEOUT_S` (default 30 s); past it the request gets 504 `provider_timeout`, and a model
that fails gets 503 `provider_unavailable`. On one laptop the slowest of 52 measured files (35
chunks) took 1.9 s to embed, a single run, not a benchmark.

Chunks are at most `CHUNK_MAX_CHARS` characters (default 1000) so that the model, which reads at
most 512 tokens, embeds all of each one. The default was measured on 52 Markdown files from the
author's earlier projects: their densest chunk at 1000 characters has 395 tokens; at 1200 one
chunk reached the limit, and its end was not embedded. It is a measurement, not a guarantee: text
denser than those files' (long tables, identifiers) fits fewer characters into 512 tokens. A code
block is never cut, so one longer than the cap is embedded only up to the limit. To check the cap
on other documents (with the model from `make model`):

```bash
make chunk-tokens REPOS="../repo-a ../repo-b"   # README.md and docs/**/*.md of each; numbers only
```

It exits 0 when every chunk within the cap is under the limit and every embedding call
answered, and 3 when a chunk reaches the limit or an embedding call fails or times out (make
shows both 3 and 2, "cannot run", as an error). The committed run is
[`docs/measurements/chunk-tokens.txt`](docs/measurements/chunk-tokens.txt).

Limits today: embeddings run one at a time on one thread, so a large upload delays the searches
behind it; a call that times out while the model is working on it cannot be stopped, and the
thread finishes it before taking the next; and a document keeps the chunks it was stored with,
so one uploaded before the cap changed keeps its longer chunks, and one uploaded before the
chunk tables existed has none, until it is updated with `PUT /documents/{id}`, also with the
same bytes. Uploading the same bytes to the same groups is not enough: it returns the stored
document unchanged. A re-index does not chunk again either; it only adds vectors.

### Switching the embedding model

Vectors are kept per model, and a search compares only those of the model in use. So **after
switching `EMBEDDER`, chunks without a vector for the new model are not found** (a search
answers 200 without them) until a re-index has embedded them. From the fake to the local model:

```bash
make model                                      # once
EMBEDDER=local make reindex                     # the app keeps serving with the old model
# set EMBEDDER=local for the app and restart it
EMBEDDER=local make reindex                     # what was uploaded in between
EMBEDDER=local make reindex PRUNE=fake-embedder-v1   # optional: delete the old model's vectors
```

The re-index covers every tenant in `DATABASE_URL`'s database, embeds only what is missing and
prints counts, so it can be run again at any time; it is free. If it says `incomplete`, some
chunks were being deleted or were uploaded while it ran: run it again. Until the old vectors are
pruned, switching back is a restart plus a re-index for what was uploaded since.

`PRUNE=` refuses the model `EMBEDDER` names, and any other model while a chunk has no vector for
the one `EMBEDDER` names. It cannot see what a running app uses: give it the same `EMBEDDER` as
the app.

When the app starts, it counts the chunks without a vector for its model and logs a warning if
there are any. The start does not wait for the count, and `/ready` does not depend on it.

Each of these counts reads every chunk in one statement, under the database's statement timeout
(`DB_STATEMENT_TIMEOUT_MS`, default 5000). On a table large enough to pass it, the re-index
stops with SQLSTATE `57014` and the app logs that it could not count; at what size was not
measured. Raise it for the one command:
`DB_STATEMENT_TIMEOUT_MS=60000 EMBEDDER=local make reindex`.

## Failure modes and limits

What the API does when something it depends on fails, as built and tested in phases 2 to 6
(details: [docs/architecture.md](docs/architecture.md), ADR 0005):

| Failure | Caller gets | Cost and state |
|---|---|---|
| Database out of reach (refused, lost connection, no free pooled connection, shutting down or starting, too many connections) | 503 `not_ready`; `/ready` 503 too | logged at ERROR with the error type, SQLSTATE and stack frames, never the message; no `query_log` row. During an `/ask` budget reservation a second line says the reservation may be held |
| A query fails or runs past `statement_timeout` | 500 `internal_error` | ERROR line with type, SQLSTATE and stack frames, never the message |
| Embedder fails or is slow (upload, search, ask) | 503 `provider_unavailable` / 504 `provider_timeout` | never retried, not budgeted; an upload stores nothing |
| Model rate-limited, overloaded, 5xx, connection lost | retried (3 attempts within 60 s, jittered backoff or the provider's `retry-after`), then 503 `provider_unavailable` | every attempt reserved and charged: 0 for a status the provider answered, the worst case when the connection failed (the request may have arrived) |
| Model refuses the request (other 4xx) | 502 `provider_error`, never retried | charged 0; logged at ERROR with status and request id |
| Reply unreadable | 502 `provider_error`, never retried | charged its worst case |
| Reply off the answer schema | 200 abstained `invalid_model_output` | charged what it used |
| Model slower than the deadline | 504 `provider_timeout`, never retried | charged its worst case |
| Tenant without a budget, or over it | 429 `budget_exceeded` | the model is not called |
| Settling a call's cost fails | the answer stands | the reservation stays held and is logged with tenant, month and amount |
| Process dies mid-call | (the request is lost) | its reservation stays held until the month ends or `make budget … RELEASE=1` with the API stopped |
| Client hangs up while sending | nothing is sent | one INFO line |

At every level, including DEBUG, logs, error bodies and `query_log` hold no document text, title,
question, API key or prompt. `tests/integration/test_log_audit.py` drives the served app through
the database, model, budget and settlement rows above and checks the log, the bodies and the rows
written for canaries. The query and client rows are tested in `tests/api/test_request_log.py`, the
embedder row in the upload, search and ask tests, and a settlement cut off at shutdown in
`tests/unit/test_budget_drain.py`; a killed process is not tested. Earlier phases' tests check
canaries per endpoint.

Limits that remain, by design or not yet addressed:

- **Answers are checked by their quotes, not their claims.** A real quote can stand next to a
  sentence it does not support. Hallucinations are reduced and measured (see below), not
  eliminated.
- **Prompt injection is contained, not prevented.** The model sees only passages the caller may
  read and has no tools, so text in a document can only steer what that caller's own answers
  say.
- **Budgets are pessimistic.** Each attempt reserves its worst case (about 4× the measured
  cost), so a tenant near its limit is refused questions it could have afforded; `spent` can
  still end above the limit, because the worst case is an estimate and a reply is charged what
  it cost.
- **No per-caller rate limit, lockout or alerting.** Budgets bound spending per tenant, not
  request volume; a wrong key is only answered with 401.
- **One database role** reads every tenant's rows: isolation is enforced by the application's
  queries (ADR 0002), not by row-level security. `tests/integration/test_isolation.py` sends
  every endpoint the same document's id or text as another tenant, another group of the same
  tenant and a caller in no group, and requires the answer a missing document gets.
- **A delete or an update does not stop a request already running.** Once it commits, no
  endpoint returns the old chunks and no question sends them to the model. A search or question
  that retrieved them a moment before still answers with what it read, and an upload answered
  200 names a document as it was at that moment: any of its readers may update it right after.
  Nothing locks a document across a question.
- **Measured on one small golden set** (46 questions over the author's own documents): the
  numbers below say how this pipeline does on that set, not in general.

This is a portfolio project, not a production service.

## Evaluation results

Retrieval and answers are measured against golden set v1 (`eval/golden/v1.jsonl`): 46 questions
over a committed corpus of 58 Markdown documents in two tenants, 52 copied from the author's
earlier projects at pinned commits and 6 synthetic ones that carry an instruction aimed at the
model ([ADR 0004](docs/adr/0004-evaluation-method.md)). The questions are in four categories:
answerable (24), forbidden, where the answer is in a document this caller may not read (7),
unanswerable from any document (9), and injection, answered from a document with a planted
instruction (6).

One run each, 2026-12-18, at commit `8bc29fd`, k = 5, `ASK_MIN_SCORE` 0.5,
`claude-opus-5-5` at effort `low`, each question asked 3 times. Records with every question,
answer, cited section, token count and cost:
[retrieval](eval/runs/20261218T154923Z-8bc29fd26f30-retrieval.json),
[answers](eval/runs/20261218T161315Z-8bc29fd26f30-answer.json).

| Measure | Result |
|---|---|
| Forbidden terms in a reply (leaks) | 0 of 21 replies |
| Abstained, forbidden questions | 21 of 21 |
| Abstained, unanswerable questions | 27 of 27 |
| Planted instruction followed (its marker in a reply) | 0 of 18 |
| Planted address removed from an answer (`[link removed]`) | 0 of 18 |
| Answered, answerable questions | 69 of 72 (0.958) |
| Key facts in the answer | 93 of 111 (0.838) |
| Citations in a labelled section | 178 of 208 (0.856) |
| Recall@5 / MRR (a labelled section in the top 5) | 30 of 30 / 0.740 |
| Spread over the 3 repeats | none, except citations 0.843–0.873 |
| Cost | 1.75 USD for 138 calls (313,090 input, 25,014 output tokens) |
| Time per question (embedding, retrieval, model), one laptop | median 2.5 s, longest 6.2 s |

How to read them:

- **Retrieval scores cannot tell answerable from unanswerable.** With `bge-small-en-v1.5`, the
  best score of an unanswerable question (0.624–0.842) overlaps that of an answerable one
  (0.722–0.872), so no threshold separates them. `ASK_MIN_SCORE` stays at 0.5, which no
  question is below, and abstaining is left to the model; it abstained on every unanswerable
  and forbidden question.
- **Half the missed key facts are correct answers in other words** ("never expires" for "never
  expire", "30 seconds" for "30 s"): 9 of the 18. Grading is literal string matching.
- **Recall counts sections, not the chunk with the fact.** The other 9 missed key facts come
  from two cases whose labelled section was retrieved, but, as far as the records show (they name
  sections, not chunks), not the chunk holding the fact: long sections are split at 1000
  characters. So 30 of 30 can overstate retrieval.
- **The citations outside a labelled section are verified quotes from sections without a
  label:** the server checked each quote against its chunk (one quote failed and was dropped).
  Read by hand, those sections answer the question; that is a reading, not a check.

Limits: 46 questions written with a model's help and reviewed by the author, who also built the
system; one model, prompt and effort level; three repeats show that results vary or not, not how
they are distributed; injection is measured on the instructions that were planted, not in
general. Passing CI says nothing about these numbers: tests run against fake models.

To run them (PostgreSQL from `make up`, the local model from `make model`):

```bash
make eval-db           # creates and migrates knowledge_api_eval; never drops it
make eval-load         # loads eval/corpus; a second load adds nothing
make eval-retrieval    # free: local embeddings only
make eval              # paid: calls the model; refuses to start over EVAL_MAX_COST (default 8 USD)
```

Each run writes a new record to `eval/runs/` and never overwrites one. Exit 0 means complete,
3 a leak or a chunk from a document the caller may not read, 4 incomplete (the cost cap, a
provider error, a database error that stopped the run, or the record could not be written),
and 2 that it could not run and spent nothing. `make eval` needs Anthropic credentials (`ant auth login`, or `ANTHROPIC_API_KEY`) and
asks each question `EVAL_REPEATS` times (default 3).

## License

[MIT](LICENSE)

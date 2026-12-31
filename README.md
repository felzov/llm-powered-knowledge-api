# llm-powered-knowledge-api

[![CI](https://github.com/felzov/llm-powered-knowledge-api/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/felzov/llm-powered-knowledge-api/actions/workflows/ci.yml)

A document-grounded knowledge API: tenants upload Markdown documents, and the API answers questions
only from documents the caller is allowed to read, with citations the server has verified against
the retrieved text, or abstains when the documents do not contain the answer. Retrieval and answer
quality are measured against a versioned golden set.

> **Status: phase 8 of 8 (documentation and measurements); the API itself is built.** A portfolio
> project, not a production service. The goal is explicit, tested behaviour on the risky paths
> (access control before retrieval, prompt injection from documents, citation correctness, provider
> failures, cost limits), not feature breadth. It does not claim that hallucinations or prompt
> injection are eliminated.

- Tenants, groups and API keys; a document is readable only by the groups it was shared with.
- Upload, list, read, update and delete Markdown documents (`/documents`), search them (`/search`)
  and ask questions about them (`/ask`).
- **By default nothing is paid for and no model is needed:** a fake embedder (its search order means
  nothing) and a fake answer model that always abstains. [The real ones](#using-the-real-models)
  are switched on by two settings.

| Read | For |
|---|---|
| [Guarantees](docs/guarantees.md) | what is promised, how, by which tests, and what is not covered |
| [Limitations](docs/limitations.md) | what it does not do, or has not measured |
| [API reference](docs/api.md) | every endpoint, its rules and refusals |
| [Architecture](docs/architecture.md) | components, the path of a question, where it can fail |
| [Decisions](docs/adr/README.md) | five ADRs: storage, access, answers, evaluation, budgets |
| [Troubleshooting](docs/troubleshooting.md) | symptom, cause, command |

**Stack:** Python 3.12+, FastAPI, Pydantic v2, SQLAlchemy 2 (async, asyncpg), PostgreSQL with
pgvector, Alembic, a local embedding model (fastembed, `bge-small-en-v1.5`), the Anthropic SDK,
Docker Compose, pytest, Ruff, mypy, uv, GitHub Actions.

## Getting started

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12), GNU Make 3.82 or newer and, for
the database, Docker. macOS ships Make 3.81, which cannot read this `Makefile`: `brew install make`,
then type `gmake` wherever this page says `make`.

```bash
make install           # uv sync
make check             # lint, format check, mypy --strict, unit tests, as CI runs them
make up                # PostgreSQL (pgvector image) on 127.0.0.1:5435
make test-integration  # touches only the knowledge_api_test database
```

To run the API:

```bash
make db-migrate        # Alembic: upgrade to the latest revision
make run               # http://127.0.0.1:8000
curl http://127.0.0.1:8000/health   # in another terminal: 200 while the process serves HTTP
curl http://127.0.0.1:8000/ready    # 200 once the database is reachable and migrated, else 503
```

`make down` stops PostgreSQL and keeps its data. Settings come from environment variables or a local
`.env`: `.env.example` lists them, and `src/knowledge_api/config.py` explains each one and its
default. No setting is needed for the commands above.

## Using the API

There is no sign-up: a key is issued from the command line and printed once. This walkthrough needs
the API running (above) and costs nothing. Two people of one tenant, and a document only one of them
may read:

```bash
ALICE=$(make -s seed TENANT=acme PRINCIPAL=alice GROUPS=staff)   # creates what is missing
BOB=$(make -s seed TENANT=acme PRINCIPAL=bob GROUPS=sales)

curl -X POST http://127.0.0.1:8000/documents -H "Authorization: Bearer $ALICE" \
  -H "Content-Type: text/markdown" -H "Document-Title: Readme" -H "Document-Groups: staff" \
  --data-binary @README.md
# 201 {"id": "...", "checksum_sha256": "...", "byte_size": ...}
DOC=...   # the id from that answer

curl http://127.0.0.1:8000/documents/$DOC -H "Authorization: Bearer $BOB"
# 404 not_found, the same answer as for an id that does not exist

curl -X POST http://127.0.0.1:8000/search -H "Authorization: Bearer $BOB" \
  -H "Content-Type: application/json" -d '{"query": "how do I run the tests?", "k": 3}'
# 200 {"results": []}
# with $ALICE: {"results": [{"document_id": "...", "heading_path": ["..."], "score": ..., ...}]}

curl -X POST http://127.0.0.1:8000/ask -H "Authorization: Bearer $ALICE" \
  -H "Content-Type: application/json" -d '{"question": "How do I run the tests?"}'
# 200 {"status": "abstained", "reason": "insufficient_evidence"}   with the default fakes
# 200 {"status": "answered", "text": "...", "citations": [...]}    what a real model can give

curl -i -X DELETE http://127.0.0.1:8000/documents/$DOC -H "Authorization: Bearer $ALICE"
# 204; from now on Alice gets the 404 too, and no search or question finds the document
```

What holds for every request:

- **A document you may not read answers like one that does not exist**, byte for byte, and never
  appears in a search or reaches the model.
- **An answer has at least one citation whose quote the server found**, word for word, in a passage
  it sent for this question. Otherwise the API abstains and says why.
- **The answer's text is escaped Markdown**, so no Markdown link or image can form in it. A bare
  address stays only if a cited passage holds it; some clients make such an address clickable.

`GET`, `PUT` and `DELETE /documents/{id}`, the response fields and every refusal are in the
[API reference](docs/api.md).

## Using the real models

The embedder runs in the app's own process and is free. The answer model is `claude-opus-5-5`, and
**every call costs money**. It needs credentials from `ant auth login` or `ANTHROPIC_API_KEY` (never
from `.env`) and a budget for the tenant:

```bash
make model                              # once: downloads about 134 MB into .model-cache/
make budget TENANT=acme LIMIT_USD=1     # this month's limit; what was spent is kept
EMBEDDER=local ANSWER_MODEL=anthropic make run   # stop the first `make run` before this
```

Switch on both: with the fake embedder's vectors, chance would decide which questions reach the paid
model. Documents uploaded before the switch need the local model's vectors first (below).

Each attempt reserves its worst case from the tenant's budget before it is sent and settles what it
cost after. A tenant without a budget row for the month (UTC) gets 429. A crash can leave a
reservation held: [how to release it](docs/troubleshooting.md#a-reservation-stays-held).

One question through the whole stack, recorded on 2026-12-21, took 4.5 s and cost 0.0097 USD
([record](docs/measurements/ask-api.txt)). That is one easy question, not a latency or cost measure;
for those see [the evaluation](#evaluation-results).

### Switching the embedding model

Vectors are kept per model, and a search compares only those of the model in use. So **after
switching `EMBEDDER`, chunks without a vector for the new model are not found** until a re-index has
embedded them. From the fake to the local model:

```bash
EMBEDDER=local make reindex                     # the app keeps serving with the old model
# set EMBEDDER=local for the app and restart it
EMBEDDER=local make reindex                     # what was uploaded in between
EMBEDDER=local make reindex PRUNE=fake-embedder-v1   # optional: delete the old model's vectors
```

It covers every tenant, embeds only what is missing, and is free to repeat. Give `PRUNE=` the same
`EMBEDDER` as the running app: it cannot see which one the app uses. At startup the app logs a
warning with the number of chunks its model has no vector for.

## Failure modes

| Failure | Caller gets | Cost and state |
|---|---|---|
| Database out of reach | 503 `not_ready`, and from `/ready` | logged; if a budget was being reserved, the reservation may stay held |
| A query fails or runs past its timeout | 500 `internal_error` | logged by type and SQLSTATE |
| Embedder fails / is slow | 503 `provider_unavailable` / 504 `provider_timeout` | not retried, free; an upload stores nothing |
| Model rate-limited (429), 408, 409, 5xx, connection lost | up to 3 attempts within 60 s, then 503 `provider_unavailable` | each attempt is charged on its own: 0 if the provider answered with an error, the worst case if the connection failed |
| Model refuses the request (other 4xx) | 502 `provider_error`, not retried | charged 0 |
| Model's reply cannot be read | 502 `provider_error`, not retried | charged its worst case |
| Model's reply is off the schema | 200 abstained `invalid_model_output` | charged what it used |
| Model slower than its timeout | 504 `provider_timeout`, not retried | charged its worst case: it may have been billed |
| No budget, or not enough left | 429 `budget_exceeded` | that attempt is not sent; an earlier one may have been |
| Settling a call's cost fails | the answer or error stands | the reservation stays held, and is logged |
| Process dies mid-call | (the request is lost) | the reservation stays held until released or the month ends |

Logs, error bodies and `query_log` hold no document text, question, prompt or key, at any log level.
Why the failures are split this way: [ADR 0005](docs/adr/0005-provider-failures-and-budgets.md).

The limits that matter most ([more](docs/limitations.md)):

- Quotes are checked, claims are not: an answer can be wrong next to a real quote.
- Prompt injection is contained to what a document's own readers are told, not prevented.
- The application enforces isolation; there is no row-level security in the database.
- Budgets bound spending per tenant. There is no rate limit.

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

- **No similarity threshold separates answerable from unanswerable questions** with this embedding
  model: their best scores overlap (0.722–0.872 and 0.624–0.842). `ASK_MIN_SCORE` stays at 0.5, which
  no question is below, and abstaining is left to the model.
- **9 of the 18 missed key facts are correct answers in other words** ("30 seconds" for "30 s"):
  grading is literal string matching. The other 9 come from two cases whose section was retrieved,
  but, as far as the records show, not the chunk holding the fact. So recall, which counts sections,
  can overstate retrieval.
- **The citations outside a labelled section are verified quotes from sections without a label.**
  Read by hand, those sections answer the question; that is a reading, not a check.

**Limits:** 46 questions, drafted with a model's help and reviewed by the author, who also built the
system; one model, prompt and effort level; three repeats show whether results vary, not how they are
distributed; injection is measured on the instructions that were planted, not in general. The times
skip HTTP, authentication, retries and the budget. Passing CI says nothing about these numbers: tests
run against fake models. More in [ADR 0004](docs/adr/0004-evaluation-method.md).

To run it (after `make up` and `make model`; `make eval` also needs the Anthropic credentials above):

```bash
make eval-db           # creates and migrates knowledge_api_eval; never drops it
make eval-load         # loads eval/corpus; a second load adds nothing
make eval-retrieval    # free: local embeddings only
make eval              # paid: refuses to start if its worst case is over EVAL_MAX_COST (8 USD)
```

Each run writes a new record to `eval/runs/`. The script exits 0 when complete, 3 for a leak or a
chunk from a document the caller may not read, 4 when incomplete (a provider error, a run cut short,
or a record that could not be written) and 2 when it could not run and spent nothing. `make` shows any
of the last three as `Error 3`, `4` or `2`, and itself exits 2.

## License

[MIT](LICENSE)

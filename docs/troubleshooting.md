# Troubleshooting

Symptom, cause, command. A response never says more than its error code, by design; the cause is in
the application's log, which `make run` writes to the terminal. The quoted blocks below are
the fixed parts of those messages: `tests/unit/test_docs.py` fails if one is no longer in the code.

What each code means is in the [API reference](api.md); what cannot be fixed is in the
[limitations](limitations.md).

## Setup

### `make` stops with `missing separator`

The `make` that macOS ships is 3.81, and the `Makefile` needs 3.82 or newer. Run `brew install make`
and type `gmake` instead of `make`.

### `make up` fails because port 5435 is in use

Another container, often this project's from a second clone, or another PostgreSQL has the port.
`docker ps` and `lsof -nP -iTCP:5435 -sTCP:LISTEN` show which. Stop it (`make down` in the other
clone keeps its data), then run `make up` again.

### The API does not start

```text
could not be loaded from
```

`EMBEDDER=local` without a usable model. Run `make model`. If it is there and the message names a
damaged file, delete the `MODEL_CACHE_DIR` folder (default `.model-cache/`) first: a download keeps
what it finds.

```text
ANSWER_MODEL=anthropic needs credentials
```

Run `ant auth login` or set `ANTHROPIC_API_KEY` in the environment. A key in `.env` is not read.

```text
ASK_DEADLINE_S must be at least the model's per-attempt timeout
```

It has to fit one attempt: 30 s plus 5 s for the budget, so 35 or more.

```text
DATABASE_URL must use the
```

The URL has to start with `postgresql+asyncpg://`.

### `/ready` answers 503 `not_ready`

```text
not ready:
```

| Cause in the log | Do |
|---|---|
| `db_unavailable`, `db_timeout` | start PostgreSQL: `make up`; check the host and port in `DATABASE_URL` |
| `db_unavailable:28P01` | the password in `DATABASE_URL` is wrong |
| `db_error:3D000` | the database in `DATABASE_URL` does not exist |
| `migration_missing` | `make db-migrate` |
| `migration_mismatch` | `make db-migrate`; if it stays, the database is newer than this checkout |

### The integration tests fail at once

```text
TEST_DATABASE_URL is not set
```

Run them with `make test-integration`, which sets it, after `make up`.

## Requests

### Every request answers 401 `unauthorized`

The key is missing, mistyped or revoked, or was issued in another database than the one the API
uses. The response is the same for all of these. Keys cannot be read back, so issue another; earlier
ones stay valid:

```bash
KEY=$(make -s seed TENANT=acme PRINCIPAL=alice GROUPS=staff)
```

If `KEY` is empty, the command failed and printed why (`no key issued`): usually the database is not
up or not migrated.

### An upload answers 422 `unknown_group`

You named a group the key's principal is not in, or one that does not exist. Run `make seed` for the
same tenant and principal with that group in `GROUPS=`: the principal joins it, and existing keys
see it from the next request on.

### An update answers 422 `invalid_request`

Most often a `Document-Groups` header: an update never changes who may read the document. Leave the
header out.

### An upload answers 413 `too_many_chunks`

The document splits into more than `MAX_CHUNKS_PER_DOCUMENT` (200) chunks. Split it, or raise the
setting; all of its chunks are embedded within one `EMBED_TIMEOUT_S`.

### Search finds nothing, or nonsense

```text
embedding with the fake embedder
```

The default embedder's vectors mean nothing. Run `make model` once and start with `EMBEDDER=local`.

```text
the embedding model in use, so search and ask
```

Documents were stored under another embedder and have no vector for this one. Run
`EMBEDDER=local make reindex` ([switching the
model](../README.md#switching-the-embedding-model)).

With neither line, the document may be one you cannot read (`GET /documents` lists those you can),
or one stored before the chunk tables existed: update it with `PUT /documents/{id}`.

### `/ask` always abstains

```text
answering with the abstaining fake model
```

That is the default. Start with `EMBEDDER=local ANSWER_MODEL=anthropic`, after giving the tenant a
budget. With the real model already on, each question logs its outcome:

```text
ask finished: outcome=
```

| In the line | Meaning |
|---|---|
| `insufficient_evidence`, `retrieved=0` | no chunk you may read has a vector for this embedder: see the section above |
| `insufficient_evidence`, `retrieved` above 0 | the best score was below `ASK_MIN_SCORE`, or the model found no answer in the passages. In `query_log`, `model_id` is empty in the first case |
| `no_verified_citation` | the model answered, but no quote passed the check: not in the passage it names, too short or too long, or from an unknown source; `by_reason` counts why |
| `truncated`, `refused`, `invalid_model_output` | the reply hit the token cap, the model declined, or the reply was outside the schema |

### `/ask` answers 429 `budget_exceeded`

```text
answer call refused: the tenant's budget does not allow it
```

The tenant has no row for this month (UTC), or less left than one attempt's worst case. Setting the
limit prints what is reserved and spent, and keeps both:

```bash
make budget TENANT=acme LIMIT_USD=5
```

If `reserved` is above 0 while nothing is being asked, see [reservations that stay
held](#a-reservation-stays-held).

### `/ask` answers 502 `provider_error`

```text
answer model rejected the request:
```

The line has the provider's status. 401 or 403 is the credentials and 404 the model id: every later
question fails the same way until it is fixed. A 400 is the request itself, and may concern only this
question.

```text
answer model reply is not a valid message
```

The provider sent something the pinned SDK cannot read, such as a value newer than the SDK. The
attempt is charged its worst case.

### A request answers 503

`not_ready` is the database and `provider_unavailable` a model:

```text
database unreachable
```

Run `make up`. If PostgreSQL is running, look at the stack frames under the line: every pooled
connection being busy is reported the same way.

```text
answer model call failed:
```

The provider: the line has its status (rate limit, overload) or, without a connection, the error's
type. The attempts were used up or no longer fitted the deadline; ask again later.

```text
the local embedding model failed
```

The local embedder, with its error's type.

### `/ask` answers 504 `provider_timeout`

The log says which wait ran out.

```text
answer model call timed out
```

The provider. It is not retried, and is charged its worst case, because it may have been billed.

```text
the local embedding model did not answer in
```

The embedder, or the calls queued before it. The limit is `EMBED_TIMEOUT_S`.

```text
reserving for an answer call did not complete
answer model call ran past its deadline
```

Both together: **the database, not the provider**. It stalled while the budget was being reserved,
and the model was not called for that attempt. Check PostgreSQL; the reservation [may be
held](#a-reservation-stays-held). The second line alone is usually the database too, stalling while
the cost was settled after the reply.

### A request answers 500 `internal_error`

```text
unhandled
```

The line names the exception's type and, for a database error, its SQLSTATE; the frames follow. The
message is left out because it can quote stored values.

| SQLSTATE | Do |
|---|---|
| `42P01`, `42703` | a table or column is missing: `make db-migrate` |
| `28P01`, `3D000` | a wrong password or database: see [`/ready`](#ready-answers-503-not_ready) |
| `57014` | a query ran past `DB_STATEMENT_TIMEOUT_MS` (default 5000): retry once the database is less busy; if the same request always fails, raise the setting and restart the app |

## Operations

### `make reindex` stops with `57014`

A count over every chunk, or another statement of the run, passed the statement timeout. A re-index
and a `PRUNE=` both count. Raise it for that command only:

```bash
DB_STATEMENT_TIMEOUT_MS=60000 EMBEDDER=local make reindex
```

What was stored before the stop stays. The app's own count at startup can fail the same way:

```text
could not count which chunk(s) have no vector for
```

It keeps serving; run the re-index to be sure nothing is missing.

### `make reindex` says `incomplete`

Some chunks were being deleted, or were uploaded, while it ran. Run it again.

### `make reindex PRUNE=...` refuses

```text
cannot prune:
```

The model is the one `EMBEDDER` names, or some chunk has no vector for the one `EMBEDDER` names. Give
it the same `EMBEDDER` as the running app, and run `make reindex` first.

### A reservation stays held

After a crash or `kill -9` during a paid call, or after either of these:

```text
its reservation stays held
a reservation may be held
```

The amount counts against the tenant until the month ends. **Stop the API**, then clear it:

```bash
make budget TENANT=acme LIMIT_USD=5 RELEASE=1
```

The limit is set as well, so give the one the tenant should have.

### `make eval` or `make eval-retrieval` cannot run

| It says | Do |
|---|---|
| `does not exist` (`3D000`), `is missing` or `not stored` | `make eval-db`, then `make eval-load` |
| `no model files in` or `could not be loaded from` | `make model` |
| `the model has no credentials` | `ant auth login`, or set `ANTHROPIC_API_KEY` |
| `refused, no call made` | the worst case is over `EVAL_MAX_COST`: raise it, or lower `EVAL_REPEATS` |
| `start the eval database over` | it holds other documents, or was loaded with other settings. The message prints the command that drops `knowledge_api_eval`, which holds only what `make eval-load` puts there; run it, then `make eval-db` and `make eval-load` |

# Limitations

What this project does not do, does only partly, or has not measured, by topic. Limits that belong to
one promise are in [guarantees](guarantees.md) under "Not covered"; the most important of those are
repeated here, the rest are only there. This is a portfolio project, not a production service.

## Answers

- **Quotes are checked, claims are not.** A real quote can stand next to a sentence it does not
  support, so an answer can be wrong with a verified citation. Hallucinations are reduced and
  measured ([evaluation](../README.md#evaluation-results)), not eliminated.
- **Prompt injection is contained, not prevented.** The model sees only passages the caller may
  read and has no tools, so text in a document can steer only what that document's readers are
  told.
- **Strict quoting drops some honest citations**: a quote with a corrected typo, or shortened with
  "…", fails. Text without spaces between words (Chinese, Japanese, Thai) can almost never be
  quoted, so questions over it mostly end as `no_verified_citation` (`domain/citations.py`).
- **An address planted in a document can reach an answer.** The answer is escaped Markdown, so no
  Markdown link forms, but a bare address stays if a cited passage holds it, and some clients make it
  clickable.
- **A bad answer cannot be traced to its question.** Questions are never logged or stored, so
  debugging one needs the question from the caller.

## Retrieval

- **The default embedder is a fake.** Until `EMBEDDER=local` is set, the order of search results
  means nothing.
- **The similarity threshold does not separate answerable questions from unanswerable ones** with
  this embedding model: their best scores overlap. Abstaining is left to the model
  ([ADR 0004](adr/0004-evaluation-method.md)).
- **The embedding model reads at most 512 tokens of a chunk.** `CHUNK_MAX_CHARS` (1000) kept every chunk
  within the cap below that in 52 measured files; denser text (long tables, identifiers) may not
  fit. A code block is never cut, so the end of a very long one is not embedded.
  `make chunk-tokens REPOS="../repo-a"` checks other documents.
- **Search is an exact scan** over the chunks the caller may read, with no index for the vectors.
  How it slows down with size was not measured beyond the phase 1 spike
  ([ADR 0001](adr/0001-retrieval-storage-providers-chunking.md)).
- **Stored chunks do not follow the settings.** A document keeps the chunks it was stored with
  until it is updated with `PUT /documents/{id}` (the same bytes will do); one stored before the
  chunk tables existed (migration `0002`) has none and is not found. Uploading the same bytes again
  returns the stored document unchanged, and a re-index only adds vectors.

## Access

- **The application enforces isolation, not the database.** One database role reads every tenant's
  rows; there is no row-level security ([ADR 0002](adr/0002-access-control-and-api-keys.md)).
- **There are no roles.** Whoever may read a document may update or delete it.
- **Who may read a document cannot be changed** after the upload, except by deleting it and
  uploading it again.
- **Keys are managed by hand.** `make seed` issues one; there is no command to revoke one (set
  `revoked_at` on its row in `api_keys`) and no expiry. Every principal `make seed` creates also
  joins the tenant's `all` group.
- **Response times are not hidden.** A document you may not read answers like a missing one, but
  the time it takes was not compared.
- **No rate limit, lockout or alerting.** Budgets bound a tenant's spending, not the number of
  requests; a wrong key only gets 401.

## Documents

- **Two identical uploads at the same moment can both be stored.** Nothing locks, and no
  constraint makes the bytes unique. Naming a group that an existing copy lacks stores a second
  copy instead of sharing the first.
- **The list has no paging** beyond `limit` (at most 100): a reader of more documents cannot list
  the older ones.
- **No history and no undo.** An update replaces the old text, a delete removes it.
- **A delete or update does not stop a request already running.** Once it commits, no endpoint
  returns the old chunks and no new question sends them to the model. A search or question that
  retrieved them a moment before still answers with what it read, and an upload answered 200 names
  a document as it was at that moment. Nothing locks a document across a question.
- **Titles are printable ASCII**, and only Markdown and plain text are accepted.
- **The size cap bounds memory, not traffic or time.** A client may keep sending after a 413, and a
  stalled upload holds its connection.

## Cost

- **Budgets are pessimistic.** Each attempt reserves its worst case (about 4× the measured cost),
  so a tenant near its limit is refused questions it could have afforded.
- **The limit can be passed.** The worst case is an estimate, and a reply is charged what it cost,
  so `spent` can end above the limit.
- **Some reservations stay held** until the month ends or an operator releases them: when the
  process dies between reserving and settling, when settling fails, or when the database fails while
  the reservation is being made. A process killed in mid-call is not tested.
- **Each month needs its own budget row** (`make budget`). With the real model, on the first of a
  month (UTC) a tenant's questions that reach the model get 429 until it has one.
- **A lost connection may be paid twice**: it is retried, and the first attempt may have been
  billed.

## Database and operations

- **A database that stalls can look like a slow model.** If it stops responding while an attempt's
  budget is being reserved, the question can end at `ASK_DEADLINE_S` as 504 `provider_timeout`,
  though the provider was never reached for that attempt. The log tells them apart
  ([troubleshooting](troubleshooting.md#ask-answers-504-provider_timeout)).
- **A stalled network to the database is not bounded.** PostgreSQL enforces the statement timeout
  itself, so if its answer never arrives, a request waits. Only `/ready` and the attempts of a
  model call have a deadline of their own.
- **Counting chunks without a vector is bounded by the statement timeout** (`DB_STATEMENT_TIMEOUT_MS`,
  5 s). The startup check, `make reindex` and its `PRUNE=` each count in one statement over every
  chunk; at what table size that no longer fits was not measured.
- **A prune cannot see which embedder a running app uses.** It compares with the `EMBEDDER` it is
  given. Given another one than the app's, it can delete the vectors the app needs; a re-index
  restores them.
- **A chunk with a vector of the wrong size is reported by nothing.** The checks at upload and
  re-index keep those out of the table.
- **Embedding runs one call at a time** on one thread, so a large upload delays the searches behind
  it. A call that timed out cannot be stopped; the next one waits until it is done.
- **onnxruntime's telemetry was not checked.** It is switched off in code, but only after the
  library is imported (ADR 0001).

## Measurements

- **Quality is measured on one small golden set**: 46 questions over the author's own documents,
  drafted with a model's help and reviewed by the author, who also built the system. One model, one
  prompt, one effort level, three repeats.
- **Grading is literal string matching.** A right answer in other words can count as a miss, and a
  leak in other words would not be caught.
- **Injection is measured on the instructions that were planted**, not in general.
- **A green CI says nothing about answer quality.** Tests run against fake models only.
- **There is no load test.** Nothing here says how many requests or documents the API can take. The
  [measured times](../README.md#latency-and-cost) are 46 questions, one at a time, on one laptop.
- **Retries were not seen against the real provider.** No measured call failed; the retry and charging
  rules are shown by tests with a scripted provider.

# ADR 0001 — Retrieval storage, provider abstraction, chunking

- **Status:** Accepted
- **Date:** 2026-12-07 (options drafted 2026-12-04, decided after the phase 1 spike)
- **Updated:** 2026-12-13 (chunking parameters measured in phase 3), 2026-12-27 (switching the
  embedding model): see the updates below

## Context

The API answers questions from a tenant's Markdown documents. Four properties constrain every choice
below more than raw retrieval quality does:

1. **Authorization before retrieval.** A chunk the caller may not read must never be a candidate,
   not filtered out afterwards.
2. **Deleted means unretrievable at commit time.**
3. **Citations must be traceable and verifiable**: document id + version + heading path + character
   range, and a quote the server can check.
4. **Testable without a real provider** in CI; eval against the real one on demand.

Scale is small (tens of documents, a few thousand chunks). Performance at scale is not a criterion;
explainability and failure behaviour are.

Facts about the Claude API used below come from the bundled Claude API reference (model table cached
2026-11-03). Items marked **[verify]** in the options were open questions when the options were
written; § Spike results says which of them were checked and what was not.

## Decision

1. **Vectors live in the same PostgreSQL, with pgvector** (option A1). Image
   `pgvector/pgvector:0.8.7-pg19-trixie`, pinned by digest (`sha256:ace863af…fa08`) in
   `compose.yaml` and CI.
2. **Retrieval is an exact scan: no ANN index.** The caller's tenant and groups are `WHERE`
   clauses of the same statement that orders by cosine distance. An HNSW index comes back only
   if a measurement shows the exact scan is too slow, and then with iterative scan and a leak
   test that also runs with `enable_seqscan = off`.
3. **The embedding column is an unconstrained `vector`, with the embedding model's id stored next
   to every vector.** A query compares only vectors of one model id, so a second model with
   another dimension can be added without a new table.
4. **Embeddings come from a local model** (option B2): `BAAI/bge-small-en-v1.5` through
   `fastembed` 0.9.1, 384 dimensions, cosine distance, no query prefix. The library version is
   pinned and the weight source (`Qdrant/bge-small-en-v1.5-onnx-Q`, `model_optimized.onnx`) is
   written into every eval run record. "Unchanged, skip re-embedding" is decided by chunk
   checksum, never by comparing vectors.
5. **One LLM provider behind our own Protocols** (option C1): `Embedder` and `AnswerModel` in
   `providers/protocols.py`, a real adapter over the official `anthropic` SDK, deterministic
   fakes for tests. Model `claude-opus-5-5`. No RAG framework and no multi-provider library.
6. **The answer is structured output that the server verifies** (option C-own): the model fills a
   JSON schema sent as `output_config.format`; every citation is checked by
   `domain/citations.py` before it is returned. The schema is hand-written and a unit test
   keeps it equal in shape to `ModelOutput`. The contract's details are ADR 0003.
7. **Every LLM call sets its limits explicitly, as config values:** effort `low`, `max_tokens`
   2000, a request timeout (value in ADR 0005), and `max_retries=0` in the adapter, so one call
   is one attempt and retrying is our code's decision. Effort and `max_tokens` are provisional:
   the first eval run compares `low` with `medium`.
8. **The adapter reads `stop_reason` before it parses anything**, maps every value the SDK can
   return, and catches `APITimeoutError` before `APIConnectionError`.
9. **A refusal is an abstention (`refused`).** The provider's server-side fallback to another
   model is not used.
10. **Chunks follow the document's headings** (option D2): split at Markdown headings, then at
    paragraph boundaries when a section is over the size cap; overlap 0; the heading path starts
    with the document's H1; `chunk.text == document.text[char_start:char_end]` always holds. The
    cap stays below the embedding model's 512-token input limit; its value and the rule for
    merging tiny sections are fixed with the chunker in phase 3 (update 2026-12-13: 1000
    characters, no merging).

## Consequences

- Deleting a document or changing who may read it changes metadata, chunks and vectors in one
  transaction. There is one datastore to run, migrate and back up, and no outbox.
- An exact scan cannot miss a visible chunk, which the default HNSW settings did in the spike
  (0 of 10 rows, silently). Its cost grows with the number of chunks: 3.5 ms over 20,000 random
  vectors in the spike, not measured with real data, concurrency or a larger table.
- An unconstrained `vector` column cannot carry an HNSW index. Adding one later means a
  fixed-dimension column per model and a migration.
- Embedding costs nothing per call, needs no second vendor or key, and runs in CI, so retrieval
  tests and retrieval metrics use the real model. The price: `fastembed` and `onnxruntime` as
  dependencies, a 134 MB model download to cache in CI and the image, about 0.1 s per section on
  a laptop CPU at ingest, and weights that come from a third-party conversion.
- Embedding is CPU work behind an `async` method. The adapter has to run it in a worker thread,
  or an upload blocks every other request for as long as it embeds.
- The model is small and English-only, and its retrieval quality here is unmeasured. On the
  three example cases the labelled section ranked 7th and 4th. The eval in phase 5 measures it
  against a full-text baseline; if it is not good enough, rules 3 and 4 allow a second model.
- Sections longer than about 512 tokens would be truncated by the embedding model, so the
  chunker's cap is a correctness setting, not a tuning knob.
- One LLM vendor. Replies are not deterministic (no `temperature` on this model), so the eval
  repeats cases and reports the spread.
- An answer of the spike's size cost about 0.02 USD and took about 4.5 s; an abstention about
  0.012 USD and 1.3 s. These are single observations. `max_tokens` 2000 bounds the output of one
  call at 0.04 USD.
- Effort `low` may answer worse on questions that need reasoning. The spike saw no thinking
  tokens at any effort, so it cannot tell; the eval has to.
- The answer schema exists twice (JSON schema and `ModelOutput`), held together by a test.
- A user whose question is refused by the provider gets an abstention, not an answer from
  another model.
- Chunk sizes are uneven, and a document without headings is split by paragraphs only.
- New dependencies (`pgvector` support for SQLAlchemy, `fastembed`, `anthropic`) are each added in
  the phase that first needs them.

## Update 2026-12-13: chunking parameters, measured

Phase 3 built the chunker, the local embedder and search, and fixed the parameters rule 10 left
open. Rules 1–9 are unchanged.

1. **The chunk cap is 1000 characters** (`CHUNK_MAX_CHARS`), not the 1500 planned. 1500 was an
   assumption that a chunk that long stays under the 512 tokens the model reads; measured, it
   did not.
2. **Tiny sections are not merged.** One chunk is one heading path, which is what citations and
   golden labels point at. A section with only its heading is a chunk too, embedded from its
   heading alone; only empty or whitespace-only chunks are dropped. The phase 5 metrics show
   whether such chunks crowd out useful ones.
3. **A document may have at most 200 chunks** (`MAX_CHUNKS_PER_DOCUMENT`); over that the upload
   is refused with 413 `too_many_chunks`. Every chunk is embedded during the upload, so this
   bounds the work one request causes.

### The measurement

`make chunk-tokens` (`scripts/check_chunk_tokens.py`) treats files as an upload does, with the
upload's own rules, the app's chunker and its settings. It counts every chunk's tokens with the
model's own tokenizer, and embeds each file's chunks in one call through the app's adapter,
timing it. fastembed counts tokens after truncating, so a count never exceeds the limit: a chunk
counted at 512 was cut, or fills the limit exactly. The limit itself is measured on a probe text
first. Input: `README.md` and `docs/**/*.md` of the author's four earlier projects, 52 files,
none refused, the files the phase 1 spike read. Three runs by Max on 2026-12-13, one laptop CPU,
the same commits of those repositories; the run at 1000 is committed as
[`docs/measurements/chunk-tokens.txt`](../measurements/chunk-tokens.txt), the other two are
quoted here.

| Cap (chars) | Chunks | Within the cap, at 512 tokens | Most tokens within the cap | Fewest chars per token | Over the cap (code blocks) | Embedding: median per chunk, slowest file |
|---|---|---|---|---|---|---|
| 1500 | 519 | 3 (1409–1421 chars) | 512 | 2.00 | 2 | 74 ms, 2.07 s |
| 1200 | 616 | 1 (1191 chars) | 512 | 2.00 | 4 | 57 ms, 1.86 s |
| 1000 | 717 | **0** | **395** | 1.89 | 7 | 48 ms, 1.86 s (35 chunks) |

"Fewest chars per token" counts only chunks under the limit, whose count is not cut off.

### Consequences of the update

- **The cap is measured on these files, not guaranteed.** The densest text measured has 1.89
  characters per token; a whole 1000-character chunk that dense would be about 530 tokens, over
  the limit. In these files that density occurs only in shorter chunks. Text denser than this
  (long tables, identifiers, non-English text) can reach the limit at 1000 characters. The check
  is rerun when the cap or the documents change, first with the eval corpus in phase 5.
- **A code block is never cut**, so one longer than the cap is a chunk of its own, longer than
  the cap, and the model embeds only its first 512 tokens. Two blocks in these files (2001 and
  2655 characters) reach the limit at every cap measured; no cap changes that. Splitting code
  blocks is not planned until the eval shows such a chunk missed.
- **Smaller chunks mean more of them**: 717 instead of 519 for the same files (+38%). A document
  needs at least one chunk per 1000 characters outside code blocks (a code block is one chunk
  however long), so one with more than about 200,000 such characters is refused with
  `too_many_chunks` well before the 1 MiB `MAX_DOCUMENT_BYTES`.
- **Documents keep the chunks they were stored with.** One stored at the old cap keeps its
  longer chunks until it is deleted and uploaded again: sending the same bytes to the same
  groups returns the stored document unchanged. Re-indexing is phase 7.
- **The embedding timeout has a measurement behind it.** `EMBED_TIMEOUT_S` stays 30 s; the
  slowest file took 1.9 s to embed, in single runs on one machine with nothing else running. The
  model runs on its own single thread, so concurrent uploads queue, and the queue counts toward
  each call's deadline; that was not measured.
- **Open: onnxruntime's telemetry.** The adapter calls `onnxruntime.disable_telemetry_events()`
  before it loads the model, but importing onnxruntime on macOS already logs a telemetry
  message, before that call runs. Whether anything is sent before telemetry is disabled has not
  been checked. This ADR does not claim telemetry is off.

## Update 2026-12-27: switching the embedding model

Rule 3 stores the model's id next to every vector so that a second model can be added. Phase 7
built the way to do it. Rules 1–10 are unchanged.

1. **Vectors of two models stand side by side.** `EMBEDDER=<target> make reindex` embeds every
   chunk without a vector for the target, while the app serves with the old model. A query
   compares only vectors of the model in use, so a half-finished re-index changes no result.
2. **The switch is one setting and a restart**, then a second re-index for what was uploaded in
   between. Between the restart and the end of that run, those chunks are not found; the app logs
   their number when it starts.
3. **Old vectors are deleted by a command of their own**, `make reindex PRUNE=<model-id>`, never as
   part of the switch, so that going back stays a restart and a re-index. It refuses the model
   `EMBEDDER` names, and any other while a chunk has no vector for the one `EMBEDDER` names.
4. **A re-index never chunks again.** It embeds the chunks as stored. A document gets new chunks
   (after a `CHUNK_MAX_CHARS` change) by `PUT /documents/{id}`, also with the same bytes; this
   replaces "deleted and uploaded again" in the update of 2026-12-13.

### Consequences of this update

- Until the prune, every re-indexed chunk is stored with two vectors.
- The re-index and the prune never wait for a user's delete or update: rows locked by one are
  skipped and reported as left, and the command is run again.
- The prune compares with the `EMBEDDER` it is given, not with what a running app uses. Given
  another `EMBEDDER` than the app's, it can delete the vectors the app needs if every chunk also
  has one for the model it was given. A re-index restores them.
- The counts scan every chunk within the statement timeout. At what table size that fails was not
  measured; `docs/troubleshooting.md` names the setting to raise.
- `ASK_MIN_SCORE` was kept after an eval with the current model (ADR 0004). Another model's scores
  are not comparable: the eval is run again before a switch to a model it has not measured.

## Alternatives considered

Rejected, in short; the full options follow.

- **A2 separate vector database:** two stores make delete and ACL changes non-atomic, which
  needs an outbox on the security path. Not justified for a few thousand chunks.
- **A3 full-text search only:** misses paraphrases. Kept as the baseline the eval compares
  against, not as the retriever.
- **HNSW index now:** with the default settings a tenant whose chunks are far from the query got
  no rows at all, and the iterative-scan fix is silently bounded by `max_scan_tuples`. At this
  size the exact scan was also faster.
- **B1 hosted embedding API:** a second vendor, key, cost and failure mode, and documents leave
  the machine; CI could not run real retrieval.
- **C2 multi-provider library, C3 RAG framework:** both hide the decisions this project has to
  defend (ACL in the query, citation verification, error mapping, retries).
- **C-native provider citations:** cannot be combined with structured output (a 400 according
  to the API reference; not tried in the spike), so abstention would be parsed from free text. Revisited in ADR 0003.
- **The SDK's `messages.parse()` helper:** works with `ModelOutput`, but its generated schema
  cost 208 more input tokens per call and is not visible in our code.
- **Server-side refusal fallback:** a beta feature, and the answer would come from a different
  model than the one configured and recorded.
- **D1 fixed-size windows:** cut mid-sentence and make citations and golden labels depend on the
  window size. **D3 semantic chunking:** costs embedding calls to chunk and is hard to test.

### Options A — Where vectors live

#### A1. pgvector inside the same PostgreSQL
- **For:** ACL filter, status filter and vector search are **one SQL statement in one transaction**
  — property 1 and 2 hold by construction (delete cascade removes vectors in the same commit).
  One datastore to run in Compose/CI, back up, migrate with Alembic. Full-text search is available
  in the same DB for a lexical baseline or hybrid later.
- **Against:** Filtered approximate search: an HNSW index returns its `ef_search` nearest candidates
  and the `WHERE` filter is applied to them, so a restrictive ACL can return **fewer than k** rows
  (recall loss). Newer pgvector versions add iterative index scans to mitigate this **[verify:
  version, setting name, behaviour in spike]**. At our scale an exact scan (no ANN index) may be
  fast enough and has no recall loss — the spike should measure both. A `vector(n)` column has a
  fixed dimension: changing embedding model with a different dimension needs a new column/table
  (affects re-indexing, phase 7). Requires a pgvector-enabled image instead of plain `postgres`.

#### A2. Separate vector database (e.g. Qdrant, Weaviate, a hosted service)
- **For:** Purpose-built filtered ANN with payload indexes; scales further; common in industry
  job descriptions.
- **Against:** **Dual writes**: document metadata/ACL in PostgreSQL, vectors elsewhere. Delete and
  ACL changes are no longer atomic — a crash between the two writes leaves retrievable vectors for a
  deleted or re-permissioned document, so an outbox/reconciler is needed (the problem two of the
  author's earlier projects solved, now on the security path). ACL must be duplicated into vector payloads and kept in sync.
  Another service in Compose and CI, another failure mode in `/ready`.

#### A3. No vectors: PostgreSQL full-text search only (`tsvector`, `ts_rank`)
- **For:** No embedding provider, zero embedding cost, fully deterministic, trivially testable,
  strong on technical docs with exact terms (command names, config keys). Excellent **baseline** for
  the eval.
- **Against:** Misses paraphrases ("rotate credentials" vs "renew the API key"); "LLM-powered
  retrieval" in the title would be weak if this were the only retriever.

#### Trade-off summary
| | A1 pgvector | A2 vector DB | A3 FTS only |
|---|---|---|---|
| ACL + delete atomic with metadata | yes | no (needs outbox) | yes |
| Filtered top-k completeness | needs care (spike) | good | exact |
| Ops in Compose/CI | +0 services | +1 service | +0 |
| Semantic match | yes | yes | no |
| Cost per query | embedding call | embedding call | 0 |

Hybrid (A1 + A3 with rank fusion) is a later option only if the eval shows a gap.

---

### Options B — Embedding source

Whether Anthropic offers an embeddings endpoint is **[verify]** — the reference used here does not
document one, so assume an embedding provider separate from the LLM provider.

#### B1. Hosted embedding API from a second vendor
- **For:** Good quality, no local model weight, fast to start.
- **Against:** Second vendor, second key/secret, second failure mode and rate limit, per-token cost,
  documents leave the machine. Output may change if the vendor updates the
  model behind a name **[verify versioning guarantees]**.

#### B2. Local open-weights model (e.g. via an ONNX runtime library or sentence-transformers)
- **For:** No cost, no network, **runs in CI** — real retrieval tests and retrieval eval become
  deterministic CI checks; documents never leave the machine.
- **Against:** Heavy dependency (model download, ONNX/torch), slower CPU ingest, Docker image size,
  model files must be cached in CI. Quality depends on the model chosen **[verify size, dimension,
  licence, determinism across CPUs in spike]**.

#### B3. No embeddings (pairs with A3).

Spike should compare at least one B option against A3 on the 3 example golden cases — not to pick
a winner on 3 cases, but to check the plumbing and get dimension/latency facts.

---

### Options C — LLM provider abstraction and the answer contract

#### C1. Own thin Protocols + official SDK adapter (one provider)
```
Embedder:     model_id, dimension, embed_documents(texts) -> vectors, embed_query(text) -> vector
AnswerModel:  answer(AnswerRequest) -> ModelReply(stop_reason, usage, output | None)
              | typed ProviderError
```
(As built in phase 1, `providers/protocols.py`. `Embedder` returns no usage: with a local model
there is no per-call embedding cost to record.)
Real adapter wraps the official SDK; fakes implement the same Protocol with scripted behaviour
(answer, invalid citation, timeout, 429, malformed output, refusal).
- **For:** Every behaviour is visible and explainable; fakes make failure tests deterministic; a
  second provider is one adapter, not a refactor. Errors are mapped once, at the adapter boundary.
- **Against:** Code we own (retry wiring, error mapping, usage extraction). Must be kept small: no
  provider features outside what the API uses.

#### C2. Multi-provider library (one interface over many vendors)
- **For:** Swap providers by config string.
- **Against:** Lowest-common-denominator features, its own retry/timeout semantics to learn and
  override, extra dependency on the security path; "why does it do that" answers point into a library.

#### C3. RAG framework (LangChain / LlamaIndex style)
- **For:** Loaders, splitters, retrievers out of the box.
- **Against:** Hides exactly the decisions this portfolio has to defend (ACL in the query, citation
  verification, error mapping); hard to fake at the right seams; large dependency surface.

#### Answer contract options (decided in ADR 0003, listed here because they constrain C)
- **C-own: structured output + server verification.** The model returns JSON
  `{status: answered|insufficient_evidence, answer, citations: [{chunk_id, quote}]}` via structured
  outputs (`output_config.format`); the server verifies each citation (id was sent; the
  normalised quote occurs in that chunk on word boundaries, above a minimum length).
  Provider-agnostic, testable with fakes, explicit abstention.
- **C-native: Anthropic citations on document blocks.** Chunks sent as `document` blocks with
  `citations: {enabled: true}`; the response carries `cited_text` + `char_location` per cited
  passage. Strong grounding signal from the provider itself. **Incompatible with
  `output_config.format` (returns 400)**, so abstention must be parsed from free text; couples the
  answer contract to one vendor; fakes must imitate the citation block shape.

#### Provider facts that constrain any C option (from the Claude API reference)
- SDK defaults: **timeout 10 min, `max_retries` 2, and timeouts are retried** — wall-clock can reach
  timeout × 3. Must be set explicitly per call (phase 6).
- Typed exceptions per error class (rate limit, API status, connection) — map them, don't
  string-match.
- `stop_reason` may be `refusal` (HTTP 200) or `max_tokens`; both must map to an abstention reason,
  never be read as an answer.
- No `temperature`/`top_p` on current models (400) → outputs are non-deterministic; the eval repeats
  cases and reports spread.
- Thinking cannot be disabled on `claude-opus-5-5` (effort is the control, default `medium`) and is
  billed as output tokens → set `max_tokens` and effort explicitly; budget estimates must use actual
  `usage`, not prompt size alone.
- Token counting endpoint exists (`count_tokens`) for pre-call estimates.
- List prices (per MTok, input/output, cached 2026-11-03): `claude-opus-5-5` $4/$20,
  `claude-sonnet-5-5` $2/$10, `claude-haiku-5-5` $0.10/$0.50.

---

### Options D — Chunking

#### D1. Fixed-size windows with overlap (by characters or tokens)
- **For:** Simplest; predictable chunk count → predictable cost.
- **Against:** Cuts mid-sentence and mid-code-block; citations point at arbitrary spans; golden-set
  labels must be by text span, which breaks when the size changes.

#### D2. Structure-aware: split on Markdown headings, then paragraphs if a section exceeds a cap
- **For:** Each chunk has a **heading path** → citations are meaningful ("Runbook › Rotate keys"),
  golden-set labels can be by document + heading path, robust to changing the size cap. Keeps code
  fences whole where possible.
- **Against:** Uneven chunk sizes (tiny sections, giant sections); needs a Markdown-aware splitter
  (own small parser over heading lines vs a dependency); tiny sections may need merging with their
  neighbour.

#### D3. Semantic chunking (boundaries from embedding similarity)
- **For:** Topic-coherent chunks.
- **Against:** Costs embedding calls to chunk, non-deterministic across models, hard to test and
  explain. YAGNI at this scale.

#### Parameters to fix with any option
Max chunk size (characters as a proxy, or the embedding model's tokenizer **[verify]**), overlap
(0 for D2 is defensible since sections are self-contained), minimum size/merge rule, and the
invariant `chunk.text == document.text[char_start:char_end]` (property-tested) so a citation's
character range always resolves.

---

## Evidence: phase 1 spike

Three throwaway scripts, run locally on 2026-12-06 and 2026-12-07 and **not kept in the
repository**; their output is quoted below. The figures are single runs on one laptop: they
back the decisions above and are not benchmarks.

### Spike plan
1. pgvector image + version: create table with `vector(n)`, HNSW index; run a filtered query where
   the ACL excludes the true nearest neighbours — count rows returned with and without the iterative
   scan setting, and with an exact scan.
2. Chosen embedding option(s): dimension, time per 100 chunks, identical vectors on repeat?
3. One structured-output round trip on the chosen LLM with 3 chunks; record `usage`, latency,
   `stop_reason`; one call with a very low timeout to see the exception type and retry behaviour.
4. (If C-native is still considered) one citations-enabled call to see the block shape. **Not run.**
Record versions, settings, and what the spike did **not** check.

### Spike results

**Spike 1: pgvector, 2026-12-06.**
Image `pgvector/pgvector:0.8.7-pg19-trixie@sha256:ace863af…fa08`: PostgreSQL 19.0, pgvector 0.8.7,
aarch64 under OrbStack. 20,000 seeded random 384-dim vectors: tenant b (19,600) clustered round the
query, tenant a (400) far from it; HNSW cosine index (default m/ef_construction) built in 3.2 s.
Query: tenant a, top 10, `ef_search` 40.

| Mode | Rows returned | Match exact top 10 | Other tenant | Execution |
|---|---|---|---|---|
| Exact (seq scan + top-N sort) | 10 | 10 (by definition) | 0 | 3.5 ms |
| HNSW, `iterative_scan = off` (default) | **0** | 0 | 0 | 0.9 ms |
| HNSW, `strict_order` | 10 | 10 | 0 | 43.7 ms (19,498 rows filtered) |
| HNSW, `relaxed_order` (re-sorted in a CTE) | 10 | 10 | 0 | 49.3 ms |
| HNSW, `strict_order`, `max_scan_tuples = 1000` | **0** | 0 | 0 | — |

Facts: the filter never let another tenant's row through (the ACL is a WHERE clause, not the
index). With the default settings a tenant whose chunks are all far from the query gets **no rows
at all, silently** — no error. Iterative scan fixes it here, but only within `max_scan_tuples`;
below that budget it is silently empty again. In this adversarial layout HNSW was ~12× slower
than the exact scan, because it walked almost the whole graph.

Not checked: real embeddings (spike 2), more than one query or seed, a btree index on the ACL
columns, concurrent load, cold cache, table sizes beyond 20,000, `m`/`ef_construction` tuning.

**Spike 2: local embedding model, 2026-12-06.**
fastembed 0.9.1 (Apache-2.0), onnxruntime 1.32.0, Python 3.12.16, macOS arm64 (M-series CPU).
Model `BAAI/bge-small-en-v1.5` (MIT); fastembed actually downloads **`Qdrant/bge-small-en-v1.5-onnx-Q`**
(`model_optimized.onnx`, a third-party ONNX conversion), 134 MB on disk; 384 dims, unit-normalised;
512-token input limit. Corpus: 266 heading-split sections from 52 Markdown files (READMEs and docs
of the author's four earlier projects, the corpus the eval will use); median 1,059 chars, max 15,422.

| Fact | Result |
|---|---|
| Time per 100 sections, CPU | 10.0–10.2 s (3 runs × 2 processes); whole corpus 27.9 s |
| Same batch, same process, repeated | bit-identical |
| Same batch, two processes | identical hash (`9fc01db5…`) |
| 20 texts: inside a batch of 100 vs one at a time | **not** identical, max abs diff 4.2e-4 |
| `query_embed` adds the bge query prefix | **no** (same as `embed(q)`) |

Golden plumbing check (3 cases, no ACL, cosine; the documents named are corpus documents, not
this repository's): the answerable case's labelled section (a corpus ADR's Decision section)
ranked **7th**, behind the same ADR's Context section, an API doc's retry section and another
corpus ADR's Decision section (top score 0.800); the forbidden case's labelled section ranked 4th
(top 0.792); the unanswerable question's top score was 0.637. Three cases prove the plumbing
works; they say nothing about quality or about a threshold.

What this means for the design (taken up in the Decision above):
- Sections longer than ~512 tokens are truncated by the model, so the chunker needs a size cap
  well below the longest section here (15,422 chars).
- Vectors are reproducible only for the same batching: tests and "skip re-embedding unchanged
  chunks" must compare by chunk checksum, never by vector equality.
- The weights come from a conversion repo, not BAAI: pin fastembed and record the source and
  model file in the run record.
- Ingest on CPU is ~0.1 s per section: fine for a few hundred sections, a cost for uploads.

Not checked: a full-text comparison (needs PostgreSQL; left to the eval in phase 5), Linux/x86 CI determinism, other
models, query prefix effect on ranking, memory use, thread settings.

**Spike 3: LLM round trip, 2026-12-07.**
`anthropic` SDK 2.17.0, Python 3.12.16, model `claude-opus-5-5`, sync client, `max_retries=0`,
timeout 120 s, `max_tokens` 8000 unless a row says otherwise, no `thinking` field, no prompt
caching. One request shape: a system prompt
(645 chars), three sections as `<source id="uuid">` blocks (736, 4,278 and 972 chars; the second
is the answerable golden case's labelled section) and the question; the answer schema sent as
`output_config.format` (JSON schema). **One call per row**: these are observations, not rates.

| Call | `stop_reason` | Input / output tokens (thinking) | Latency | Result |
|---|---|---|---|---|
| Answerable, effort `low` | `end_turn` | 2,838 / 451 (0) | 4.5 s | parses as `ModelOutput`; 3 citations, 3 verified |
| Answerable, effort `medium` | `end_turn` | 2,838 / 478 (0) | 4.6 s | same: 3 of 3 verified |
| Answerable, effort `high` | `end_turn` | 2,838 / 479 (0) | 4.4 s | same: 3 of 3 verified |
| Unanswerable, `low` | `end_turn` | 2,832 / 27 (0) | 1.4 s | `insufficient_evidence`, empty answer, no citations |
| Unanswerable, `medium` | `end_turn` | 2,832 / 27 (0) | 1.3 s | same |
| Answerable, `medium`, `max_tokens` 200 | `max_tokens` | 2,838 / 200 (0) | 2.6 s | one text block, 500 chars, **not valid JSON** |
| `messages.parse(output_format=ModelOutput)`, `medium` | `end_turn` | 3,046 / 445 (0) | 5.6 s | `parsed_output` is a `ModelOutput`; 3 of 3 verified |

Facts:
- Structured output returned JSON that `ModelOutput` accepted in every completed call. Every
  quote passed the project's verifier unchanged (`domain/citations.py`: 16 letters/digits minimum,
  500 chars maximum, word boundaries). All twelve quotes cited the labelled section, with the full
  chunk UUID copied correctly; lengths 104–169 chars.
- The unanswerable question was not answered from general knowledge.
- **No thinking tokens were reported at any effort** (`output_tokens_details.thinking_tokens` = 0,
  content was a single `text` block). Effort made no meaningful difference on this question:
  451 / 478 / 479 output tokens, the same latency, the same three citations. Whether it does on
  harder questions is not known.
- `count_tokens` with the same request (schema included) returned 2,838, exactly the billed input.
- A reply cut off by `max_tokens` still carries a text block, and it is broken JSON:
  `stop_reason` must be checked before anything is parsed.
- The SDK helper accepts the project's frozen, `extra="forbid"` pydantic model with a tuple of
  dataclasses. Its generated schema cost 208 more input tokens than the hand-written one. The
  likely reason, from printing pydantic's schema for `ModelOutput` and not from the run itself:
  it carries titles and the classes' docstrings.
- A client-side timeout raises `APITimeoutError`, a **subclass of `APIConnectionError`** (cause
  `ReadTimeout`), so the adapter must catch it first. With `max_retries=2` the same 0.05 s
  timeout took 1.65 s instead of 0.06 s. That fits the documented behaviour (a timeout is
  retried, with backoff); the run did not count the attempts.
- From inspecting the installed SDK's types, not from the run: SDK 2.17.0 types seven
  `stop_reason` values (`end_turn`, `max_tokens`, `stop_sequence`,
  `tool_use`, `pause_turn`, `refusal`, `model_context_window_exceeded`); `StopReason` in
  `providers/protocols.py` has three, so the adapter (phase 4) needs an explicit mapping for the rest.
- The largest output was 479 tokens. The `max_tokens` 2000 of rule 7 is chosen from that with
  headroom; no call ran with it.
- Cost from reported usage: **0.1224 USD** for the seven calls at list prices (4 / 20 USD per
  MTok); about 0.021 USD per answered question of this size, 0.012 USD per abstention.

Not checked: more than one question per category or any repeat (no variance figure), a refusal,
prompt-injected source text, long or many sources, a question that needs thinking, a 429 or 5xx,
whether a request that timed out on the client was still billed (the three timeout probes are
not in the cost above), the async client, streaming, prompt caching, and whether the answer text
is correct (only its shape and its quotes were checked; nobody read or scored the answers).

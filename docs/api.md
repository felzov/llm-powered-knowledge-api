# API reference

What each endpoint takes and answers. A running app also serves a generated description at
`/docs`, `/redoc` and `/openapi.json`; the refusal rules are only here. Why the rules are as they
are: [ADR 0002](adr/0002-access-control-and-api-keys.md) (access, keys, errors) and
[ADR 0003](adr/0003-answer-contract.md) (answers). What none of this covers:
[limitations](limitations.md).

## Keys and errors

Every endpoint but `/health`, `/ready` and the generated description takes
`Authorization: Bearer <key>`. A key is issued
from the command line (`make seed`), printed once, and stored only as a SHA-256 hash. It belongs
to one principal in one tenant; the principal's groups decide what it may read.

An error is always `{"error": {"code": "...", "message": "..."}}` with one fixed message per code.
It never says which part of the request was wrong beyond the code, and never repeats any of it.

These can come from any endpoint that takes a key; the tables below list what each one adds:

| Answer | When |
|---|---|
| 401 `unauthorized` | no key, a malformed, unknown or revoked key, or a wrong secret: one identical response. The body is not read before the key is checked |
| 404 `not_found` | no such route |
| 405 `method_not_allowed` | the route exists, the method does not; `Allow` lists those that do |
| 500 `internal_error` | a bug, or a database query that failed or ran past `DB_STATEMENT_TIMEOUT_MS` |
| 503 `not_ready` | the database is out of reach (any route that needs it) |

## `POST /documents`

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: text/markdown" \
  -H "Document-Title: Runbook" \
  -H "Document-Groups: staff" \
  --data-binary @runbook.md
# 201 {"id": "...", "checksum_sha256": "...", "byte_size": ...}
# 200 with the same body if the named groups can already read a document with these bytes
```

The body is the document, stored byte for byte as sent. The title and the groups that may read
it travel in headers, not in the URL, because URLs end up in logs.

| Answer | When |
|---|---|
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

## `GET /documents`, `GET /documents/{id}`, `DELETE /documents/{id}`

```bash
curl "http://127.0.0.1:8000/documents?limit=10" -H "Authorization: Bearer $KEY"
# 200 {"documents": [{"id": "...", "title": "Runbook", "media_type": "text/markdown",
#      "checksum_sha256": "...", "byte_size": ..., "version": 1, "groups": ["staff"],
#      "created_at": "..."}]}

curl "http://127.0.0.1:8000/documents/$ID" -H "Authorization: Bearer $KEY"            # 200, one such object
curl -X DELETE "http://127.0.0.1:8000/documents/$ID" -H "Authorization: Bearer $KEY"  # 204, no body
```

You can read a document if it is in your tenant and in at least one group you are in. The list
is newest first; `limit` is 1 to 100 and defaults to 50. The answers describe a document and never
return its text, and `groups` lists only the groups you are in yourself.

| Answer | When |
|---|---|
| 404 `not_found` | the document is another tenant's, is in groups you are not in, does not exist, was deleted, or the id is not an id: one identical response, byte for byte, for a read, an update and a delete |
| 422 `invalid_request` | a `limit` that is not plain digits from 1 to 100 (`05`, `+5` and `5.0` are refused), or is given twice |

## `PUT /documents/{id}`

```bash
curl -X PUT "http://127.0.0.1:8000/documents/$ID" -H "Authorization: Bearer $KEY" \
  -H "Content-Type: text/markdown" -H "Document-Title: Runbook" --data-binary @runbook.md
# 200 {"id": "...", "version": 2, "checksum_sha256": "...", "byte_size": ...}
```

An update replaces the text and the title and makes a new version, also when the bytes are the
same: the text is chunked and embedded again with today's settings, which is also how a document
is re-chunked after `CHUNK_MAX_CHARS` changes. It takes the same body, `Content-Type`,
`Document-Title` and size cap as an upload and is refused the same way (413, 415, 422, 503, 504).
A document you may not read answers 404 as above.

- Who may read the document never changes: a `Document-Groups` header is refused with 422
  `invalid_request` rather than ignored.
- The old version is replaced, not kept: its chunk ids stop resolving, so a citation made before
  the update names a chunk that no longer exists (each citation carries the `document_version` it
  came from).
- A failed update changes nothing. A search or question during an update sees the old version
  until the update commits, then only the new one.
- Two updates at once both succeed, one after the other: the later one wins.

## `POST /search`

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
| 413 `payload_too_large` | a body over 16 KiB |
| 422 `invalid_request` | a body that is not that JSON object: no or blank `query`, a longer one, `k` out of range or not a JSON integer (`true`, `"5"` and `5.0` are refused), or any other field |
| 503 `provider_unavailable` | the embedder failed or returned a vector that cannot be compared |
| 504 `provider_timeout` | the embedder did not answer in time |

## `POST /ask`

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I restart the worker?", "k": 5}'
# 200 {"status": "abstained", "reason": "insufficient_evidence"}
# or, with a real model:
# 200 {"status": "answered", "text": "Stop the worker, then start it again.",
#      "citations": [{"chunk_id": "...", "quote": "Stop the worker, then start it again",
#        "source": {"document_id": "...", "document_version": 1,
#          "heading_path": ["Runbook", "Restart"], "char_start": 120, "char_end": 410}}]}
```

`question` is 1 to 1000 characters and not blank; `k`, how many passages the model sees, is a
whole number from 1 to 10 (default `ASK_TOP_K`, 5). Body rules are as for search.

- Only passages you may read are retrieved, and the model sees nothing else. If none is close
  enough (best score below `ASK_MIN_SCORE`, default 0.5), the answer is `insufficient_evidence`
  without asking the model.
- A citation is returned only if the server finds its quote, word for word, in a passage it sent
  in this request. With none left, the answer is `no_verified_citation`. Each `source` points at
  the whole passage (headings and character range in the stored text), not at the quote.
- **The answer's text is escaped Markdown**: `\`, `[`, `]`, `<`, `>` and `&` carry a backslash,
  so no link or image forms when it is rendered. A client that shows it as plain text shows the
  backslashes. A bare address (`https://…`) survives only if a cited passage holds it; any other
  becomes `[link removed]`, which arrives escaped like the rest: `\[link removed\]`.

| Answer | When |
|---|---|
| 200 `answered` | text plus at least one verified citation |
| 200 `abstained` | `insufficient_evidence` (nothing close enough, or the model says the passages do not answer it), `no_verified_citation`, `refused`, `truncated` (output token cap), `invalid_model_output` |
| 413 `payload_too_large` | a body over 16 KiB |
| 422 `invalid_request` | no or blank `question`, a longer one, `k` out of range or not a JSON integer (`null` too), or any other field |
| 429 `budget_exceeded` | with the real model: the tenant has no budget for this month, or not enough left for this attempt's worst case. The model is not called for that attempt; an earlier attempt of the same question may have been |
| 502 `provider_error` | the model provider refused the request, or its reply could not be read; asking again would not help |
| 503 `provider_unavailable` | the embedder failed, or the model did (408, 409, 429, 5xx, no connection) and the retries did not help or did not fit the deadline |
| 504 `provider_timeout` | the embedder or the model did not answer in time |

Every valid question that gets an answer, an abstention or a 429 / 502 / 503 / 504 from this table
is recorded in `query_log` with ids, the outcome, counts, the prompt version, the model and tokens,
never the question, the passages or the answer. A refused request (401, 413, 422), a database
failure before the answer (a 503 `not_ready` included) and a cancelled request write no row. If the
write itself fails, that is logged and the answer is still returned.

## `GET /health` and `GET /ready`

`/health` answers 200 while the process serves HTTP and checks nothing else. `/ready` answers 200
when the database is reachable and at the migration revision the code expects, and 503 `not_ready`
otherwise: until `make db-migrate` has run, and again after a deploy whose code expects another
revision. The cause is logged, not returned ([troubleshooting](troubleshooting.md)).

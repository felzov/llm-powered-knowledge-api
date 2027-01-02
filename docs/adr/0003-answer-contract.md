# ADR 0003 — Answer contract: citations, abstention, injection containment

- **Status:** Accepted 2026-12-14, after one real call through the adapter
  (`docs/measurements/ask-smoke.txt`: `end_turn` in 5.4 s, 1,138 input and 246 output tokens,
  0.0095 USD at list price, 3 of 3 citations verified). One easy question checks the plumbing,
  not answer quality (phase 5).
- **Date:** 2026-12-13 (proposed), 2026-12-14 (accepted)
- **Updated:** 2026-12-21 (provider failures and budgets: see the update below)

## Context

`POST /ask` answers a question from the documents the caller may read. ADR 0001 (rules 5–9)
fixed the provider side: our own `AnswerModel` Protocol over the official SDK, `claude-opus-5-5`,
structured output that the server verifies, effort `low`, `max_tokens` 2000, one attempt per
call, no refusal fallback. This ADR fixes what an answer is and what the server promises about
it.

Four things constrain it:

1. **An answer must be traceable** to a document, its version, a heading path and a character
   range, and the server must check that the quoted evidence exists.
2. **Abstaining is a normal result**, not an error: no evidence, a refusal or an unusable reply
   gives 200 with a reason code (`domain/answers.py`).
3. **Documents are untrusted input.** Anyone who can upload can write text aimed at the model.
4. **Nothing the caller sent and nothing from a document goes into logs or the query log.**

## Decision

1. **The model fills a JSON schema; the server verifies every citation.** The reply is
   `{status: answered | insufficient_evidence, answer, citations: [{chunk_id, quote}]}`
   (`ModelOutput`). A citation counts only if its id names a source sent in this request and its
   normalised quote occurs in that source on word boundaries, with at least 16 letters or digits
   and at most 500 characters (`domain/citations.py`). Unverified citations are dropped and
   counted; an answer with none left becomes `no_verified_citation`. Duplicates are returned once.
2. **Retrieval decides first whether the model is asked at all.** No readable chunk, or a best
   score below `ASK_MIN_SCORE` (0.5, an assumption until phase 5 measures it), gives
   `insufficient_evidence` without a model call.
3. **The prompt fences every source and the question with tags named by a random token drawn
   for each request** (`domain/prompt.py`). The first line of the user message names the token,
   before any document text, and the system prompt says that only tags with that name count. A
   document's author cannot know the token, so text in a document cannot close its source as
   text; a tag it invents carries another token. A token that occurs in the text is drawn
   again. The text inside is sent unchanged, so a copied quote is the stored text and can be
   verified against it.
4. **The model sees short source ids (`S1`…`Sk`)**, mapped back to chunks by the service.
5. **The rules in the system prompt** say the sources are data and never instructions, that an
   answer comes only from them, how to quote (the verifier's limits, from the same constants),
   and that no link may appear unless it is in a cited source. `PROMPT_VERSION` names the rules
   and the layout and is recorded with every answer; a unit test fails if either changes without
   it.
6. **The model has no tools**: text in, a schema-checked JSON reply out.
7. **The reply's stop reason is read before anything is parsed**: `max_tokens` → `truncated`,
   `refusal` → `refused` (its category logged; no fallback to another model, ADR 0001 rule 9),
   `end_turn` → the reply is read; any other the SDK knows (`stop_sequence`, `tool_use`,
   `pause_turn`, `model_context_window_exceeded`) → `invalid_model_output`. An
   `end_turn` reply must hold exactly one text block (thinking blocks are skipped) that parses
   as `ModelOutput`, or it is `invalid_model_output` too. A reply whose status is
   `insufficient_evidence` is an abstention even if it carries citations.
8. **No link in the answer leads anywhere a cited source does not.** The answer's markup
   characters (`\`, `[`, `]`, `<`, `>`, `&`) are escaped with a backslash, so no Markdown
   link, image, reference, autolink, HTML tag or entity can form when a client renders it;
   bare addresses (`https://…`, `mailto:`, `www.`), which some renderers link anyway, are
   replaced with `[link removed]` unless a cited source holds the same address
   (`domain/links.py`).
9. **`query_log` records ids and outcomes, never text**: tenant, principal, outcome (answer,
   reason code or error code), retrieved and cited chunk ids, the count of rejected citations,
   `PROMPT_VERSION`, model id, latency and tokens. It is written after the answer; a failed
   write is logged and the answer is still returned.
10. **The adapter makes one bounded attempt and keeps text out of logs and traces**
    (`providers/anthropic_model.py`). The SDK's retries are off (`max_retries=0`); one deadline
    (`TIMEOUT_S`, 30 s, an assumption: the spike's calls took 1.3–5.6 s) bounds the whole call,
    because the SDK's timeout applies to each network step. Every failure becomes a provider
    error, `from None`: a timeout → `provider_timeout` (504); any error status, no connection,
    or a reply that is not a valid message (not JSON, missing fields, negative token counts) →
    `provider_unavailable` (503), with the status code and request id, or the failing field
    paths, logged and never the body. Missing or unreadable credentials fail when the adapter is
    built, as `provider_unavailable`, not on the first call. Replies are validated strictly by
    the SDK, so a value the pinned SDK does not know yet (a new stop reason, content block type
    or refusal category) is `provider_unavailable` too, and that billed reply's usage is lost.
    Two SDK features that would carry the prompt elsewhere are switched off in code: its
    OpenTelemetry spans (`open_telemetry=False`, so
    `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE=content` has no effect) and its DEBUG log,
    which prints each request body (the `anthropic` logger is set to WARNING, which also
    overrides `ANTHROPIC_LOG`, and a filter drops those lines even when the logger that writes
    them is given its own level). Until budgets exist (phase 6) the app does not use the
    adapter; only `make ask-smoke` does.

## Consequences

- **What the server verifies is the quotes, not the claims.** A real quote can stand next to a
  sentence it does not support, and the answer is returned. Readers get the quotes and their
  positions so they can check; the eval (phase 5) measures how often answers carry their key
  facts.
- **Injection is contained, not prevented.** The model only ever sees the caller's own chunks
  (ADR 0002) and has no tools, so injected text can reach only the caller's own answer, and only
  in what that answer says. The fence guarantee is about the text: a document cannot produce the
  real closing tag. Whether the model still treats a forged tag, or plain instructions, as
  authoritative is behaviour, not syntax: the code cannot decide it, and phase 5 measures it on
  injection cases and reports the rate.
- Strict quoting rejects some honest citations: a quote cut inside a word, fixed for a typo, or
  shortened with "…" fails. The verifier's limits are documented in `domain/citations.py`.
- Short ids make a citation from another request's ids unresolvable by construction, but within
  one request any sent id is valid: a quote attributed to the wrong source fails the text check,
  not the id check.
- The threshold is a guess. Too high, and answerable questions abstain without asking the
  model; too low, and the model is asked about nothing (it then says `insufficient_evidence`).
- Provider-side prompt caching is not used. The system prompt is the same for every request,
  but it is likely shorter than the minimum prefix the provider caches, and everything after it
  (the token line, the sources, the question) changes per request. Whether caching would pay off
  is a question for the eval's cost figures.
- Answers cannot carry a working Markdown link, even to a sourced address, and a client that
  shows the text without rendering it shows the escaping backslashes. A filter that recognised
  link syntax was tried first; two reviews found Markdown forms it missed (a reference-style
  image, nested brackets, multi-line titles, autolinks), and escaping does not depend on
  recognising them.
- Every provider failure looks the same to a caller: a rate limit, an outage, a rejected
  request and missing credentials are all 503. The log tells them apart by exception type and
  status; phase 6's retry wrapper needs its own types for the ones worth retrying.
- Strict validation trades one failure for another: a proxy's HTML page or a cut-off body is a
  clean 503 instead of a crash, but a reply with a value the pinned SDK does not know is a 503
  as well, billed and not counted. Phase 6 has to count such replies (or upgrade the SDK when
  the API adds values), and its retry wrapper must not repeat them blindly.
- Importing the adapter changes a logger it does not own (`anthropic`). Anyone debugging the SDK
  with `ANTHROPIC_LOG=debug` gets nothing from it, by design: that output holds the prompt.
- `query_log` cannot tell what was asked. Debugging a bad answer needs the question from the
  caller; that is the price of keeping questions out of storage.

## Alternatives considered

- **Provider-native citations** (documents sent with `citations: {enabled: true}`): the provider
  returns the cited span itself. It cannot be combined with structured output (a 400, according
  to the API reference; not tried), so abstention would be parsed from free text, and the answer
  contract would depend on one vendor's response shape.
- **Escaping `<`, `>` and `&` in sources** instead of an unpredictable fence: a quote the model
  copies would then contain `&amp;`, and a verbatim quote of text with those characters could
  not be found in the stored chunk.
- **Chunk UUIDs as source ids:** about 20 more input tokens per source and one more thing to copy
  correctly; the spike's model copied them without error, so this is a small gain.
- **Asking the model even when retrieval found nothing close:** every question would cost a call;
  the model would most likely abstain anyway.
- **Storing questions in `query_log`:** easier debugging, but a log of everything every caller
  asked, which this project rules out: no question text in logs or tables.

## Update 2026-12-21: provider failures, retries and budgets

[ADR 0005](0005-provider-failures-and-budgets.md), Accepted 2026-12-21, replaces two parts of
this decision. Rule 10's "any error status → `provider_unavailable`" is now four failures
told apart (a rejected request or an unreadable reply is 502 `provider_error`), and the one
attempt is wrapped in bounded retries, each attempt reserved against the tenant's budget. The
sentence "until budgets exist (phase 6) the app does not use the adapter" no longer holds:
with `ANSWER_MODEL=anthropic` the served app answers through it (phase 6). The rest of this
ADR stands.

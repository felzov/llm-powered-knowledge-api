# Guarantees

What this API promises, how each promise is kept, the tests that prove it, and what it does not
cover. Each test is named as pytest takes it, so one can be run as it stands:
`uv run --locked pytest "<test>"`. Those under `tests/integration/` need `make up` and
`TEST_DATABASE_URL` (the `Makefile` holds the value). `tests/unit/test_guarantees.py` fails if a
test named here no longer exists; it cannot tell whether the test still proves the sentence above
it.

All of these run against fake providers or a mock transport, never a real model. They prove what
the server does with a reply, not how good replies are: that is measured by the evaluation
([README](../README.md#evaluation-results), [ADR 0004](adr/0004-evaluation-method.md)).

## 1. Access is decided before retrieval

A search or a question reaches only chunks of documents that are in the caller's tenant and shared
with one of the caller's groups.

**How:** one SQL statement searches chunks (`data/retrieval.py`), and the functions that run it
need the caller. The condition (`data/visibility.py`) is in its `WHERE`, so a forbidden chunk is
dropped before ranking and takes no place in the top `k`.

**Proven by:**

- `tests/integration/test_retrieval.py::test_a_forbidden_nearest_chunk_is_not_returned_and_takes_no_place`
- `tests/integration/test_retrieval.py::test_the_tenant_is_checked_as_well_as_the_groups`
- `tests/integration/test_isolation.py::test_every_endpoint_answers_an_outsider_as_if_the_document_did_not_exist`
- `tests/unit/test_vector_access.py::test_only_the_reader_and_the_writer_name_the_chunks_table`,
  `tests/unit/test_vector_access.py::test_only_the_allowed_files_touch_chunks_and_vectors` and
  `tests/unit/test_vector_access.py::test_the_reader_has_one_statement_and_one_way_in`: a second
  query on chunks or vectors fails the build.

**Not covered:** the application enforces this, not the database: there is no row-level security,
and a process with the database password reads everything (ADR 0002). Three things read across
tenants on purpose. `make reindex` reads chunk text and the eval loader chunk positions; nothing
the app serves can import either
(`tests/unit/test_vector_access.py::test_only_the_reindex_script_reaches_the_reindex`,
`tests/unit/test_vector_access.py::test_only_the_eval_loader_reaches_the_inventory`). The app
itself, at startup, counts the chunks without a vector for its model: a number for the log, no
text (`tests/unit/test_vector_access.py::test_the_coverage_only_counts`). The caller's groups are
read once, when the request is authenticated.

## 2. A document you may not read looks like one that does not exist

Reading, updating or deleting it gives the same 404 as an unknown id: same status, body and
headers. Uploading the same bytes does not reveal it either.

**How:** the access condition is part of the statement that selects, updates or deletes the row,
so there is no "found, but forbidden" result to report.

**Proven by:**

- `tests/integration/test_documents_read.py::test_a_document_the_caller_may_not_read_is_exactly_a_missing_one`
- `tests/integration/test_update_api.py::test_a_document_the_caller_may_not_update_is_exactly_a_missing_one`
- `tests/integration/test_upload_limits.py::test_the_same_bytes_in_a_document_the_caller_cannot_read_are_stored_anew`
- `tests/integration/test_isolation.py::test_every_endpoint_answers_an_outsider_as_if_the_document_did_not_exist`

**Not covered:** response times are not compared, so a timing difference is not ruled out.

## 3. The model sees only what the caller may read, and has no tools

Text planted in a document can therefore reach only answers to callers who may read that document,
and cannot make the model act. What comes back is used only if it fits the answer schema;
otherwise the caller gets an abstention, or a 502 if the reply cannot be read at all.

**How:** the prompt is built only from the passages of guarantee 1. The request to the model has a
fixed set of fields, and `tools` is not one of them. The adapter validates the reply.

**Proven by:**

- `tests/integration/test_ask_api.py::test_only_passages_the_caller_may_read_reach_the_model`
- `tests/unit/test_anthropic_model.py::test_the_request_carries_the_cap_effort_schema_and_nothing_else`
- `tests/unit/test_prompt.py::test_text_that_looks_like_a_tag_stays_inside_its_source`
- `tests/unit/test_anthropic_model.py::test_an_end_turn_reply_that_is_not_one_valid_answer_is_invalid_output`
- `tests/unit/test_ask_service.py::test_a_reply_without_a_usable_answer_abstains_and_records_its_tokens`

**Not covered:** prompt injection is contained, not prevented. A planted instruction can still
change what an answer says to a reader of that document. The evaluation found no planted
instruction's marker in any of 18 replies. A model can obey without writing the marker, and that
was those instructions, that model and that day: a measurement, not a guarantee.

## 4. Every citation returned was checked by the server

An answer carries at least one citation, and each one's quote stands word for word in a passage
sent to the model for this question. If none does, the caller gets an abstention, not the answer.

**How:** `domain/citations.py` looks each quote up in the passage it names, on word boundaries and
above a minimum length. Only whitespace and the Unicode form of a letter are normalised: "resume"
does not match "résumé". The answer type refuses to be built without a citation.

**Proven by:**

- `tests/unit/test_citations.py::test_bad_citation_is_rejected`
- `tests/unit/test_citations.py::test_short_real_quotes_are_rejected`
- `tests/unit/test_ask_service.py::test_an_answer_without_a_verified_citation_abstains`
- `tests/unit/test_ask_service.py::test_mixed_citations_keep_only_the_verified_ones_each_once`
- `tests/unit/test_answers.py::test_answered_without_citations_is_rejected`

**Not covered:** the quote is checked, the claim is not. A real quote can stand next to a sentence
it does not support, so an answer can still be wrong (ADR 0003). A quote can also be cut inside a
number written with a comma, a slash or a colon ("500" from "1,500"); the known cases are listed
in `domain/citations.py`.

## 5. A deleted document cannot be retrieved once the delete commits

The document, its chunks and their vectors of every model go in one transaction. An update
replaces the chunks in the same way: a search sees the old version or the new one, never both.

**How:** deleting the row cascades to chunks and vectors; an update deletes and inserts in one
transaction.

**Proven by:**

- `tests/integration/test_isolation.py::test_once_a_delete_commits_no_endpoint_returns_the_document_or_shows_it_to_the_model`
- `tests/integration/test_chunk_schema.py::test_deleting_a_document_deletes_its_chunks_and_their_vectors_only`
- `tests/integration/test_update.py::test_a_search_during_an_update_sees_the_old_chunks_until_the_commit_then_only_the_new`
- `tests/integration/test_update.py::test_a_database_error_while_storing_the_new_version_changes_nothing`

**Not covered:** a request that had already retrieved the passages finishes with them. `query_log`
keeps the ids of deleted chunks, never their text. Backups, PostgreSQL's own files and what the
model provider keeps are outside this project.

## 6. Every paid call is bounded in time, attempts, tokens and money

Each attempt the API makes at the answer model has a timeout and an output token cap, and reserves
its worst case from the tenant's monthly budget first. No budget, or not enough left: 429, and the
model is not called for that attempt (an earlier attempt of the same question may have been).

**How:** retries wrap the budget, which wraps the adapter (`providers/retrying.py`,
`services/budget.py`, `providers/anthropic_model.py`), all inside one deadline. The SDK's own
retries are off. The reservation is one conditional `UPDATE`, so concurrent requests cannot
overbook it (ADR 0005).

**Proven by:**

- `tests/api/test_answer_model_startup.py::test_the_real_model_is_retry_around_budget_around_one_adapter_per_caller`
- `tests/unit/test_anthropic_model.py::test_the_request_carries_the_cap_effort_schema_and_nothing_else`
- `tests/unit/test_anthropic_model.py::test_the_deadline_bounds_a_reply_that_never_finishes`
- `tests/unit/test_anthropic_model.py::test_the_client_is_built_without_retries_tracing_or_lax_validation`
- `tests/unit/test_retrying.py::test_it_gives_up_after_the_last_attempt_with_the_providers_error`
- `tests/unit/test_retrying.py::test_the_deadline_covers_the_waits_and_the_attempts_together`
- `tests/integration/test_budgeted_model.py::test_without_room_for_the_worst_case_the_model_is_never_called`
- `tests/integration/test_budgeted_model.py::test_a_retry_the_budget_refuses_ends_the_call_as_refused_not_unavailable`
- `tests/integration/test_budgeted_model.py::test_twenty_concurrent_calls_never_hold_more_than_the_limit`
- `tests/unit/test_local_embedder.py::test_a_slow_model_is_a_provider_timeout`

**Not covered:** the local embedder has a deadline but no retries and no budget: it costs nothing
per call. The worst case is an estimate, not a bound: it assumes at least 2 characters per input
token, so a reply can cost more than was reserved and `spent` can end above the limit. If settling
fails, `spent` misses that call's cost and the reservation stays held instead. `make eval` and
`make ask-smoke` call the model outside tenant budgets: the first has its own cap
(`EVAL_MAX_COST`), the second makes one call.

## 7. Document text, questions, prompts and keys stay out of logs and errors

This holds at every log level, DEBUG included, for error bodies and for `query_log`.

**How:** errors carry a code and that code's one fixed message. Log lines hold ids, counts and
types. `query_log` has no column for text. API keys are stored as hashes.

**Proven by:**

- `tests/integration/test_log_audit.py::test_no_phase_6_path_logs_returns_or_stores_a_canary`
- `tests/integration/test_ask_api.py::test_neither_the_question_nor_document_text_is_logged_stored_or_returned`
- `tests/integration/test_upload.py::test_document_text_title_and_key_never_appear_in_the_logs`
- `tests/integration/test_update_api.py::test_update_text_title_and_key_never_appear_in_the_logs`
- `tests/integration/test_search.py::test_neither_the_query_nor_the_document_text_is_logged`
- `tests/integration/test_query_log.py::test_the_columns_are_ids_counts_and_names_only`
- `tests/integration/test_auth.py::test_only_the_hash_of_a_key_is_stored`
- `tests/unit/test_errors.py::test_envelope_refuses_any_other_message`

**Not covered:** a failure while the app starts is logged in full by the server (ADR 0002, rule
9); startup reads settings and the database's state, not requests. The tests look for planted
strings on the paths they drive; a path nobody drives is not proven. PostgreSQL's own server log
is not checked. Eval records (`eval/runs/`) hold questions and answers on purpose: their corpus is
public.

## 8. Routes and provider adapters hold no rules

They translate; they do not decide who may read what, what counts as verified, or when a
transaction commits. Those rules are in the domain and the services, except who may read what:
that is part of the SQL, in `data/visibility.py` (guarantee 1).

**How:** the domain imports no other layer, providers know only the domain, and inside the
application package only services open connections or end transactions.

**Proven by:**

- `tests/unit/test_layers.py::test_a_layer_imports_only_what_it_may`
- `tests/unit/test_layers.py::test_only_services_open_connections_or_end_transactions`

**Not covered:** the tests check who imports what, not what the code means: a rule written into a
route would pass them and is left to review. Migrations and `make eval-db` open their own
connections, outside the package.

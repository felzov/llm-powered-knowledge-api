# ADR 0005 — Provider failures, retries and cost budgets

- **Status:** Accepted 2026-12-21, after one real `/ask` through the served app
  (`docs/measurements/ask-api.txt`: 200 answered in 4.5 s, one attempt, 1,190 input and 247
  output tokens charged 0.0097 USD, the reservation settled to exactly that, 3 of 3 citations
  verified). One easy question checks the plumbing, not quality or latency.
- **Date:** 2026-12-18 (proposed), 2026-12-21 (accepted)
- **Updated:** 2027-01-01 (budgets and timings measured over 46 questions: see the update below)

## Context

Until now the served app has answered every question with a fake model that always abstains,
because a real model call costs money and nothing bounded what the API could
spend. The adapter (ADR 0003, rule 10) makes one bounded attempt and maps every failure to one
of two errors: a timeout (504) or `provider_unavailable` (503). That is not enough to put the
real model behind the API:

1. **Not every failure is worth repeating.** A rate limit or an overloaded server may pass in a
   second; a request the provider refuses (a bad key, a model id it does not know, a request it
   cannot accept) will be refused again, and telling the caller "try again later" is wrong.
2. **A timed-out call may still be running and billed.** Repeating it can pay twice for one
   question.
3. **Some replies are billed but cannot be read.** A 200 the pinned SDK cannot parse (a value
   it does not know yet, a cut-off body) carries no usage the server can trust.
4. **Nothing limits spend per tenant.** One caller in a loop can spend without bound; the eval
   has its own cap (`EVAL_MAX_COST`, ADR 0004), the API has none.

What was measured (ADR 0004, first runs): a question takes 2.5 s at the median and 6.2 s at
most, a reply used at most 536 output tokens, and the worst-case estimate was about 4× the
actual cost.

## Decision

1. **Four provider failures, told apart by type** (`providers/errors.py`), each mapped once in
   the adapter and never chained to the SDK's exception (`from None`, as before):

   | Failure | Type | Response | Retried |
   |---|---|---|---|
   | 408, 409, 429, any 5xx (529 included), no connection | `ProviderUnavailableError(retry_after)` | 503 `provider_unavailable` | yes (rule 2) |
   | any other status (400, 401, 403, 404, 413, 422, …) | `ProviderRejectedError` | 502 `provider_error` | never |
   | a 200 that is not a readable message | `ProviderReplyError` | 502 `provider_error` | never |
   | past the deadline | `ProviderTimeoutError` | 504 `provider_timeout` | never |

   The retryable statuses are the ones the SDK itself retries; its `x-should-retry` header is
   not read. `retry_after` is the provider's `retry-after-ms`, else `retry-after`, in seconds;
   an HTTP date, a negative, infinite or unreadable value counts as no hint. A rejection is
   logged at ERROR with its status and request id: it is most often this server's fault (key,
   model id, request shape), and every later request will fail the same way. This replaces ADR
   0003 rule 10's "any error status … → `provider_unavailable`".
2. **Bounded retries around the adapter** (`providers/retrying.py`): at most
   `ASK_MAX_ATTEMPTS` attempts (3), full-jitter backoff (base 0.5 s, cap 4 s; assumptions), the
   whole call inside one deadline `ASK_DEADLINE_S` (60 s), which must be at least one attempt:
   the adapter's 30 s plus a 5 s margin for the reserve and the settlement around it
   (`DB_TIME_MARGIN_S`, an assumption, decided 2026-12-20; checked at startup). The
   provider's `retry_after` replaces the backoff. Another attempt starts only if the wait and
   one whole attempt's time both fit in the time left; otherwise the call ends at once with the
   provider's 503, rather than start an attempt the deadline would cut short (a 504 later,
   maybe billed).
3. **A worst-case price is reserved before every attempt**: input characters ÷ 2
   plus `MAX_TOKENS` output tokens, at list prices, in integer micro-USD (`domain/cost.py`,
   shared with the eval's cap). The reservation is one conditional `UPDATE` on the tenant's row
   in `tenant_budgets` for the current calendar month (UTC): it succeeds only if spent +
   reserved + this estimate stays within the limit. No row, or no room, is 429
   `budget_exceeded`, and the provider is not called. A question below the retrieval threshold
   reserves nothing.
4. **Every attempt is settled in its own transaction, also when cancelled**: the reservation is
   released and the actual cost is added to `spent`, with one `usage_ledger` row per attempt,
   in the period it was reserved in. The actual cost is the reported usage (a reply outside the
   schema included); a timeout, an unreadable reply or a cancellation is charged its worst case
   (it may have been billed, and its usage is unknown); a rejected request is charged nothing;
   an unavailable provider is charged nothing for a status it answered with (429, 5xx) and its
   worst case for a failed or lost connection, which the adapter marks (`maybe_billed`; decided
   2026-12-20). Settling runs shielded from the cancellation that cut the attempt. If settling
   fails, the call's result stands and the failure is logged: the reservation stays held
   (`services/budget.py`).
5. **Answer calls only.** The local embedder costs nothing per call and ingest is bounded by
   size (1 MiB, 200 chunks), so neither is budgeted; the ledger's `kind` column leaves room for
   a paid embedder. The embedder is not retried.
6. **The model's cost settings stay constants** next to `MODEL_ID` (`MAX_TOKENS`, `EFFORT`,
   prices): they are part of what the model is asked and of every eval record, not deployment
   settings.
7. **A database out of reach is 503 `not_ready`, not 500** (decided 2026-12-21): a
   refused or timed-out connection, no free pooled connection, a connection found dead, and
   the SQLSTATEs that say so (class 08, 57P01–57P03, 53300); `data/errors.py`
   `is_database_unreachable`, applied by the request log middleware to whatever a request
   raised. It is logged at ERROR as `database unreachable` with the type and SQLSTATE, then
   the stack frames like any unhandled error (decided 2026-12-22): the check goes by type, so a
   stray `OSError` from a bug would be counted as an outage, and an exhausted pool is usually
   this application's own doing; the frames tell them apart. During an `/ask` reservation the
   budget wrapper logs its own line first, and the reservation may be held (rule 4). A
   statement timeout (57014) and every other database error stay 500 `internal_error`: they
   point at a query, and retrying later would meet the same query.

## Consequences

- A caller can tell "try again" (503, 504) from "this will not work" (502) and "you have spent
  your budget" (429). The log says which status and request id stood behind a 502 or 503.
- A timeout is never retried, so a slow provider costs a caller one 504 rather than three
  billed attempts; the price is that a one-off slow reply is not given a second chance.
- A lost connection is retried, as the SDK itself would. If it dropped after the request
  reached the provider, that attempt may have been billed, so a retry can pay twice for one
  question; from phase 6's budgets on, each attempt is reserved and charged on its own.
- Keeping one whole attempt's time in hand means a failure that came late gets no retry: with
  the defaults (60 s, 30 s per attempt), quick failures get all three attempts, and one that
  took more than about 30 s ends in an immediate 503.
- Reserving the worst case per attempt is pessimistic (about 4× the measured cost): a tenant
  near its limit is refused a question it could have afforded. The estimate is the price of
  never overspending without knowing the reply in advance.
- If the process dies between reserving and settling, the reservation stays until the month
  ends (fail closed); so does one whose settlement failed, and one whose reserve was cut while
  its commit was on the way (the server may have applied it). The last two are logged with the
  tenant, period and amount. `make budget … RELEASE=1` clears a tenant's reservations and is
  meant for while the API is stopped: a call that settles after it would release an amount no
  longer reserved, so settling clamps reserved at 0, logs a warning and still records the cost
  (decided 2026-12-20). A clamped settlement still adds its whole cost to `spent`; only the
  limit check may briefly see less reserved than is in flight. A failed settlement adds
  nothing to `spent` (its reservation stays held instead), so `spent` and the ledger can be
  lower than what the provider billed for that call. On shutdown the app waits up to 10 s for
  settlements still running before it closes the database (decided 2026-12-20); any left are
  logged with their tenant as the event loop cancels them, and their reservations stay held.
  A plain `kill` (SIGTERM) shuts down the same way. A second Ctrl+C or `kill -9` skips the
  wait: after a second Ctrl+C the settlements left are still logged with their tenant as they
  are cancelled, after `kill -9` nothing is. Either way, check `reserved` with the API stopped
  and release it with `make budget … RELEASE=1`.
- A reserve or settlement slower than the 5 s margin can still turn a reply that arrived at the
  adapter's limit into a 504; the attempt is still charged what it cost.
- Each month needs its own `tenant_budgets` row, set by an operator (`make budget`); on the
  first of a month every tenant is refused until it is (decided 2026-12-20: no automatic
  carry-over).
- `spent` can end above the limit: a reply can cost more than its estimate, and what it cost is
  recorded. Only reserving checks the limit.
- A reserve that fails because the database is out of reach is now a 503 like any other
  request that needs the database; like any database failure before the answer, it writes no
  `query_log` row (there is nowhere to write it), and the provider is not called
  (`test_served_answer_model.py`).
- The SDK still validates replies strictly, so a new value in the API (a stop reason, a block
  type) is a 502 until the SDK is upgraded; ADR 0003 accepted that, and budgets now charge it.

## Alternatives considered

- **One error type with the status attached**, the wrapper deciding from the number: every
  caller of the adapter would have to repeat the rule; one type per decision keeps the rule in
  the adapter, where the SDK's errors are known.
- **The SDK's own retries** (`max_retries`): its backoff and deadline are its own, a retry
  would happen inside one attempt's timeout, and no budget could be reserved per attempt.
- **Retrying a timeout**: the first attempt may still be running and billed; a retry doubles
  spend for the slowest questions, which are the most expensive ones.
- **A ledger summed per request instead of a counter**: correct, but two concurrent requests
  could each read the same sum and both pass; a conditional `UPDATE` on one row serialises them
  in the database without an explicit lock.
- **A circuit breaker or a fallback model**: no measured need yet; out of scope.

## Update 2027-01-01: measured through the served app

The golden set's 46 questions were asked once each through the served app with the real model,
under tenant budgets that shared out a cap of 2 USD (`docs/measurements/measure-paid.txt`).
No rule changes.

- **The accounting agrees** (rules 3 and 4): 46 attempts, 0.579144 USD in the ledger, the same
  amount added to `spent`, nothing left reserved.
- **The worst case was 4.0 times the cost** (2.317820 USD), as the first eval runs suggested.
- **The limits were not reached**: the slowest answer took 9.0 s, against 30 s for one attempt and
  60 s for the whole call, so neither was changed. It is slower than the 6.2 s the context above
  quotes; the cause was not examined.
- **Not shown by this run:** there was no provider failure, so retries, the charge for a lost
  connection and a held reservation are still shown by tests only.

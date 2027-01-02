# ADR 0002 — Access control and API keys

- **Status:** Accepted
- **Date:** 2026-12-08
- **Updated:** 2026-12-22 (updates; row-level security stays out)

## Context

Every later feature (search, answers, citations) reads documents on behalf of a caller. If the
rule for who may read what is wrong or applied in the wrong place, a retrieval bug becomes a
cross-tenant leak. So the rule is fixed here, before the first document endpoint exists, and
proven on plain upload, list, get and delete before any model is involved.

What the design has to deliver:

1. **One place decides visibility.** A query that forgets the check must be hard to write and easy
   to see in review.
2. **A caller learns nothing about documents they may not read**: not their content, and not that
   they exist.
3. **A stolen database does not hand out working keys.**
4. **Errors and logs do not carry what the caller sent**: keys, document text, titles.

The model is small on purpose: a *tenant* owns *groups* and *principals*; a principal belongs to
groups; a document belongs to one tenant and to at least one of that tenant's groups; an API key
identifies one principal. There are no users, sessions or sign-up.

## Decision

1. **Visibility is a condition of the SQL query, with the caller as a parameter.** Every query
   that reads or deletes documents takes the `Principal` (id, tenant, group ids) and filters on
   the tenant **and** on membership of one of the caller's groups, in the same statement that
   selects the rows. There is no "load, then check" step and no query function without the
   principal. A principal with no groups reads nothing; that case returns without a query.

2. **A document the caller may not read answers exactly like one that does not exist: 404, the
   same body.** This holds for another tenant's document, a same-tenant document in other groups,
   and an id that is not a UUID at all. Missing and forbidden take the same code path (rule 1
   returns no row in both cases), so there is no second branch whose response could differ.

3. **No roles: whoever may read a document may delete it.** Groups are the only access concept. A
   read/write split would double the matrix of cases to test without a requirement asking for it.

4. **A group the caller names on upload must be one of the caller's own groups.** A group that
   does not exist and a group the caller is not in get the same error, so group names cannot be
   probed.

5. **The API key travels in `Authorization: Bearer kapi_<public id>_<secret>`.** The public id
   selects the key row; it is not secret and may appear in logs. The secret carries at least 256
   bits from the operating system's random source.

6. **Only a SHA-256 hash of the secret is stored, compared in constant time**
   (`hmac.compare_digest`). An unknown public id still performs a comparison against a dummy
   hash, so the two failures cost about the same work in the application. The key is shown once,
   when it is created; it cannot be recovered afterwards.

7. **Every authentication failure is the same 401 with the same body**: no header, malformed,
   unknown id, wrong secret, revoked. A revoked key stays in the table with `revoked_at` set.

8. **Every error response is the envelope `{"error": {"code", "message"}}` with one fixed message
   per code.** The framework's default validation response, which quotes the rejected input, is
   replaced; so are its plain-text 404 and 405. Which field was invalid is not reported.

9. **The application writes its own access line**: method, route template
   (`/documents/{document_id}`), status, duration. The server's own access log prints the path
   and query as sent, so `make run` starts the server with it switched off; a different start
   command has to pass the same flag. An unexpected exception while handling a request is logged
   as its type and stack frames, without its message. A failure during application startup is
   outside this rule: the server logs it in full, and startup reads settings only.

Rules 8 and 9 are built with this ADR (the app skeleton); rules 1 to 7 arrive with the tables,
the auth dependency and the document endpoints in the rest of phase 2, each with its tests.

## Consequences

- The isolation tests can be a matrix over one function per operation: other tenant, same tenant
  and other group, no groups, random UUID, non-UUID. All must produce byte-identical 404s.
- A client cannot tell "you may not" from "no such document". That is the point, and it also
  makes some support questions harder to answer from the outside.
- Validation errors are terse. A client that sends a bad request learns only that it was invalid;
  the route documentation has to carry the rules. This is a usability cost accepted for point 4
  of the Context.
- An unexpected exception's message is lost: debugging starts from the type and the stack frames.
- The fast hash in rule 6 is safe only because the secret is long and random. It would be the
  wrong choice for anything a person chooses or remembers.
- Deleting is as easy as reading (rule 3). A tenant that needs read-only members cannot have them.

**Not covered:**

- **Brute-force protection.** Nothing limits how many keys a client may try. With 256-bit secrets
  guessing is not practical, but there is also no lockout, alerting or rate limit.
- **Timing of the visibility query.** The database may take measurably different time for a
  document that exists but is hidden than for one that does not exist. Rule 2 is about response
  content, not about timing.
- **Key rotation and expiry.** A key is valid until revoked by hand.
- **The database library's debug logging beyond result rows.** SQLAlchemy's
  `sqlalchemy.engine.Engine` logger at DEBUG prints every row a statement returns (key hashes,
  titles), and no engine option hides those. The engine factory therefore puts a filter on
  that logger which drops its DEBUG records, whatever level an operator sets. This covers the
  logger the application's engine uses today; an engine given a `logging_name`, the database
  driver's own logging and PostgreSQL's server log are not covered.
- **A database outage during a request.** It is answered with a 500 `internal_error`, the same
  as a bug, although `/ready` reports 503 at that moment. The log line names the exception type
  and PostgreSQL's error code, so an operator can tell them apart; a client cannot. *Updated
  2026-12-21:* a database out of reach is now 503 `not_ready` (ADR 0005, rule 7); a slow or
  failing query is still a 500.
- **Database roles.** The application connects as one role that can read every tenant's rows;
  rule 1 is enforced by the application's queries, not by the database (see the first
  alternative).

## Alternatives considered

**Row-level security (RLS) in PostgreSQL instead of rule 1.** Policies on `documents` would make
the database refuse rows of other tenants and groups even if a query forgot its filter, which is
a real second line of defence. Not chosen for now: the caller's tenant and groups would have to be
set on every pooled connection (`SET LOCAL` in each transaction) and reliably reset, the
application would need a non-owner role because table owners bypass policies by default, and
every test would need that setup to mean anything. That is a second mechanism to get right before
the first is proven. The single retrieval function of rule 1 keeps the filter in one visible
place. RLS can be added later behind it without changing the API.

**403 for a document that exists but is not readable.** More conventional and friendlier to
clients, but it confirms that an id exists, and ids can leak through logs or links. It would also
create a second response path that has to be kept identical in everything except the status.

**A slow password hash (Argon2, bcrypt) for keys.** Slow hashes protect low-entropy secrets
against offline guessing. A 256-bit random secret cannot be guessed offline at any hash speed, so
the slowness would add latency and a CPU cost an attacker could use against every request,
without adding protection.

**A custom header such as `X-API-Key`.** Works equally well. `Authorization: Bearer` is what HTTP
clients, proxies and log scrubbers already treat as a credential.

**Roles (reader, writer, admin) per group.** A real product would likely need them. Here nothing
requires them, and each role multiplies the isolation matrix.

**Returning field-level validation errors.** Helpful to clients, and possible to do safely by
returning field names without values. Not done now because the inputs are few (a document id in
the path, a `limit` query parameter, headers and a raw body) and the cases a client has to tell
apart get their own stable error codes; a generic field list would add a second error shape.

## Update 2026-12-22: updating a document; row-level security stays out

- **Who may update.** Whoever may read a document may replace its text and title
  (`PUT /documents/{id}`), as with delete: there are still no roles. The check is in the
  `UPDATE` statement itself, with the same condition as every read, so a document the caller
  may not read answers the same 404 as a missing one, byte for byte.
- **The groups never change in an update.** Changing who may read a document is an access
  change of its own, not designed here; a `Document-Groups` header on an update is refused with
  422 rather than ignored, so a caller cannot believe they changed the sharing.
- **Row-level security is still not added** (decided 2026-12-22). The reasons in
  the first alternative stand; phase 7 plans one isolation test across every endpoint
  instead (not built at this update; since then `tests/integration/test_isolation.py`). Rule 1
  is therefore still enforced by the application's queries only.

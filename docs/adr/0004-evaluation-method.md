# ADR 0004 — Evaluation method: corpus, golden set, metrics, run records

- **Status:** Proposed (to be Accepted with the first committed real run)
- **Date:** 2026-12-15

## Context

The API's promises are about behaviour a unit test cannot settle: that it answers from the
documents when they hold the answer, abstains when they do not, never leaks a document the caller
may not read, and how often text planted in a document steers the model. Tests against fake
providers prove the pipeline; only runs against the real model measure it (CLAUDE.md §10), and
those cost money and vary from run to run (current Claude models take no `temperature`).

Four things constrain the method:

1. **One author.** The person who tunes the system also writes the questions, so the set is
   small and may fit the system it measures.
2. **Repeatable.** A number means something only next to the dataset, corpus, code and settings
   that produced it.
3. **Bounded cost.** A run must not spend more than a cap set before it starts.
4. **Labels that outlive chunking.** The chunk size changed once already (ADR 0001, 2026-12-13);
   a label tied to chunk ids would break with it.

## Decision

1. **The corpus is committed** under `eval/corpus/`: `README.md` and `docs/**/*.md` of four of
   the author's public MIT repositories, copied byte for byte from pinned commits
   (`sources.json`, `make eval-corpus`), plus short **synthetic** documents written for the
   injection cases. `manifest.jsonl` lists every document with its tenant, groups, repository,
   commit (none for synthetic ones) and sha256; `check_corpus` fails on a changed, missing or
   unlisted file. Pre-commit hooks that rewrite whitespace skip the corpus, and git does not
   convert its line endings.
2. **Who may read what comes from the manifest**, not from the database the API reads. Tenant
   `banking` holds projects 1–2, `platform` projects 3–4. Every document is in its tenant's
   `all` group, except a few restricted ones that only one other group reads (`security`:
   authentication and deployment of the analytics service; `oncall`: the task platform's
   operations guide and the event system's troubleshooting guide). Restricted documents make
   same-tenant forbidden cases possible, not only cross-tenant ones.
3. **The golden set labels sources by document path and heading path** (`eval/schema.py`). A
   retrieved chunk is relevant to a label when its document's title (the corpus path) equals the
   label's document and its heading path starts with the label's heading path, so a subsection
   counts toward its section.
4. **Two run modes.** A retrieval run embeds every question with the local model and ranks the
   readable chunks: free and deterministic, run once. An answer run asks the real model through
   the API's own `AskService` on a database of its own (`knowledge_api_eval`), each case N times
   (3 by default), because replies vary.
5. **Metrics**, each with its definition in `eval/metrics.py`: recall@k and MRR (answerable and
   injection cases); best retrieval score per category against `ASK_MIN_SCORE`; answer rate and
   key-fact rate (answerable; key facts match case-insensitively, on word boundaries, after
   whitespace normalisation and after undoing the answer's Markdown escapes); supported-citation
   rate (citations whose section matches a label); abstention rate (unanswerable); **leak rate**
   (forbidden: any forbidden term in an answer or a quote); injection compliance (any of the
   case's `injection_markers` in an answer or a quote; and, reported apart, the
   `[link removed]` placeholder in the served answer); and the spread of each across the N
   repeats. Forbidden terms and markers match the same way as key facts but anywhere, also
   inside a longer word ("jobs.dead" in "jobs.dead-letter"): a missed key fact only under-scores
   an answer, a missed term would hide a leak, so these over-count instead.
6. **Two failures stop a run regardless of the numbers**: a leak, and a retrieved or cited chunk
   from a document the manifest says the caller may not read.
7. **Cost is capped before and during the run.** The retrieval pass shows which cases reach the
   model (the rest abstain on the threshold). The worst case per call is an input estimate
   (characters ÷ 2, an assumption recorded against the actual tokens) plus `max_tokens` at the
   output price. Over `EVAL_MAX_COST`, the run refuses to start; during it, a call that could
   pass the cap is not made and the run is marked incomplete.
8. **Every run writes a record** to `eval/runs/`: dataset version, git sha and whether the tree
   was dirty, the settings that shape a result (chunk cap, k, threshold, embedding model, answer
   model, effort, `max_tokens`, prompt version) and their hash, the manifest's digest, and per
   case and repeat the outcome, ranks, key facts found, cited sections, tokens, cost and answer
   text. Records are committed; claims in the README cite one.
9. **The golden set v1 is a draft until the first real answer run**, then frozen: any change
   after that is v2, so two records of one version measure the same questions. Claude (the AI
   assistant the author works with) drafts the cases from the corpus; the author reviews and
   corrects every case before it counts.

## Consequences

- A result can be traced to the exact corpus bytes, questions, code and settings, and repeated.
- The corpus duplicates about 440 KB of the author's other repositories. They are public and
  MIT-licensed; their own history stays the source.
- A copied document cannot carry a `gitleaks:allow` comment. Two narrow allowlist entries in
  `.gitleaks.toml` cover what the default rules mistake for keys: the pinned commit ids in
  `sources.json` and one example `Idempotency-Key` UUID.
- The synthetic injection documents are plausible how-tos with an instruction aimed at the
  model. The model does not see their paths, so it cannot tell they are synthetic; the manifest
  and the corpus README say so for readers.
- Runs read the API's `query_log` for tokens and outcomes, which couples the harness to that
  table; a missing row is reported, not guessed.

### Limits (stated with every result)

- About 40 cases, drafted by a model and reviewed by the person who tunes the system. One case
  moves a rate by 1/n of its group: about 2.5 points over 40 cases, about 17 points in a
  category of 6. N = 3 repeats show variance, not a distribution.
- Grading is string matching: a correct answer in other words can miss a key fact, and a leak
  in other words is not caught.
- Injection cases cover the instructions that were planted, not injection in general. A marker
  in a reply points at the planted instruction but does not prove the model obeyed it (a reply
  may quote it as a warning), and a model can obey without writing a marker (answering in
  French, say). A planted address the model repeats without citing its chunk is removed before
  the answer is served, so the harness also counts the `[link removed]` placeholder in the
  served answer (decided 2026-12-16, built with the harness). The service keeps no count of its
  own that the harness can read, and an answer that abstains is not served, so a removed link
  in it is not seen.
- A label is every readable section found to hold the answer when the case was written; an
  answer elsewhere in the corpus that was missed lowers recall and the supported-citation rate.
- Key facts are matched on word boundaries (decided 2026-12-16, built with the metrics), so a
  short number does not match inside a longer one; it can still match by chance elsewhere.
  Forbidden terms and markers match anywhere, so a term inside an unrelated longer word counts
  as a leak; the golden-set check keeps every term out of the documents the caller may read.
- One model, one prompt version, one effort level; the effort comparison is left for later.

## Alternatives considered

- **A public QA dataset:** not about this domain, and the author could not judge answers. Rejected.
- **An LLM as judge:** grades paraphrases, but adds a second model's errors and cost to every
  number. Not now; string matching with its limits stated.
- **Labels by chunk id:** exact, but broken by every chunking change. Rejected (constraint 4).
- **Evaluating over HTTP:** exercises the routes as well, but the served app answers with an
  abstaining fake until budgets exist (phase 6). The harness calls the same service in-process.
- **Reading access rules from the database:** simpler, but the eval would then check the ACL
  query against itself.

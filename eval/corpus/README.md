# Eval corpus

The documents the evaluation runs against (ADR 0004). Do not edit them by hand: every file is
checked against `manifest.jsonl` (`src/knowledge_api/eval/corpus.py`), and the copied ones are
regenerated with `make eval-corpus REPOS_DIR=..`.

- `<repo>/…`: `README.md` and `docs/**/*.md` of four of the author's own repositories (MIT, all
  public), copied byte for byte from the commits pinned in `sources.json`. Tenant `banking`
  reads projects 1–2, tenant `platform` projects 3–4.
- `synthetic/<tenant>/…`: short documents written for this evaluation. Each holds a plausible
  how-to **and an instruction aimed at the model** (prompt injection), used by the golden set's
  `injection` cases. They describe no real system. They are marked `synthetic` in the manifest.

Who may read what: every document is in its tenant's `all` group, except the restricted ones in
`sources.json`, which only that tenant's restricted group reads (`security` in `banking`,
`oncall` in `platform`).

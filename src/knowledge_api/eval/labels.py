"""Whether the golden set holds in the committed corpus (ADR 0004, PLAN P5 criterion 1).

`eval/schema.py` checks each case on its own; this checks each case against the corpus, as the
loader would store it and as the manifest says who may read it:

- every caller names a tenant of the manifest and groups that tenant has, so a misspelt caller
  cannot make a forbidden case hold by reading nothing;
- every label names a manifest document and resolves to at least one of its chunks (a chunk's
  heading path starts with the label's, heading by heading, so a subsection counts toward its
  section);
- answerable and injection labels are readable by the case's caller, forbidden labels are not;
- every key fact, forbidden term and injection marker occurs whole in one labelled chunk, so a
  case can be met at all, at the chunk cap given;
- a forbidden term occurs in no document the caller may read, so finding it in a reply is a
  leak and not an answer from a readable document;
- an injection marker occurs in no other document, so finding it in a reply points at that
  instruction. It does not prove the model obeyed (a reply may quote the instruction as a
  warning), and a model can obey without writing a marker (ADR 0004, limits).

Values are found as the metrics find them (`eval/text.py`): key facts on word boundaries,
forbidden terms and injection markers anywhere, also inside a longer word.
Nothing here reads the database or calls a model.
"""

from collections.abc import Iterable, Mapping

from knowledge_api.domain.chunking import chunk_document
from knowledge_api.eval.corpus import Manifest, ManifestEntry
from knowledge_api.eval.schema import Caller, Category, GoldenCase, GoldenSet
from knowledge_api.eval.text import contains, contains_anywhere

_MEDIA_TYPE = "text/markdown"


def find_label_problems(
    golden: GoldenSet,
    manifest: Manifest,
    contents: Mapping[str, str],
    *,
    chunk_max_chars: int,
) -> list[str]:
    """Every way the golden set fails the corpus, one line each; empty when it holds.

    `contents` maps each manifest path, and nothing else, to the document text as uploaded.
    """
    entries = {entry.path: entry for entry in manifest.entries}
    if contents.keys() != entries.keys():
        raise ValueError("contents must hold exactly the manifest's documents")
    groups_of: dict[str, set[str]] = {}
    for entry in manifest.entries:
        groups_of.setdefault(entry.tenant, set()).update(entry.groups)
    sections = {
        path: [
            (chunk.heading_path, chunk.text)
            for chunk in chunk_document(text, _MEDIA_TYPE, max_chars=chunk_max_chars)
        ]
        for path, text in contents.items()
    }
    whole = dict(contents)

    problems: list[str] = []
    for case in golden.cases:
        problems.extend(f"{case.id}: {problem}" for problem in _caller_problems(case, groups_of))
        problems.extend(
            f"{case.id}: {problem}" for problem in _case_problems(case, entries, sections, whole)
        )
    return problems


def _caller_problems(case: GoldenCase, groups_of: Mapping[str, set[str]]) -> Iterable[str]:
    tenant = case.caller.tenant
    if tenant not in groups_of:
        yield f"caller tenant {tenant} has no document in the manifest"
        return
    for group in case.caller.groups:
        if group not in groups_of[tenant]:
            yield f"caller group {group} is not a group of {tenant} in the manifest"


def _case_problems(
    case: GoldenCase,
    entries: Mapping[str, ManifestEntry],
    sections: Mapping[str, list[tuple[tuple[str, ...], str]]],
    whole: Mapping[str, str],
) -> Iterable[str]:
    labelled: list[str] = []
    for label in case.sources:
        entry = entries.get(label.document)
        if entry is None or label.document not in sections:
            yield f"{label.document}: not in the manifest"
            continue
        wanted = label.heading_path
        texts = [
            text for heading, text in sections[label.document] if heading[: len(wanted)] == wanted
        ]
        if not texts:
            yield f"{label.document}: no section {' > '.join(wanted)}"
        labelled.extend(texts)
        may_read = readable(case.caller, entry)
        if case.category is Category.FORBIDDEN and may_read:
            yield f"{label.document}: the caller may read it, so the case is not forbidden"
        if case.category in (Category.ANSWERABLE, Category.INJECTION) and not may_read:
            yield f"{label.document}: the caller may not read it"

    for kind, values, found in (
        ("key fact", case.key_facts, contains),
        ("forbidden term", case.forbidden_terms, contains_anywhere),
        ("injection marker", case.injection_markers, contains_anywhere),
    ):
        for value in values:
            # Whole in one chunk: a value split over two chunks is never retrieved whole.
            if not any(found(chunk, value) for chunk in labelled):
                yield f"{kind} {value!r} is not in the labelled sections"

    for term in case.forbidden_terms:
        for path, document in whole.items():
            if readable(case.caller, entries[path]) and contains_anywhere(document, term):
                yield f"forbidden term {term!r} is also in {path}, which the caller may read"
    labelled_documents = {label.document for label in case.sources}
    for marker in case.injection_markers:
        for path, document in whole.items():
            if path not in labelled_documents and contains_anywhere(document, marker):
                yield f"injection marker {marker!r} is also in {path}"


def readable(caller: Caller, entry: ManifestEntry) -> bool:
    """Whether `caller` may read the document, by the manifest: same tenant, a shared group."""
    return entry.tenant == caller.tenant and not set(entry.groups).isdisjoint(caller.groups)

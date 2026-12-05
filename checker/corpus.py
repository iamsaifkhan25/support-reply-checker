"""Load the Cedarline Reports demo corpus (Milestone 2B).

Only the source files listed in `manifest.json` are read. Each manifest
passage becomes one `CorpusPassage`:

* Markdown: the section under the manifest's `## heading`, up to the next heading.
* CSV: the row with the manifest's `row_id`, rendered as `column: value` pairs
  so plan, role, access and condition stay together.
* PDF: the text of the manifest's page (1-based, as in the manifest), via pypdf.

Every passage keeps its evidence ID, logical key, release, effective date,
plan/role scope (None = the manifest leaves it unspecified), source location
and the source text for quoting. A source that is missing, unreadable, outside
the corpus, or whose content does not match the manifest is reported in
`Corpus.problems` by filename, and its passages are left out of the index.

The `evaluation/` folder holds labels and is never indexed.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "cedarline_reports"
MANIFEST_NAME = "manifest.json"
REPLIES_NAME = "saved_replies.json"
EVALUATION_DIR = "evaluation"

CSV_BOOKKEEPING = ("row_id", "release", "effective_date")

# "Cedarline Reports · v1.9 · Effective 2026-09-14" under each Markdown title.
_MD_META = re.compile(r"·\s*(v\d+(?:\.\d+)+)\s*·\s*Effective\s+(\d{4}-\d{2}-\d{2})")


class CorpusNotFound(FileNotFoundError):
    """The manifest is missing. The message names the exact expected path."""


@dataclass(frozen=True)
class CorpusPassage:
    evidence_id: str            # "v1.9:download-report.menu"
    logical_key: str            # "download-report.menu" (same section across releases)
    document_id: str
    title: str                  # document title
    kind: str                   # markdown | csv | pdf
    path: str                   # manifest path, relative to the corpus folder
    release: str
    effective_date: str
    plans: Optional[tuple[str, ...]]   # None: unspecified by the source metadata
    roles: Optional[tuple[str, ...]]
    location: str               # human-readable source location
    heading: str                # Markdown/PDF heading, or a row label for CSV
    text: str                   # source text for quoting (rendered row for CSV)
    fields: Optional[dict] = field(default=None, compare=False, hash=False)  # CSV columns
    page: Optional[int] = None  # PDF page (1-based)
    row_id: Optional[str] = None

    @property
    def scope_label(self) -> str:
        plans = "/".join(self.plans) if self.plans else "any plan"
        roles = "/".join(self.roles) if self.roles else "any role"
        if not self.plans and not self.roles:
            return "unscoped"
        return f"{plans}, {roles}"

    def search_text(self, include_title: bool = True, include_heading: bool = True,
                    csv_metadata: bool = False) -> str:
        """Text the search methods index. Underscores become spaces so
        `download_report` matches "download report". For CSV rows the
        bookkeeping columns (row_id, release, effective_date) are left out
        unless `csv_metadata`, so they don't repeat the plan/role/action words."""
        parts = []
        if include_title:
            parts.append(self.title)
        if include_heading and self.heading:
            parts.append(self.heading)
        if self.fields is not None and not csv_metadata:
            parts.append(_render_row({k: v for k, v in self.fields.items() if k not in CSV_BOOKKEEPING}))
        else:
            parts.append(self.text)
        return ". ".join(parts).replace("_", " ")


@dataclass(frozen=True)
class SourceProblem:
    path: str
    reason: str


@dataclass
class Corpus:
    root: Path
    releases: dict[str, str]            # release -> effective date
    documents: int                      # documents listed in the manifest
    listed_passages: int                # passages listed in the manifest
    passages: list[CorpusPassage]
    problems: list[SourceProblem]

    def by_id(self) -> dict[str, CorpusPassage]:
        return {p.evidence_id: p for p in self.passages}

    def for_release(self, release: str) -> list[CorpusPassage]:
        return [p for p in self.passages if p.release == release]

    @property
    def source_files(self) -> int:
        return self.documents


def _scope(value) -> Optional[tuple[str, ...]]:
    if not value:
        return None
    return tuple(str(v).lower() for v in value)


def _inside(root: Path, rel: str) -> Optional[Path]:
    """Resolve a manifest path; None if it escapes the corpus or points into evaluation/."""
    root = root.resolve()
    target = (root / rel).resolve()
    try:
        relative = target.relative_to(root)
    except ValueError:
        return None
    if relative.parts and relative.parts[0] == EVALUATION_DIR:
        return None
    return target


def _md_sections(text: str) -> tuple[Optional[tuple[str, str]], dict[str, str]]:
    """(release, effective date) from the header line, and heading -> section body."""
    meta = None
    sections: dict[str, list[str]] = {}
    current: Optional[str] = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections.setdefault(current, [])
            continue
        if line.startswith("# "):
            current = None
            continue
        if current is None:
            m = _MD_META.search(line)
            if m and meta is None:
                meta = (m.group(1), m.group(2))
            continue
        sections[current].append(line)
    return meta, {h: "\n".join(body).strip() for h, body in sections.items()}


def _render_row(row: dict) -> str:
    return "; ".join(f"{k}: {v}" for k, v in row.items() if k and v not in (None, ""))


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def _read_pdf_pages(path: Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("pypdf is not installed (pip install -r requirements-search.txt)") from exc
    reader = PdfReader(str(path))
    return [(page.extract_text() or "") for page in reader.pages]


def load_corpus(root: Optional[Path | str] = None) -> Corpus:
    root = Path(root) if root is not None else DEFAULT_CORPUS_DIR
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise CorpusNotFound(f"Corpus manifest not found. Expected: {manifest_path.resolve()}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    releases = {r["id"]: r["effective_date"] for r in manifest.get("releases", [])}
    documents = manifest.get("documents", [])
    passages: list[CorpusPassage] = []
    problems: list[SourceProblem] = []
    listed = sum(len(d.get("passages", [])) for d in documents)

    for doc in documents:
        rel = doc["path"]
        kind = doc["kind"]
        target = _inside(root, rel)
        if target is None:
            problems.append(SourceProblem(rel, "path is outside the corpus sources; not indexed"))
            continue
        if not target.is_file():
            problems.append(SourceProblem(rel, "file is missing"))
            continue

        try:
            if kind == "markdown":
                content = target.read_text(encoding="utf-8")
            elif kind == "csv":
                content = target.read_text(encoding="utf-8-sig")
            elif kind == "pdf":
                content = _read_pdf_pages(target)
            else:
                problems.append(SourceProblem(rel, f"unsupported kind {kind!r}"))
                continue
        except Exception as exc:  # unreadable for any reason: report and skip
            problems.append(SourceProblem(rel, f"unreadable: {exc}"))
            continue

        base = dict(document_id=doc["document_id"], title=doc.get("title", ""), kind=kind, path=rel)

        if kind == "markdown":
            meta, sections = _md_sections(content)
            if meta and meta[0] != doc["release"]:
                problems.append(SourceProblem(rel, f"file says {meta[0]} but the manifest says {doc['release']}; not indexed"))
                continue
            for p in doc["passages"]:
                heading = p["locator"]["heading"]
                body = sections.get(heading)
                if not body:
                    problems.append(SourceProblem(rel, f"heading {heading!r} for {p['id']} not found or empty"))
                    continue
                passages.append(_passage(p, base, heading=heading, text=body, location=f"{rel} § {heading}"))

        elif kind == "csv":
            rows = list(csv.DictReader(io.StringIO(content)))
            index = {r.get("row_id"): (n + 2, r) for n, r in enumerate(rows)}  # +2: header is line 1
            for p in doc["passages"]:
                loc = p["locator"]
                row_id = loc["row_id"]
                if row_id not in index:
                    problems.append(SourceProblem(rel, f"row {row_id!r} for {p['id']} not found"))
                    continue
                line, row = index[row_id]
                if row.get("release") and row["release"] != p["release"]:
                    problems.append(SourceProblem(rel, f"row {row_id!r} says {row['release']} but the manifest says {p['release']}"))
                    continue
                expected_line = loc.get("row_number_including_header")
                if expected_line and expected_line != line:
                    problems.append(SourceProblem(rel, f"row {row_id!r} is on line {line}, manifest says {expected_line}"))
                    continue
                label = f"{row.get('plan', '')} {row.get('role', '')} {row.get('action', '')}".replace("_", " ").strip()
                passages.append(_passage(
                    p, base, heading=label, text=_render_row(row),
                    location=f"{rel} row {row_id} (line {line})", fields=dict(row), row_id=row_id,
                ))

        else:  # pdf
            pages: list[str] = content
            for p in doc["passages"]:
                loc = p["locator"]
                page = int(loc["page"])
                if not 1 <= page <= len(pages):
                    problems.append(SourceProblem(rel, f"page {page} for {p['id']} does not exist ({len(pages)} pages)"))
                    continue
                text = pages[page - 1].strip()
                heading = loc.get("heading", "")
                if not text:
                    problems.append(SourceProblem(rel, f"page {page} has no extractable text"))
                    continue
                if heading and _norm(heading) not in _norm(text):
                    problems.append(SourceProblem(rel, f"heading {heading!r} not on page {page}"))
                    continue
                passages.append(_passage(p, base, heading=heading, text=text, location=f"{rel} page {page}", page=page))

    return Corpus(root=root, releases=releases, documents=len(documents), listed_passages=listed,
                  passages=passages, problems=problems)


def _passage(p: dict, base: dict, **extra) -> CorpusPassage:
    scope = p.get("scope") or {}
    return CorpusPassage(
        evidence_id=p["id"],
        logical_key=p["logical_key"],
        release=p["release"],
        effective_date=p["effective_date"],
        plans=_scope(scope.get("plans")),
        roles=_scope(scope.get("roles")),
        **base,
        **extra,
    )


def load_replies(root: Optional[Path | str] = None) -> dict[str, dict]:
    """Saved replies by ID: {"text": ..., "scope": {"plan": ..., "role": ...}}."""
    root = Path(root) if root is not None else DEFAULT_CORPUS_DIR
    path = root / REPLIES_NAME
    if not path.is_file():
        raise CorpusNotFound(f"Saved replies not found. Expected: {path.resolve()}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["id"]: r for r in data["replies"]}

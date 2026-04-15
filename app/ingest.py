from __future__ import annotations

import argparse
import re
from pathlib import Path

from pypdf import PdfReader

from .config import get_settings
from .retrieval import Chunk, index_chunks, reset_collection
from .schemas import PolicyType

POLICY_FROM_FILENAME: dict[str, PolicyType] = {
    "auto": "auto",
    "home": "home",
    "health": "health",
    "life": "life",
}

# A clause heading looks like "1. Coverage", "2.1 Exclusions", "ARTICLE V — Claims".
_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?)|(?:ARTICLE\s+[IVXL]+))\s+[A-Z][A-Za-z0-9 ,\-\(\)/&]{2,80}$"
)


def _detect_policy_type(filename: str) -> PolicyType:
    stem = Path(filename).stem.lower()
    for key, pt in POLICY_FROM_FILENAME.items():
        if key in stem:
            return pt
    return "unknown"


def _split_into_clauses(page_text: str) -> list[tuple[str, str]]:
    """Return [(heading, body), ...] for a single page.

    Splits on heading-shaped lines so each chunk is a self-contained clause. If a
    page has no recognizable headings, the whole page is one chunk under a
    synthesized heading — preferable to a fixed-size split because adjusters cite
    by clause, not by token offset.
    """
    lines = page_text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Preamble"
    current_body: list[str] = []
    for line in lines:
        stripped = line.strip()
        if _HEADING_RE.match(stripped):
            if current_body:
                sections.append((current_heading, current_body))
            current_heading = stripped
            current_body = []
        else:
            if stripped:
                current_body.append(stripped)
    if current_body:
        sections.append((current_heading, current_body))

    out: list[tuple[str, str]] = []
    for heading, body in sections:
        text = " ".join(body).strip()
        if len(text) < 40:
            continue
        # Recursive fallback: very long clauses get sub-split on sentence boundaries
        # so a single chunk stays under ~1200 chars (well within the embedder's window).
        if len(text) <= 1200:
            out.append((heading, text))
            continue
        sentences = re.split(r"(?<=[.!?])\s+", text)
        buf: list[str] = []
        size = 0
        for s in sentences:
            if size + len(s) > 1200 and buf:
                out.append((heading, " ".join(buf)))
                buf, size = [], 0
            buf.append(s)
            size += len(s) + 1
        if buf:
            out.append((heading, " ".join(buf)))
    return out


def chunks_from_pdf(path: Path) -> list[Chunk]:
    pt = _detect_policy_type(path.name)
    reader = PdfReader(str(path))
    chunks: list[Chunk] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for heading, body in _split_into_clauses(text):
            chunks.append(
                Chunk(
                    text=body,
                    source_file=path.name,
                    page_number=page_idx,
                    section_heading=heading,
                    policy_type=pt,
                )
            )
    return chunks


def ingest_directory(directory: Path, *, reset: bool = True) -> dict:
    if reset:
        reset_collection()
    pdfs = sorted(directory.glob("*.pdf"))
    total = 0
    per_file: dict[str, int] = {}
    for pdf in pdfs:
        chunks = chunks_from_pdf(pdf)
        n = index_chunks(chunks)
        per_file[pdf.name] = n
        total += n
    return {"files": per_file, "total_chunks": total}


def main() -> None:
    s = get_settings()
    parser = argparse.ArgumentParser(description="Ingest insurance policy PDFs into Chroma.")
    parser.add_argument("--dir", default=s.policies_dir, help="Directory of policy PDFs.")
    parser.add_argument("--no-reset", action="store_true", help="Append instead of resetting the collection.")
    args = parser.parse_args()
    result = ingest_directory(Path(args.dir), reset=not args.no_reset)
    print(f"Indexed {result['total_chunks']} chunks across {len(result['files'])} files:")
    for name, n in result["files"].items():
        print(f"  {name}: {n} chunks")


if __name__ == "__main__":
    main()

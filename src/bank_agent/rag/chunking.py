"""Loading and structure-aware chunking of long policy documents.

Policies are long and heavily cross-referenced ("except under section 4.2"), so naive fixed-size
chunks lose the section a sentence belongs to. Here each chunk is a leaf section of the document,
carries its full heading path and section number, and is only split further when it is too long.
That section number is what the agent cites, and what the verifier checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
SECTION_NO = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")
DOC_ID = re.compile(r"^Document ID:\s*(\S+)", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str  # e.g. "4.2"
    heading_path: str  # e.g. "4. Time Limits > 4.2 Extended Window for Unauthorised Transactions"
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc_id} §{self.section}" if self.section else self.doc_id


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    parts, current = [], ""
    for p in paragraphs:
        if current and len(current) + len(p) > max_chars:
            parts.append(current.strip())
            current = current[-overlap:] + "\n\n"  # carry the tail forward so a split sentence keeps context
        current += p + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def chunk_document(text: str, fallback_id: str, max_chars: int = 1400, overlap: int = 200) -> list[Chunk]:
    doc_id = m.group(1) if (m := DOC_ID.search(text)) else fallback_id
    title = fallback_id
    stack: list[tuple[int, str]] = []  # (level, heading)
    sections: list[tuple[list[str], list[str]]] = []  # (heading path, body lines)
    body: list[str] = []

    def flush():
        # Text before the first section heading is front matter (disclaimer, document ID), not policy.
        if stack and any(line.strip() for line in body):
            sections.append(([h for _, h in stack], list(body)))
        body.clear()

    for line in text.splitlines():
        m = HEADING.match(line)
        if not m:
            body.append(line)
            continue
        level, heading = len(m.group(1)), m.group(2).strip()
        if level == 1:
            title = heading
            continue
        flush()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
    flush()

    chunks: list[Chunk] = []
    for path, lines in sections:
        leaf = path[-1] if path else ""
        section = m.group(1) if (m := SECTION_NO.match(leaf)) else ""
        heading_path = " > ".join(path)
        for i, part in enumerate(_split_long("\n".join(lines).strip(), max_chars, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{section or len(chunks)}:{i}",
                    doc_id=doc_id,
                    doc_title=title,
                    section=section,
                    heading_path=heading_path,
                    text=part,
                )
            )
    return chunks


def load_corpus(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            chunks.extend(chunk_document(load_text(path), fallback_id=path.stem))
    return chunks

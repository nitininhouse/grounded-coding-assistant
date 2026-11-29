"""Decision 1: split each document at its section headings, and split any section
that is still too long into overlapping word windows.

Each chunk keeps a code-written label (document, header line, section) so it is
always clear whose record and which section a piece of text came from.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import MAX_CHUNK_WORDS, OVERLAP_WORDS


@dataclass
class Chunk:
    chunk_id: str  # e.g. "N3#2"
    doc_id: str  # e.g. "N3"
    title: str  # document title (the "# " line)
    header: str  # the line under the title, e.g. "Patient: Patient C ... | Visit: 2026-04-02"
    section: str  # section heading, e.g. "Past Medical History"
    text: str  # original text: the only part ever used as evidence
    context: str = ""  # LLM-written context line, used for search only
    label: str = field(init=False, default="")

    def __post_init__(self):
        parts = [self.doc_id, self.title]
        if self.header:
            parts.append(self.header)
        parts.append(self.section)
        self.label = " | ".join(parts)

    def search_text(self) -> str:
        """What gets embedded and keyword-indexed: label, context line, then the text."""
        return f"{self.label}\n{self.context}\n{self.text}".strip()


def _windows(text: str) -> list[str]:
    """Overlapping word windows, for a single paragraph that is too long on its own."""
    words = text.split()
    step = MAX_CHUNK_WORDS - OVERLAP_WORDS
    return [" ".join(words[i : i + MAX_CHUNK_WORDS]) for i in range(0, len(words), step)]


def _split_long(text: str) -> list[str]:
    """Fallback for an oversized section: group whole paragraphs up to the size limit,
    and cut any paragraph that is too long on its own into overlapping windows."""
    if len(text.split()) <= MAX_CHUNK_WORDS:
        return [text]
    out, current = [], ""
    for p in (p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()):
        if len(p.split()) > MAX_CHUNK_WORDS:
            if current:
                out.append(current)
                current = ""
            out.extend(_windows(p))
        elif current and len(f"{current} {p}".split()) > MAX_CHUNK_WORDS:
            out.append(current)
            current = p
        else:
            current = f"{current}\n\n{p}".strip()
    if current:
        out.append(current)
    return out


def chunk_document(path: Path) -> list[Chunk]:
    doc_id = path.stem.split("_")[0]
    raw = path.read_text()
    title_match = re.search(r"^# (.+)$", raw, re.M)
    title = title_match.group(1).strip() if title_match else doc_id

    # The text between the title and the first section heading is the document header
    # (patient, visit date, effective date). It goes into every chunk's label, not a chunk.
    body = raw[title_match.end():] if title_match else raw
    first_section = re.search(r"^## ", body, re.M)
    preamble = body[: first_section.start()] if first_section else body
    header = " ".join(preamble.split())

    sections = re.split(r"^## (.+)$", body[first_section.start():] if first_section else "", flags=re.M)
    # re.split with a group gives ["", heading1, text1, heading2, text2, ...]
    chunks: list[Chunk] = []
    for heading, text in zip(sections[1::2], sections[2::2]):
        text = text.strip()
        if not text:
            continue
        for piece in _split_long(text):
            chunks.append(Chunk(f"{doc_id}#{len(chunks) + 1}", doc_id, title, header, heading.strip(), piece))
    return chunks

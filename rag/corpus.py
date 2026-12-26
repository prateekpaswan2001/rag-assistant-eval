"""Corpus loading and chunking.

Documents are self written demo technical notes bundled in data/corpus.
They are labelled demo corpus everywhere. They are not copied from any
external source and they do not claim to be official documentation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    metadata: dict = field(default_factory=dict)

    def citation(self) -> str:
        return f"[{self.doc_id}:{self.chunk_id}]"


@dataclass
class Document:
    doc_id: str
    title: str
    path: str
    chunks: list


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_corpus(corpus_dir: str | Path) -> list[Document]:
    """Load markdown docs. First line is '# Title'. '## ' starts a section.

    Chunking rule: one chunk per section, split further only if a section
    grows past about 900 characters, with a one sentence overlap so a fact
    on a boundary is not lost. Every chunk keeps doc id, title and section
    as metadata for citations and filtering.
    """
    corpus_dir = Path(corpus_dir)
    documents: list[Document] = []
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        title = path.stem.replace("-", " ").title()
        if lines and lines[0].startswith("# "):
            title = lines[0][2:].strip()
            lines = lines[1:]
        doc_id = path.stem
        sections: list[tuple[str, list[str]]] = []
        current_name = "overview"
        current: list[str] = []
        for line in lines:
            if line.startswith("## "):
                if current:
                    sections.append((current_name, current))
                current_name = line[3:].strip()
                current = []
            elif line.strip():
                current.append(line.strip())
        if current:
            sections.append((current_name, current))

        chunks: list[Chunk] = []
        for section, paragraphs in sections:
            text = " ".join(paragraphs)
            pieces = _split_long(text)
            for i, piece in enumerate(pieces):
                chunk_id = f"{_slug(section)}-{i}" if len(pieces) > 1 else _slug(section)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        title=title,
                        section=section,
                        text=piece,
                        metadata={"source": "demo corpus, self written", "file": path.name},
                    )
                )
        documents.append(Document(doc_id=doc_id, title=title, path=str(path), chunks=chunks))
    return documents


def _split_long(text: str, limit: int = 900) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in sentences:
        if current and size + len(sentence) > limit:
            pieces.append(" ".join(current))
            current = [current[-1]]  # one sentence overlap
            size = len(current[0])
        current.append(sentence)
        size += len(sentence) + 1
    if current:
        pieces.append(" ".join(current))
    return pieces


def all_chunks(documents: list[Document]) -> list[Chunk]:
    return [chunk for doc in documents for chunk in doc.chunks]

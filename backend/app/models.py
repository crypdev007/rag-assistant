from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4


def new_id() -> str:
    return str(uuid4())


@dataclass
class Section:
    """A contiguous piece of a loaded file (e.g. one PDF page)."""

    text: str
    page: int | None = None


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_name: str
    ordinal: int
    text: str
    page: int | None = None
    embedding: list[float] | None = None


@dataclass
class Document:
    id: str
    name: str
    n_chunks: int
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float

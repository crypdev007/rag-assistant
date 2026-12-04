"""File loading and chunking."""

import io
import re
from pathlib import Path

from pypdf import PdfReader

from .models import Section

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_BLANK_LINES = re.compile(r"\n\s*\n")


class UnsupportedFileType(ValueError):
    pass


def load_bytes(filename: str, data: bytes) -> list[Section]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [
            Section(text=text, page=i + 1)
            for i, page in enumerate(reader.pages)
            if (text := (page.extract_text() or "").strip())
        ]
    text = data.decode("utf-8", errors="replace").strip()
    return [Section(text=text)] if text else []


def _split_units(text: str, size: int) -> list[str]:
    """Split text into paragraph-sized units, each at most `size` characters."""
    units: list[str] = []
    for para in _BLANK_LINES.split(text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
            continue
        for sentence in _SENTENCE_END.split(para):
            if len(sentence) <= size:
                units.append(sentence)
                continue
            words, buf = sentence.split(), ""
            for w in words:  # a single overlong sentence: hard-wrap on words
                if buf and len(buf) + 1 + len(w) > size:
                    units.append(buf)
                    buf = w
                else:
                    buf = f"{buf} {w}".strip()
            if buf:
                units.append(buf)
    return units


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    """Greedily pack paragraphs into chunks of ~`size` chars.

    Each new chunk starts with the last ~`overlap` characters of the previous one (cut at a word
    boundary) so that facts spanning a chunk border stay retrievable.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[str] = []
    current = ""
    for unit in _split_units(text, size):
        if current and len(current) + 2 + len(unit) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if " " in tail and len(tail) == overlap:
                tail = tail[tail.index(" ") + 1 :]
            current = f"{tail}\n\n{unit}".strip()
        else:
            current = f"{current}\n\n{unit}" if current else unit
    if current.strip():
        chunks.append(current)
    return chunks

import pytest

from app.ingest import UnsupportedFileType, chunk_text, load_bytes


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_chunks_respect_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 300 + 60 for c in chunks)
    # every chunk after the first starts with text carried over from its predecessor
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        assert cur.split()[0] in prev


def test_overlong_sentence_is_hard_wrapped():
    chunks = chunk_text("x" * 5 + " " + "word " * 500, size=200, overlap=20)
    assert all(len(c) <= 220 for c in chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("hello", size=100, overlap=100)


def test_load_markdown_and_reject_unknown_type():
    sections = load_bytes("notes.md", b"# Title\n\nSome text.")
    assert sections[0].text.startswith("# Title")
    with pytest.raises(UnsupportedFileType):
        load_bytes("image.png", b"\x89PNG")

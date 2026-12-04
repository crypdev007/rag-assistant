import os

import pytest

from app.llm import FakeEmbedder
from app.models import Chunk, Document, ScoredChunk, new_id
from app.retrieval import InMemoryStore, reciprocal_rank_fusion

TEXTS = {
    "pets.md": "Cats and dogs are popular pets. Dogs need daily walks.",
    "space.md": "The Moon orbits the Earth. Mars has two small moons.",
    "food.md": "Brazilian feijoada is a black bean stew with pork.",
}


def _chunk(cid: str) -> Chunk:
    return Chunk(id=cid, doc_id="d", doc_name="d", ordinal=0, text=cid)


def test_rrf_rewards_items_ranked_well_by_both_lists():
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
    fused = reciprocal_rank_fusion(
        [
            [ScoredChunk(a, 0.9), ScoredChunk(b, 0.8), ScoredChunk(c, 0.1)],
            [ScoredChunk(b, 12.0), ScoredChunk(c, 3.0)],
        ]
    )
    # b: 1/62 + 1/61, c: 1/63 + 1/62, a: 1/61 -> appearing in both lists beats a single top rank
    assert [s.chunk.id for s in fused] == ["b", "c", "a"]


def _fill(store, embedder):
    for name, text in TEXTS.items():
        doc = Document(id=new_id(), name=name, n_chunks=1)
        emb = embedder.embed([text])[0]
        store.add_document(doc, [Chunk(new_id(), doc.id, name, 0, text, None, emb)])


def _check_store(store):
    embedder = FakeEmbedder(256)
    _fill(store, embedder)
    assert {d.name for d in store.list_documents()} == set(TEXTS)

    assert store.vector_search(embedder.embed(["how many moons does mars have"])[0], 1)[0].chunk.doc_name == "space.md"
    assert store.keyword_search("bean stew", 1)[0].chunk.doc_name == "food.md"
    assert store.keyword_search("zzzz qqqq", 3) == []

    pets = next(d for d in store.list_documents() if d.name == "pets.md")
    assert store.delete_document(pets.id)
    assert not store.delete_document(pets.id)
    assert all(s.chunk.doc_name != "pets.md" for s in store.keyword_search("dogs walks", 5))


def test_in_memory_store():
    _check_store(InMemoryStore())


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to run against Postgres")
def test_pgvector_store():
    import psycopg

    from app.retrieval import PgVectorStore

    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS documents;")
    _check_store(PgVectorStore(url, 256))

"""The RAG pipeline: ingest -> retrieve (hybrid) -> generate a cited answer."""

import re
from dataclasses import dataclass
from html import escape

from .config import Settings
from .ingest import chunk_text
from .llm import ChatModel, Embedder
from .models import Chunk, Document, ScoredChunk, Section, new_id
from .retrieval import RetrievalMode, VectorStore, reciprocal_rank_fusion

SYSTEM_PROMPT = """You are a precise assistant that answers questions using ONLY the sources provided.
Rules:
- Support every claim with the number of its source in square brackets, e.g. [1] or [2][3].
- If the sources do not contain the answer, reply exactly: "I couldn't find that in the documents."
- Never use outside knowledge and never invent citations.
- Be concise: a few sentences or a short list."""

NOT_FOUND = "I couldn't find that in the documents."

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    answer: str
    sources: list[ScoredChunk]
    cited: list[int]  # 1-based source numbers the model actually cited
    model: str


def build_user_prompt(question: str, sources: list[ScoredChunk]) -> str:
    blocks = []
    for i, s in enumerate(sources, start=1):
        loc = f' page="{s.chunk.page}"' if s.chunk.page else ""
        blocks.append(f'<source id="{i}" doc="{escape(s.chunk.doc_name)}"{loc}>\n{s.chunk.text}\n</source>')
    return "Sources:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


class RagPipeline:
    def __init__(self, store: VectorStore, embedder: Embedder, chat: ChatModel, settings: Settings) -> None:
        self.store, self.embedder, self.chat, self.settings = store, embedder, chat, settings

    def ingest(self, name: str, sections: list[Section]) -> Document:
        drafts: list[tuple[str, int | None]] = [
            (text, sec.page)
            for sec in sections
            for text in chunk_text(sec.text, self.settings.chunk_size, self.settings.chunk_overlap)
        ]
        if not drafts:
            raise ValueError(f"No extractable text in '{name}'")
        doc = Document(id=new_id(), name=name, n_chunks=len(drafts))
        embeddings = self.embedder.embed([text for text, _ in drafts])
        chunks = [
            Chunk(id=new_id(), doc_id=doc.id, doc_name=name, ordinal=i, text=text, page=page, embedding=emb)
            for i, ((text, page), emb) in enumerate(zip(drafts, embeddings, strict=True))
        ]
        self.store.add_document(doc, chunks)
        return doc

    def retrieve(self, query: str, k: int | None = None, mode: RetrievalMode = "hybrid") -> list[ScoredChunk]:
        k = k or self.settings.top_k
        n_candidates = k * self.settings.candidate_multiplier
        if mode == "keyword":
            return self.store.keyword_search(query, k)
        vector_hits = self.store.vector_search(self.embedder.embed([query])[0], n_candidates)
        if mode == "vector":
            return vector_hits[:k]
        keyword_hits = self.store.keyword_search(query, n_candidates)
        return reciprocal_rank_fusion([vector_hits, keyword_hits])[:k]

    def answer(self, question: str, k: int | None = None, mode: RetrievalMode = "hybrid") -> Answer:
        sources = self.retrieve(question, k, mode)
        if not sources:
            return Answer(answer=NOT_FOUND, sources=[], cited=[], model=self.chat.name)
        text = self.chat.complete(SYSTEM_PROMPT, build_user_prompt(question, sources)).strip()
        cited = sorted({int(n) for n in _CITATION.findall(text) if 1 <= int(n) <= len(sources)})
        return Answer(answer=text, sources=sources, cited=cited, model=self.chat.name)

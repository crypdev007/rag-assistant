"""Embedding and chat-model providers behind small protocols, so the pipeline never depends on a vendor SDK."""

import hashlib
import re
from typing import Protocol

import numpy as np

from .config import Settings
from .text import tokenize


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class ChatModel(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


# --- Offline providers (deterministic; used in tests, CI and the zero-config demo) ---------------------


class FakeEmbedder:
    """Hashing-trick bag of words + bigrams. Lexical rather than semantic, but stable and free."""

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> int:
        return int.from_bytes(hashlib.md5(feature.encode()).digest()[:4], "little") % self.dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            toks = tokenize(text)
            for feat in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]:
                vec[self._bucket(feat)] += 1.0
            norm = np.linalg.norm(vec)
            out.append((vec / norm if norm else vec).tolist())
        return out


_SOURCE_BLOCK = re.compile(r'<source id="(\d+)"[^>]*>\n(.*?)\n</source>', re.S)
_QUESTION = re.compile(r"Question:\s*(.+)", re.S)


class FakeChatModel:
    """Extractive stand-in for an LLM: returns the source sentences that best overlap the question."""

    name = "fake-extractive"

    def complete(self, system: str, user: str) -> str:
        q_match = _QUESTION.search(user)
        q_terms = set(tokenize(q_match.group(1) if q_match else ""))
        candidates = []
        for sid, body in _SOURCE_BLOCK.findall(user):
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
                overlap = len(q_terms & set(tokenize(sentence)))
                if overlap:
                    candidates.append((overlap, -len(candidates), sentence.strip(), sid))
        candidates.sort(reverse=True)
        # Refuse when even the best sentence covers under 30% of the question's content words.
        if not candidates or candidates[0][0] / len(q_terms) < 0.3:
            return "I couldn't find that in the documents."
        # Overlapping chunks repeat sentences; quote each sentence once.
        picked: dict[str, str] = {}
        for _, _, sentence, sid in candidates:
            picked.setdefault(sentence, sid)
            if len(picked) == 2:
                break
        return " ".join(f"{s} [{sid}]" for s, sid in picked.items())


# --- Hosted providers --------------------------------------------------------------------------------


class OpenAIEmbedder:
    def __init__(self, api_key: str | None, model: str, dim: int, batch_size: int = 100) -> None:
        from openai import OpenAI

        self._client, self._model, self._dim, self._batch = OpenAI(api_key=api_key), model, dim, batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            resp = self._client.embeddings.create(
                model=self._model, input=texts[i : i + self._batch], dimensions=self._dim
            )
            vectors.extend(d.embedding for d in resp.data)
        return vectors


class OpenAIChatModel:
    def __init__(self, api_key: str | None, model: str) -> None:
        from openai import OpenAI

        self._client, self.name = OpenAI(api_key=api_key), model

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.name,
            temperature=0.1,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""


class AnthropicChatModel:
    def __init__(self, api_key: str | None, model: str) -> None:
        from anthropic import Anthropic

        self._client, self.name = Anthropic(api_key=api_key), model

    def complete(self, system: str, user: str) -> str:
        resp = self._client.messages.create(
            model=self.name,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")


def build_embedder(s: Settings) -> Embedder:
    if s.embedding_provider == "openai":
        return OpenAIEmbedder(s.openai_api_key, s.openai_embedding_model, s.embedding_dim)
    return FakeEmbedder(s.embedding_dim)


def build_chat_model(s: Settings) -> ChatModel:
    if s.llm_provider == "openai":
        return OpenAIChatModel(s.openai_api_key, s.openai_chat_model)
    if s.llm_provider == "anthropic":
        return AnthropicChatModel(s.anthropic_api_key, s.anthropic_chat_model)
    return FakeChatModel()

"""Evaluate retrieval and answer quality on a labelled question set.

Usage (from backend/):
    python -m evals.run_eval                       # offline, fake providers
    LLM_PROVIDER=openai EMBEDDING_PROVIDER=openai python -m evals.run_eval --judge

Metrics, per retrieval mode:
    hit@k            share of answerable questions whose expected document is in the top-k sources
    MRR              mean reciprocal rank of the first chunk from the expected document
    keyword recall   share of answerable questions whose answer contains every expected keyword
    citation rate    share of answerable answers that cite at least one source
    refusal acc.     share of unanswerable questions the assistant correctly declines
    faithfulness     (--judge) share of answers an LLM judge rates as fully supported by the sources
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.ingest import load_bytes
from app.llm import ChatModel, build_chat_model, build_embedder
from app.rag import NOT_FOUND, Answer, RagPipeline, build_user_prompt
from app.retrieval import InMemoryStore

HERE = Path(__file__).resolve().parent

JUDGE_PROMPT = """You are grading a retrieval-augmented answer.
Reply with exactly one word: YES if every factual claim in the answer is supported by the sources, NO otherwise."""


@dataclass
class ModeResult:
    mode: str
    hits: list[bool] = field(default_factory=list)
    rr: list[float] = field(default_factory=list)
    kw: list[bool] = field(default_factory=list)
    cites: list[bool] = field(default_factory=list)
    refusals: list[bool] = field(default_factory=list)
    faithful: list[bool] = field(default_factory=list)
    latency_ms: list[float] = field(default_factory=list)

    @staticmethod
    def _pct(xs: list) -> str:
        return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "–"

    def row(self) -> list[str]:
        mrr = f"{sum(self.rr) / len(self.rr):.2f}" if self.rr else "–"
        p50 = sorted(self.latency_ms)[len(self.latency_ms) // 2] if self.latency_ms else 0
        return [
            self.mode,
            self._pct(self.hits),
            mrr,
            self._pct(self.kw),
            self._pct(self.cites),
            self._pct(self.refusals),
            self._pct(self.faithful),
            f"{p50:.0f} ms",
        ]


def is_refusal(answer: str) -> bool:
    return NOT_FOUND.lower().rstrip(".") in answer.lower()


def judge(chat: ChatModel, question: str, result: Answer) -> bool:
    prompt = build_user_prompt(question, result.sources) + f"\n\nAnswer to grade:\n{result.answer}"
    return chat.complete(JUDGE_PROMPT, prompt).strip().upper().startswith("YES")


def evaluate(settings: Settings, dataset: Path, modes: list[str], k: int, use_judge: bool) -> list[ModeResult]:
    pipeline = RagPipeline(InMemoryStore(), build_embedder(settings), build_chat_model(settings), settings)
    for path in sorted(settings.samples_dir.iterdir()):
        pipeline.ingest(path.name, load_bytes(path.name, path.read_bytes()))
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]

    results = []
    for mode in modes:
        res = ModeResult(mode)
        for case in cases:
            start = time.perf_counter()
            ans = pipeline.answer(case["question"], k=k, mode=mode)
            res.latency_ms.append((time.perf_counter() - start) * 1000)
            if case["expected_doc"] is None:
                res.refusals.append(is_refusal(ans.answer))
                continue
            docs = [s.chunk.doc_name for s in ans.sources]
            rank = docs.index(case["expected_doc"]) + 1 if case["expected_doc"] in docs else None
            res.hits.append(rank is not None)
            res.rr.append(1 / rank if rank else 0.0)
            res.kw.append(all(kw.lower() in ans.answer.lower() for kw in case["expected_keywords"]))
            res.cites.append(bool(ans.cited))
            if use_judge:
                res.faithful.append(judge(pipeline.chat, case["question"], ans))
        results.append(res)
    return results


def to_markdown(results: list[ModeResult], settings: Settings, k: int) -> str:
    header = [
        "Mode",
        f"Hit@{k}",
        "MRR",
        "Keyword recall",
        "Citation rate",
        "Refusal acc.",
        "Faithfulness",
        "p50 latency",
    ]
    lines = [
        f"Embeddings: `{settings.embedding_provider}` · LLM: `{settings.llm_provider}` · k = {k}",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    lines += ["| " + " | ".join(r.row()) + " |" for r in results]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset.jsonl")
    parser.add_argument("--modes", nargs="+", default=["vector", "keyword", "hybrid"])
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--judge", action="store_true", help="LLM-as-judge faithfulness (needs a real LLM)")
    parser.add_argument("--out", type=Path, default=HERE / "report.md")
    args = parser.parse_args()

    settings = Settings()
    report = to_markdown(evaluate(settings, args.dataset, args.modes, args.k, args.judge), settings, args.k)
    args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

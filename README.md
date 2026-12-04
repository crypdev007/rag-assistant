# RAG Assistant

Chat with your documents and get answers that **cite the exact passage they came from**.
A production-style Retrieval-Augmented Generation stack: FastAPI, Postgres + pgvector, hybrid retrieval,
a React UI and an evaluation harness that measures retrieval and answer quality.

[![CI](https://github.com/crypdev007/rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/crypdev007/rag-assistant/actions/workflows/ci.yml)

![Cited answer with the source passage opened](docs/ui-answer.png)

<details>
<summary>More: declining a question the documents can't answer</summary>

![Out-of-scope question is declined](docs/ui-refusal.png)

</details>

<sub>Screenshots of the real UI running fully offline (in-memory store, offline providers, no API key). Here the
answer is extracted from the sources by the offline stand-in; with OpenAI or Anthropic configured the LLM writes
it, with the same citations and source panel.</sub>

## Features

- **Hybrid retrieval**: pgvector cosine search (HNSW index) + Postgres full-text search (GIN index), merged with
  **Reciprocal Rank Fusion**. Keyword search catches exact terms such as product codes and numbers, which vector
  search often misses.
- **Grounded, cited answers**: the model may only use the retrieved sources, must cite them as `[n]`, and must say
  so when the answer isn't in the documents. The UI turns citations into clickable chips that open the passage.
- **Evaluation harness**: hit@k, MRR, keyword recall, citation rate, refusal accuracy and optional
  LLM-as-judge faithfulness, compared across vector, keyword and hybrid retrieval.
- **Pluggable providers**: OpenAI or Anthropic for generation, OpenAI for embeddings, selected by environment
  variables. A deterministic offline provider means tests, CI and the demo run without any API key.
- **Two storage backends behind one interface**: Postgres + pgvector for production, an in-memory store
  (numpy + BM25) for zero-setup local development.
- Upload PDF, Markdown and text files; paragraph-aware chunking with overlap; page numbers kept for PDFs.

## Architecture

```mermaid
flowchart LR
    UI[React UI] -->|/api/chat| API[FastAPI]
    UI -->|/api/documents| API
    API --> P[RagPipeline]
    P -->|chunk + embed| E[Embedder<br/>OpenAI / offline]
    P -->|vector top-N| S[(Postgres + pgvector<br/>HNSW + GIN)]
    P -->|keyword top-N| S
    P -->|RRF fusion → top-k| P
    P -->|sources + question| L[LLM<br/>OpenAI / Anthropic / offline]
    L -->|answer + citations| API
```

**Request flow for a question**

1. Embed the question and fetch the top `k × 4` chunks by cosine similarity.
2. Fetch the top `k × 4` chunks by full-text rank (terms are OR-ed, so a natural question still matches).
3. Fuse both lists with RRF (`score = Σ 1 / (60 + rank)`) and keep the top `k`.
4. Send the numbered sources and the question to the LLM with a strict grounding prompt.
5. Return the answer, every source with its score, and which sources were actually cited.

## Design decisions

| Decision | Why |
|---|---|
| **pgvector instead of a hosted vector DB** | One database for documents, vectors and full-text search, transactional deletes (`ON DELETE CASCADE`), no extra service to run or pay for. |
| **Hybrid retrieval with RRF** | RRF uses only ranks, so cosine similarities and text-search scores can be merged without tuning weights. |
| **Strict "I couldn't find that" rule** | A RAG system that guesses is worse than one that admits a gap. Refusal accuracy is measured in the evals. |
| **Provider protocols + offline fakes** | The pipeline never imports a vendor SDK directly; tests and CI are fast, free and deterministic. |
| **Evals in the repo and in CI** | Changes to chunking, prompts or retrieval are judged by numbers, not by trying a few questions by hand. |

## Quick start

### Option 1: Docker (production setup: Postgres + pgvector)

```bash
cp .env.example .env          # optional: add OPENAI_API_KEY / ANTHROPIC_API_KEY and set the providers
docker compose up --build
```

Open http://localhost:8080. Sample documents about a fictional company, *Lumen Robotics*, are indexed on start-up.

### Option 2: Local, no Docker (in-memory store)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,openai,anthropic]"
uvicorn app.main:app --reload                       # http://localhost:8000/docs

cd ../frontend
npm install && npm run dev                          # http://localhost:5173
```

### Using real models

In `.env`:

```env
LLM_PROVIDER=openai            # or anthropic
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

## Evaluation

`backend/evals/dataset.jsonl` holds 20 labelled questions over the sample documents: 18 answerable, each with the
document that contains the answer and the facts the answer must include, and 2 that the documents can't answer.

```bash
cd backend
python -m evals.run_eval                    # offline providers
python -m evals.run_eval --judge            # + LLM-as-judge faithfulness (needs a real LLM)
```

Results with the **offline** providers (lexical hashing embeddings and an extractive stand-in for the LLM):

| Mode | Hit@5 | MRR | Keyword recall | Citation rate | Refusal acc. |
|---|---|---|---|---|---|
| vector | 100% | 1.00 | 89% | 100% | 50% |
| keyword | 100% | 0.97 | 89% | 100% | 50% |
| hybrid | 100% | 1.00 | 89% | 100% | 50% |

These numbers check that the pipeline works end to end; they don't measure real model quality. The offline
"LLM" only copies sentences, so it can't decline the way a real model does. Run the evaluation with your
providers and replace this table with those results.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Status and the active providers |
| `GET` | `/api/documents` | List indexed documents |
| `POST` | `/api/documents` | Upload a file (`multipart/form-data`, field `file`) |
| `DELETE` | `/api/documents/{id}` | Remove a document and its chunks |
| `POST` | `/api/chat` | `{ "question": "...", "mode": "hybrid", "top_k": 5 }` → answer + sources |

Interactive docs: http://localhost:8000/docs

## Project structure

```
backend/
  app/
    main.py        FastAPI app and routes
    rag.py         pipeline: ingest → retrieve → cited answer
    retrieval.py   InMemoryStore, PgVectorStore, reciprocal rank fusion
    llm.py         embedding / chat providers (OpenAI, Anthropic, offline)
    ingest.py      PDF / Markdown / text loading and chunking
  evals/           labelled dataset + evaluation runner
  tests/           unit, API and pgvector integration tests
  sample_docs/     fictional company documents for the demo
frontend/          React + TypeScript (Vite) chat UI
docker-compose.yml Postgres + pgvector, API, web
```

## Testing

```bash
cd backend
pytest                                                      # in-memory tests
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest   # + pgvector integration test
```

CI runs lint, all tests against a real pgvector service container, the offline evaluation (posted to the job
summary) and the frontend build.

## Roadmap

- Streaming responses (Server-Sent Events)
- Cross-encoder re-ranking after fusion
- Per-user document collections and authentication
- OCR for scanned PDFs

## License

MIT

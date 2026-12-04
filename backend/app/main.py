import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .ingest import SUPPORTED_EXTENSIONS, UnsupportedFileType, load_bytes
from .llm import build_chat_model, build_embedder
from .rag import RagPipeline
from .retrieval import InMemoryStore, PgVectorStore, VectorStore

log = logging.getLogger("rag")


# --- API schemas -----------------------------------------------------------------------------------------


class DocumentOut(BaseModel):
    id: str
    name: str
    n_chunks: int
    created_at: datetime


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"


class SourceOut(BaseModel):
    n: int
    doc_id: str
    doc_name: str
    page: int | None
    text: str
    score: float
    cited: bool


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    model: str
    mode: str


# --- App -------------------------------------------------------------------------------------------------


def build_pipeline(settings: Settings) -> RagPipeline:
    store: VectorStore = (
        PgVectorStore(settings.database_url, settings.embedding_dim)
        if settings.vector_store == "pgvector"
        else InMemoryStore()
    )
    return RagPipeline(store, build_embedder(settings), build_chat_model(settings), settings)


def ingest_samples(pipeline: RagPipeline) -> None:
    folder = pipeline.settings.samples_dir
    if pipeline.store.list_documents() or not folder.is_dir():
        return
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            pipeline.ingest(path.name, load_bytes(path.name, path.read_bytes()))
            log.info("Ingested sample document %s", path.name)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = build_pipeline(settings)
        if settings.auto_ingest_samples:
            ingest_samples(app.state.pipeline)
        yield

    app = FastAPI(title="RAG Assistant", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

    def pipeline() -> RagPipeline:
        return app.state.pipeline

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "store": settings.vector_store,
            "llm": pipeline().chat.name,
            "embeddings": settings.embedding_provider,
        }

    @app.get("/api/documents", response_model=list[DocumentOut])
    def list_documents():
        return [DocumentOut(**vars(d)) for d in pipeline().store.list_documents()]

    @app.post("/api/documents", response_model=DocumentOut, status_code=201)
    async def upload_document(file: UploadFile):
        limit = settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
        name = file.filename or "upload.txt"
        try:
            sections = load_bytes(name, data)
            doc = pipeline().ingest(name, sections)
        except UnsupportedFileType as e:
            raise HTTPException(415, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return DocumentOut(**vars(doc))

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str):
        if not pipeline().store.delete_document(doc_id):
            raise HTTPException(404, "Document not found")

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        result = pipeline().answer(req.question, req.top_k, req.mode)
        return ChatResponse(
            answer=result.answer,
            model=result.model,
            mode=req.mode,
            sources=[
                SourceOut(
                    n=i,
                    doc_id=s.chunk.doc_id,
                    doc_name=s.chunk.doc_name,
                    page=s.chunk.page,
                    text=s.chunk.text,
                    score=round(s.score, 4),
                    cited=i in result.cited,
                )
                for i, s in enumerate(result.sources, start=1)
            ],
        )

    return app


app = create_app()

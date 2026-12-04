import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="fake",
        embedding_provider="fake",
        vector_store="memory",
        embedding_dim=256,
        auto_ingest_samples=True,
    )


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as c:
        yield c

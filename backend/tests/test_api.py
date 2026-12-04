def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["store"] == "memory"


def test_samples_are_ingested_on_startup(client):
    names = {d["name"] for d in client.get("/api/documents").json()}
    assert {"employee-handbook.md", "security-policy.md", "product-specs.md", "support-faq.md"} <= names


def test_chat_returns_cited_answer(client):
    r = client.post("/api/chat", json={"question": "What is the minimum password length?"})
    assert r.status_code == 200
    body = r.json()
    assert "14" in body["answer"]
    assert body["sources"], "expected retrieved sources"
    assert any(s["cited"] for s in body["sources"])
    assert body["sources"][0]["doc_name"] == "security-policy.md"


def test_chat_refuses_when_answer_is_not_in_documents(client):
    body = client.post("/api/chat", json={"question": "Who won the 1970 football world cup?"}).json()
    assert "couldn't find" in body["answer"].lower()


def test_retrieval_modes(client):
    for mode in ("hybrid", "vector", "keyword"):
        r = client.post("/api/chat", json={"question": "Glide S2 Pro suction power", "mode": mode, "top_k": 3})
        assert r.status_code == 200
        assert len(r.json()["sources"]) <= 3


def test_upload_chat_and_delete(client):
    content = b"Project Falcon launches on 12 March.\n\nThe Falcon budget is 40,000 USD."
    r = client.post("/api/documents", files={"file": ("falcon.txt", content, "text/plain")})
    assert r.status_code == 201
    doc = r.json()

    body = client.post("/api/chat", json={"question": "What is the Falcon budget?"}).json()
    assert "40,000" in body["answer"]
    assert body["sources"][0]["doc_name"] == "falcon.txt"

    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 404


def test_upload_rejects_unsupported_and_empty_files(client):
    assert (
        client.post("/api/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
    )
    assert client.post("/api/documents", files={"file": ("empty.txt", b"   ", "text/plain")}).status_code == 422


def test_validation_error_on_empty_question(client):
    assert client.post("/api/chat", json={"question": ""}).status_code == 422

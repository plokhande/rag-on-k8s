from fastapi.testclient import TestClient

from rag_api.main import app, get_pipeline
from rag_api.rag import Chunk, answer, build_prompt


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k):
        return self.chunks[:k]


class FakeGenerator:
    def __init__(self):
        self.prompt = None

    def generate(self, system, prompt):
        self.prompt = prompt
        return "Use Graviton instances [1]."


CHUNKS = [
    Chunk(text="Graviton cuts cost.", source="cost.md", score=0.91),
    Chunk(text="Right-size requests.", source="k8s.md", score=0.85),
]


def test_prompt_numbers_sources():
    prompt = build_prompt("how to save?", CHUNKS)
    assert "[1] (cost.md)" in prompt
    assert "[2] (k8s.md)" in prompt
    assert prompt.endswith("Question: how to save?")


def test_answer_returns_sources():
    gen = FakeGenerator()
    result = answer("how to save?", FakeRetriever(CHUNKS), gen, k=1)
    assert result["answer"].startswith("Use Graviton")
    assert result["sources"] == [{"source": "cost.md", "score": 0.91}]
    assert "k8s.md" not in gen.prompt  # only top-k chunks reach the model


def test_no_context_skips_model():
    gen = FakeGenerator()
    result = answer("anything", FakeRetriever([]), gen, k=4)
    assert result["sources"] == []
    assert gen.prompt is None  # don't pay for a model call with no context


def test_api():
    app.dependency_overrides[get_pipeline] = lambda: (FakeRetriever(CHUNKS), FakeGenerator())
    client = TestClient(app)
    try:
        assert client.get("/healthz").json() == {"status": "ok"}
        r = client.post("/ask", json={"question": "how to save cost?"})
        assert r.status_code == 200
        assert len(r.json()["sources"]) == 2
        assert client.post("/ask", json={"question": "x"}).status_code == 422
    finally:
        app.dependency_overrides.clear()

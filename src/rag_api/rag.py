"""Retrieval-augmented generation.

The pipeline depends on two small interfaces (Embedder/Retriever and Generator),
so tests use fakes and swapping vector store or model provider is a local change.
"""

import json
from dataclasses import dataclass
from typing import Protocol

from opentelemetry import trace

tracer = trace.get_tracer(__name__)

SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "If the context doesn't contain the answer, say you don't know. "
    "Cite sources as [n]."
)


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Chunk]: ...


class Generator(Protocol):
    def generate(self, system: str, prompt: str) -> str: ...


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[{i}] ({c.source})\n{c.text}" for i, c in enumerate(chunks, 1))
    return f"<context>\n{context}\n</context>\n\nQuestion: {question}"


def answer(question: str, retriever: Retriever, generator: Generator, k: int) -> dict:
    with tracer.start_as_current_span("rag.retrieve") as span:
        chunks = retriever.search(question, k)
        span.set_attribute("rag.chunks", len(chunks))

    if not chunks:
        return {"answer": "I don't know: no relevant documents were found.", "sources": []}

    with tracer.start_as_current_span("rag.generate"):
        text = generator.generate(SYSTEM_PROMPT, build_prompt(question, chunks))

    return {
        "answer": text,
        "sources": [{"source": c.source, "score": round(c.score, 4)} for c in chunks],
    }


# ---------------------------------------------------------------- AWS implementations


class BedrockEmbedder:
    def __init__(self, client, model_id: str):
        self._client = client
        self._model_id = model_id

    def embed(self, text: str) -> list[float]:
        resp = self._client.invoke_model(
            modelId=self._model_id,
            body=json.dumps({"inputText": text, "normalize": True}),
        )
        return json.loads(resp["body"].read())["embedding"]


class OpenSearchRetriever:
    def __init__(self, client, index: str, embedder: BedrockEmbedder):
        self._client = client
        self._index = index
        self._embedder = embedder

    def search(self, query: str, k: int) -> list[Chunk]:
        vector = self._embedder.embed(query)
        body = {
            "size": k,
            "_source": ["text", "source"],
            "query": {"knn": {"embedding": {"vector": vector, "k": k}}},
        }
        hits = self._client.search(index=self._index, body=body)["hits"]["hits"]
        return [
            Chunk(text=h["_source"]["text"], source=h["_source"]["source"], score=h["_score"])
            for h in hits
        ]


class BedrockGenerator:
    """Uses the Bedrock Converse API, so the model can be changed with configuration only."""

    def __init__(self, client, model_id: str, max_tokens: int):
        self._client = client
        self._model_id = model_id
        self._max_tokens = max_tokens

    def generate(self, system: str, prompt: str) -> str:
        resp = self._client.converse(
            modelId=self._model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": self._max_tokens, "temperature": 0.2},
        )
        return resp["output"]["message"]["content"][0]["text"]

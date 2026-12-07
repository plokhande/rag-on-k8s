from functools import lru_cache
from typing import Annotated

import boto3
from fastapi import Depends, FastAPI
from opensearchpy import AWSV4SignerAuth, OpenSearch, RequestsHttpConnection
from pydantic import BaseModel, Field

from rag_api.config import Settings
from rag_api.rag import BedrockEmbedder, BedrockGenerator, OpenSearchRetriever, answer

# Tracing is applied at startup by `opentelemetry-instrument` (see Dockerfile):
# FastAPI requests and botocore calls to Bedrock become spans with no code changes here.
app = FastAPI(title="rag-api")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_pipeline():
    s = get_settings()
    # Credentials come from the pod's IRSA role; nothing is stored in the image
    session = boto3.Session(region_name=s.aws_region)
    bedrock = session.client("bedrock-runtime")
    search = OpenSearch(
        hosts=[{"host": s.opensearch_host, "port": 443}],
        http_auth=AWSV4SignerAuth(session.get_credentials(), s.aws_region, s.opensearch_service),
        use_ssl=True,
        connection_class=RequestsHttpConnection,
    )
    retriever = OpenSearchRetriever(
        search, s.opensearch_index, BedrockEmbedder(bedrock, s.embedding_model_id)
    )
    generator = BedrockGenerator(bedrock, s.bedrock_model_id, s.max_tokens)
    return retriever, generator


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(
    q: Question,
    pipeline: Annotated[tuple, Depends(get_pipeline)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict:
    retriever, generator = pipeline
    return answer(q.question, retriever, generator, k=settings.top_k)

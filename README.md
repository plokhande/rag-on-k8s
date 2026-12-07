# rag-on-k8s

A reference **retrieval-augmented generation (RAG) service** built to run on Kubernetes:
**Amazon Bedrock** (Claude + Titan embeddings), **OpenSearch** k-NN vector search, and **OpenTelemetry** tracing.

It is deliberately small. The point is the platform patterns around it, not the model.

```mermaid
sequenceDiagram
  participant C as Client
  participant A as rag-api (EKS pod, IRSA)
  participant E as Bedrock Titan embeddings
  participant O as OpenSearch k-NN
  participant L as Bedrock Claude (Converse)
  C->>A: POST /ask
  A->>E: embed(question)
  A->>O: kNN search (top-k)
  A->>L: system prompt + numbered context
  L-->>A: answer with [n] citations
  A-->>C: answer + sources
  Note over A: every hop is an OTel span → collector → Datadog / Grafana / Langfuse
```

## Platform patterns

| Concern | How it's handled |
|---|---|
| **Credentials** | None in the image. The pod assumes a least-privilege IAM role through **IRSA** (Bedrock `InvokeModel` only), created by [`terraform-eks-platform`](https://github.com/plokhande/terraform-eks-platform) |
| **Deployment** | Shared Helm chart and ArgoCD ApplicationSet in [`gitops-platform`](https://github.com/plokhande/gitops-platform); the image is promoted **by digest** from dev to staging to prod |
| **Image** | Multi-stage, non-root (UID 10001), multi-arch for **Graviton**, works with a read-only root FS |
| **Observability** | `opentelemetry-instrument` auto-traces FastAPI and botocore; custom `rag.retrieve` and `rag.generate` spans |
| **Model portability** | Bedrock **Converse API**: switching models only changes `BEDROCK_MODEL_ID` |
| **Cost guardrail** | With no relevant context, the service returns early and makes no LLM call |
| **Testability** | Retriever and Generator are small interfaces, so tests use fakes and run with no AWS access |

## Run locally

```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest -q
```

```bash
export OPENSEARCH_HOST=<collection>.ca-central-1.aoss.amazonaws.com
uv run uvicorn rag_api.main:app --reload --port 8080
curl -s localhost:8080/ask -H 'content-type: application/json' -d '{"question":"How do we cut EKS cost?"}'
```

## Configuration

| Env var | Default |
|---|---|
| `AWS_REGION` | `ca-central-1` |
| `BEDROCK_MODEL_ID` | `anthropic.claude-sonnet-4-5-20250929-v1:0` |
| `EMBEDDING_MODEL_ID` | `amazon.titan-embed-text-v2:0` |
| `OPENSEARCH_HOST` / `OPENSEARCH_INDEX` | `localhost` / `docs` |
| `OPENSEARCH_SERVICE` | `aoss` (Serverless) or `es` |
| `TOP_K` | `4` |

The index needs a `knn_vector` field named `embedding` (1024 dimensions for Titan v2), plus `text` and `source` fields.

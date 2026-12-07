from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Every setting comes from environment variables, which the Helm values set per environment."""

    aws_region: str = "ca-central-1"
    bedrock_model_id: str = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    opensearch_host: str = "localhost"
    opensearch_index: str = "docs"
    opensearch_service: str = "aoss"  # "aoss" for OpenSearch Serverless, "es" for managed domains
    top_k: int = 4
    max_tokens: int = 1024

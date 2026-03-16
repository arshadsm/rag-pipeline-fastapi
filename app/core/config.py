"""Application configuration using Pydantic Settings."""

from pydantic_settings import BaseSettings
from typing import List, Literal


class Settings(BaseSettings):
    # App
    APP_NAME: str = "RAG Pipeline API"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    # Security
    SECRET_KEY: str = "change-me-in-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000"]

    # LLM
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    LLM_PROVIDER: Literal["openai", "anthropic", "azure"] = "openai"
    LLM_MODEL: str = "gpt-4o"
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 1024

    # Embeddings
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536

    # Vector Store
    VECTOR_STORE: Literal["faiss", "pinecone"] = "faiss"
    FAISS_INDEX_PATH: str = "./data/faiss_index"
    PINECONE_API_KEY: str = ""
    PINECONE_ENVIRONMENT: str = ""
    PINECONE_INDEX_NAME: str = "rag-index"

    # Chunking
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64
    CHUNKING_STRATEGY: Literal["fixed", "semantic", "hybrid"] = "hybrid"

    # Retrieval
    TOP_K_RESULTS: int = 5
    RERANKING_ENABLED: bool = True
    SIMILARITY_THRESHOLD: float = 0.75

    # AWS
    AWS_REGION: str = "us-east-1"
    S3_BUCKET_NAME: str = ""

    # Monitoring
    CLOUDWATCH_ENABLED: bool = False
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

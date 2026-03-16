"""
RAG Pipeline FastAPI - Production-Grade Retrieval Augmented Generation Service
Author: Arshad Shaik
"""

from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn

from app.api.routes import ingest, query, health
from app.core.config import settings
from app.core.logging import setup_logging

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and teardown application resources."""
    from app.core.vector_store import init_vector_store
    from app.core.embeddings import init_embedding_model
    await init_vector_store()
    await init_embedding_model()
    yield
    # cleanup on shutdown


app = FastAPI(
    title="RAG Pipeline API",
    description="Production-grade Retrieval Augmented Generation service with FAISS/Pinecone vector search",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/health", tags=["Health"])
app.include_router(ingest.router, prefix="/api/v1/ingest", tags=["Ingestion"])
app.include_router(query.router, prefix="/api/v1/query", tags=["Query"])


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

"""
Document Ingestion Pipeline
Handles chunking, embedding, and indexing of documents into vector store.
Supports hybrid chunking strategy: semantic boundaries + fixed-size fallback.
"""

import hashlib
import logging
from typing import List, Optional
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.embeddings import get_embedding_model
from app.core.vector_store import get_vector_store
from app.core.chunking import HybridChunker, SemanticChunker, FixedChunker

logger = logging.getLogger(__name__)


@dataclass
class Document:
    content: str
    source: str
    doc_type: str = "text"
    metadata: dict = field(default_factory=dict)
    doc_id: Optional[str] = None

    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = hashlib.md5(
                f"{self.source}{self.content[:100]}".encode()
            ).hexdigest()


@dataclass
class ChunkedDocument:
    chunk_id: str
    content: str
    embedding: Optional[List[float]]
    metadata: dict
    doc_id: str
    chunk_index: int


class IngestionPipeline:
    """
    Production ingestion pipeline with hybrid chunking strategy.

    Pipeline stages:
    1. Document preprocessing (cleaning, normalization)
    2. Chunking (hybrid: semantic + fixed-size fallback)
    3. Metadata enrichment
    4. Embedding generation (batched for efficiency)
    5. Vector store upsert with deduplication
    """

    def __init__(self):
        self.chunker = self._init_chunker()
        self.embedder = get_embedding_model()
        self.vector_store = get_vector_store()

    def _init_chunker(self):
        strategy = settings.CHUNKING_STRATEGY
        if strategy == "hybrid":
            return HybridChunker(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
            )
        elif strategy == "semantic":
            return SemanticChunker()
        return FixedChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

    async def ingest(self, documents: List[Document]) -> dict:
        """
        Ingest a batch of documents into the vector store.

        Returns summary of ingestion results.
        """
        logger.info(f"Starting ingestion of {len(documents)} documents")
        results = {"success": 0, "failed": 0, "chunks_indexed": 0, "skipped": 0}

        for doc in documents:
            try:
                # Stage 1: Preprocess
                cleaned = self._preprocess(doc)

                # Stage 2: Chunk
                chunks = self.chunker.chunk(cleaned.content)
                logger.debug(f"Document {doc.doc_id} split into {len(chunks)} chunks")

                # Stage 3: Enrich metadata
                chunked_docs = self._enrich_metadata(chunks, doc)

                # Stage 4: Embed (batched)
                texts = [cd.content for cd in chunked_docs]
                embeddings = await self.embedder.embed_batch(texts)
                for cd, emb in zip(chunked_docs, embeddings):
                    cd.embedding = emb

                # Stage 5: Upsert to vector store
                upserted = await self.vector_store.upsert(chunked_docs)
                results["success"] += 1
                results["chunks_indexed"] += upserted

            except Exception as e:
                logger.error(f"Failed to ingest document {doc.doc_id}: {e}")
                results["failed"] += 1

        logger.info(f"Ingestion complete: {results}")
        return results

    def _preprocess(self, doc: Document) -> Document:
        """Clean and normalize document content."""
        content = doc.content
        # Remove excessive whitespace
        content = " ".join(content.split())
        # Strip null bytes
        content = content.replace("\x00", "")
        doc.content = content
        return doc

    def _enrich_metadata(
        self, chunks: List[str], source_doc: Document
    ) -> List[ChunkedDocument]:
        """Attach source metadata to each chunk for traceable retrieval."""
        return [
            ChunkedDocument(
                chunk_id=f"{source_doc.doc_id}_chunk_{i}",
                content=chunk,
                embedding=None,
                metadata={
                    "source": source_doc.source,
                    "doc_type": source_doc.doc_type,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    **source_doc.metadata,
                },
                doc_id=source_doc.doc_id,
                chunk_index=i,
            )
            for i, chunk in enumerate(chunks)
        ]

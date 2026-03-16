"""
Query Service
Handles semantic search, reranking, context assembly, and LLM inference.
Includes prompt injection defense and hallucination guardrails.
"""

import logging
import time
from typing import List, Optional
from dataclasses import dataclass

from app.core.config import settings
from app.core.embeddings import get_embedding_model
from app.core.vector_store import get_vector_store
from app.core.llm import get_llm_client
from app.core.reranker import CrossEncoderReranker
from app.core.guardrails import InputGuardrail, OutputGuardrail

logger = logging.getLogger(__name__)


@dataclass
class QueryRequest:
    query: str
    top_k: int = 5
    filters: Optional[dict] = None
    include_sources: bool = True
    conversation_history: Optional[List[dict]] = None


@dataclass
class RetrievedChunk:
    chunk_id: str
    content: str
    score: float
    metadata: dict


@dataclass
class QueryResponse:
    answer: str
    sources: List[RetrievedChunk]
    latency_ms: float
    model_used: str
    tokens_used: int


SYSTEM_PROMPT = """You are a precise, factual AI assistant. 
Answer the user's question using ONLY the provided context.
If the context does not contain sufficient information to answer, 
say "I don't have enough information to answer this accurately."
Never fabricate facts. Cite your sources when possible.
"""


class QueryService:
    """
    Production query pipeline:
    1. Input sanitization (prompt injection defense)
    2. Query embedding
    3. Vector similarity search
    4. Cross-encoder reranking
    5. Context window assembly
    6. LLM inference with grounded prompt
    7. Output guardrails (hallucination check)
    """

    def __init__(self):
        self.embedder = get_embedding_model()
        self.vector_store = get_vector_store()
        self.llm = get_llm_client()
        self.reranker = CrossEncoderReranker() if settings.RERANKING_ENABLED else None
        self.input_guard = InputGuardrail()
        self.output_guard = OutputGuardrail()

    async def query(self, request: QueryRequest) -> QueryResponse:
        """Execute full RAG query pipeline."""
        start_time = time.time()

        # Stage 1: Sanitize input — prevent prompt injection
        safe_query = self.input_guard.sanitize(request.query)
        if self.input_guard.is_injection_attempt(safe_query):
            raise ValueError("Query failed safety validation")

        # Stage 2: Embed query
        query_embedding = await self.embedder.embed(safe_query)

        # Stage 3: Vector search
        raw_results = await self.vector_store.search(
            embedding=query_embedding,
            top_k=request.top_k * 2,  # fetch extra for reranking
            filters=request.filters,
            threshold=settings.SIMILARITY_THRESHOLD,
        )
        logger.debug(f"Vector search returned {len(raw_results)} candidates")

        # Stage 4: Rerank
        if self.reranker and raw_results:
            ranked_results = self.reranker.rerank(safe_query, raw_results)
            final_chunks = ranked_results[: request.top_k]
        else:
            final_chunks = raw_results[: request.top_k]

        if not final_chunks:
            return QueryResponse(
                answer="I couldn't find relevant information to answer your question.",
                sources=[],
                latency_ms=(time.time() - start_time) * 1000,
                model_used=settings.LLM_MODEL,
                tokens_used=0,
            )

        # Stage 5: Assemble context window
        context = self._build_context(final_chunks)

        # Stage 6: LLM inference
        messages = self._build_messages(safe_query, context, request.conversation_history)
        llm_response = await self.llm.complete(
            messages=messages,
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
        )

        # Stage 7: Output guardrails
        answer = self.output_guard.validate(llm_response.content, context)

        latency_ms = (time.time() - start_time) * 1000
        logger.info(
            f"Query completed in {latency_ms:.0f}ms | "
            f"tokens={llm_response.usage.total_tokens} | "
            f"chunks_used={len(final_chunks)}"
        )

        return QueryResponse(
            answer=answer,
            sources=final_chunks if request.include_sources else [],
            latency_ms=latency_ms,
            model_used=settings.LLM_MODEL,
            tokens_used=llm_response.usage.total_tokens,
        )

    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        """Assemble context string from retrieved chunks with source attribution."""
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.metadata.get("source", "Unknown")
            parts.append(f"[Source {i}: {source}]\n{chunk.content}")
        return "\n\n---\n\n".join(parts)

    def _build_messages(
        self,
        query: str,
        context: str,
        history: Optional[List[dict]],
    ) -> List[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history[-6:])  # last 3 turns
        messages.append({
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}",
        })
        return messages

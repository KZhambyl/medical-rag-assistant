"""
Medical Text Assistant — FastAPI backend.

Endpoints:
    GET  /health                — service status + index stats
    GET  /documents             — list of source documents and chunk counts
    POST /rag/search            — vector search, returns chunks (no LLM)
    POST /rag/ask                — full RAG: search + LLM answer with sources
    POST /simplify-text         — rewrite a medical text in plain language
    POST /extract-terms         — extract medical terms as structured JSON

Run locally:
    uvicorn app:app --reload

Then open Swagger at: http://localhost:8000/docs
"""
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI

from rag import VectorStore, embed_query, EMBEDDING_MODEL
from llm import (
    answer_with_context,
    simplify_text,
    extract_terms,
    CHAT_MODEL,
    DISCLAIMER,
)
from schemas import (
    HealthResponse,
    DocumentInfo,
    DocumentsResponse,
    SearchRequest,
    SearchResponse,
    RetrievedChunk,
    AskRequest,
    AskResponse,
    SimplifyRequest,
    SimplifyResponse,
    ExtractTermsRequest,
    ExtractTermsResponse,
    MedicalTerm,
)

# =====================================================
# Configuration / startup
# =====================================================

load_dotenv()  # read .env into environment

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is not set."
    )

# Single shared client and store (created at startup, reused for every request)
client = OpenAI(api_key=OPENAI_API_KEY)
store = VectorStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Build the vector index ONCE when the server starts.
    Embedding all documents is the only step that takes a couple of seconds.
    After that, every request is just a dot-product + an LLM call.
    """
    print("Building vector index from /docs ...")
    store.build(client)
    print(f"Index ready: {len(store.chunks)} chunks across "
          f"{store.stats()['total_documents']} documents.")
    yield
    # No teardown needed — Python GC handles in-memory state.


app = FastAPI(
    title="Medical Text Assistant",
    description=(
        "A small RAG backend that answers questions about medications "
        "using a curated set of patient-information documents. "
        "All answers include a disclaimer that this is not medical advice."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# =====================================================
# 1. GET /health
# =====================================================

@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    """Quick check that the service is alive and the index is built."""
    return HealthResponse(
        status="ok" if store.is_ready else "indexing",
        documents_loaded=store.stats()["total_documents"],
        chunks_indexed=len(store.chunks),
        embedding_model=EMBEDDING_MODEL,
        chat_model=CHAT_MODEL,
    )


# =====================================================
# 2. GET /documents
# =====================================================

@app.get("/documents", response_model=DocumentsResponse, tags=["meta"])
def list_documents():
    """Show which documents are loaded and how many chunks each produced."""
    stats = store.stats()
    docs = [
        DocumentInfo(filename=name, chunks=info["chunks"], chars=info["chars"])
        for name, info in sorted(stats["per_source"].items())
    ]
    return DocumentsResponse(
        documents=docs,
        total_documents=stats["total_documents"],
        total_chunks=stats["total_chunks"],
    )


# =====================================================
# 3. POST /rag/search
# =====================================================

@app.post("/rag/search", response_model=SearchResponse, tags=["rag"])
def rag_search(req: SearchRequest):
    """
    Pure retrieval — no LLM call.

    Useful for understanding what the retriever actually returns for a question.
    The /rag/ask endpoint uses the same retrieval under the hood.
    """
    if not store.is_ready:
        raise HTTPException(503, "Vector index is not ready yet.")

    query_vec = embed_query(req.query, client)
    results = store.search(query_vec, top_k=req.top_k)

    return SearchResponse(
        query=req.query,
        chunks=[
            RetrievedChunk(
                text=chunk.text,
                source=chunk.source,
                score=score,
                chunk_id=chunk.chunk_id,
            )
            for chunk, score in results
        ],
        total_found=len(results),
    )


# =====================================================
# 4. POST /rag/ask
# =====================================================

@app.post("/rag/ask", response_model=AskResponse, tags=["rag"])
def rag_ask(req: AskRequest):
    """
    Full RAG flow: retrieve top-k chunks, then ask the LLM to answer using only those chunks.
    """
    if not store.is_ready:
        raise HTTPException(503, "Vector index is not ready yet.")

    query_vec = embed_query(req.question, client)
    results = store.search(query_vec, top_k=req.top_k)
    chunks = [chunk for chunk, _ in results]

    answer = answer_with_context(req.question, chunks, client)
    sources = sorted({c.source for c in chunks})

    return AskResponse(
        question=req.question,
        answer=answer,
        sources=sources,
        chunks_used=len(chunks),
        disclaimer=DISCLAIMER,
    )


# =====================================================
# 5. POST /simplify-text
# =====================================================

@app.post("/simplify-text", response_model=SimplifyResponse, tags=["text-tools"])
def simplify(req: SimplifyRequest):
    """
    Rewrite a medical text in plain language for the general public.

    Note: this is a *transformation* endpoint — it does NOT touch the RAG index.
    Whatever text the user sends is what the model rewrites.
    """
    simplified = simplify_text(req.text, client)
    return SimplifyResponse(
        original_text=req.text,
        simplified_text=simplified,
        reading_level="general public",
    )


# =====================================================
# 6. POST /extract-terms
# =====================================================

@app.post("/extract-terms", response_model=ExtractTermsResponse, tags=["text-tools"])
def extract(req: ExtractTermsRequest):
    """
    Extract medical terms from a text as structured JSON.

    Demonstrates structured output via OpenAI's JSON mode + Pydantic validation
    on our side, so the client always gets a predictable schema.
    """
    raw_terms = extract_terms(req.text, client)
    terms = [MedicalTerm(**t) for t in raw_terms if all(k in t for k in ("term", "category", "plain_definition"))]
    return ExtractTermsResponse(terms=terms, count=len(terms))


# =====================================================
# Allow `python app.py` as an alternative to `uvicorn app:app`
# =====================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

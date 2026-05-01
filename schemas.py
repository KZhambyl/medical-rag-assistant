"""
Pydantic schemas for the Medical RAG Assistant API.

These models define the contract between the client and the backend:
- What the client must send (request models)
- What the client will receive (response models)

FastAPI automatically validates incoming JSON against these schemas
and generates the OpenAPI/Swagger documentation from them.
"""
from typing import List, Optional
from pydantic import BaseModel, Field


# =====================================================
# Health and documents
# =====================================================

class HealthResponse(BaseModel):
    """Response from GET /health."""
    status: str = Field(..., description="Service status: 'ok' if healthy")
    documents_loaded: int = Field(..., description="Number of source documents indexed")
    chunks_indexed: int = Field(..., description="Total number of text chunks in the vector index")
    embedding_model: str = Field(..., description="OpenAI embedding model used")
    chat_model: str = Field(..., description="OpenAI chat model used")


class DocumentInfo(BaseModel):
    """Metadata about a single source document."""
    filename: str
    chunks: int = Field(..., description="How many chunks this document was split into")
    chars: int = Field(..., description="Total character length of the source text")


class DocumentsResponse(BaseModel):
    """Response from GET /documents."""
    documents: List[DocumentInfo]
    total_documents: int
    total_chunks: int


# =====================================================
# RAG search (retrieval only, no LLM)
# =====================================================

class SearchRequest(BaseModel):
    """Request for POST /rag/search."""
    query: str = Field(..., min_length=1, max_length=1000,
                       description="The user's question or search phrase")
    top_k: int = Field(default=3, ge=1, le=10,
                       description="How many top chunks to return")


class RetrievedChunk(BaseModel):
    """A single chunk returned by retrieval."""
    text: str
    source: str = Field(..., description="Source document filename")
    score: float = Field(..., description="Cosine similarity score (0..1)")
    chunk_id: int


class SearchResponse(BaseModel):
    """Response from POST /rag/search."""
    query: str
    chunks: List[RetrievedChunk]
    total_found: int


# =====================================================
# RAG ask (retrieval + LLM generation)
# =====================================================

class AskRequest(BaseModel):
    """Request for POST /rag/ask."""
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class AskResponse(BaseModel):
    """Response from POST /rag/ask."""
    question: str
    answer: str = Field(..., description="LLM-generated answer based on retrieved context")
    sources: List[str] = Field(..., description="List of source filenames used")
    chunks_used: int
    disclaimer: str = Field(default=(
        "This information is for educational purposes only and is not a "
        "substitute for professional medical advice. Always consult a qualified "
        "healthcare provider regarding any medication."
    ))


# =====================================================
# Simplify text
# =====================================================

class SimplifyRequest(BaseModel):
    """Request for POST /simplify-text."""
    text: str = Field(..., min_length=10, max_length=5000,
                      description="Medical text to be rewritten in plain language")


class SimplifyResponse(BaseModel):
    """Response from POST /simplify-text."""
    original_text: str
    simplified_text: str
    reading_level: str = Field(..., description="Approximate target audience: 'general public'")
    disclaimer: str = Field(default=(
        "This is a simplified explanation, not medical advice. "
        "Consult a healthcare provider for personal guidance."
    ))


# =====================================================
# Extract terms (structured output)
# =====================================================

class MedicalTerm(BaseModel):
    """A single medical term with its plain-language definition."""
    term: str = Field(..., description="The medical term as it appears in the text")
    category: str = Field(..., description=(
        "Category of the term: 'drug', 'condition', 'symptom', "
        "'body_part', 'procedure', 'measurement', or 'other'"
    ))
    plain_definition: str = Field(..., description="A short definition for non-specialists")


class ExtractTermsRequest(BaseModel):
    """Request for POST /extract-terms."""
    text: str = Field(..., min_length=10, max_length=5000,
                      description="Medical text to extract terms from")


class ExtractTermsResponse(BaseModel):
    """Response from POST /extract-terms."""
    terms: List[MedicalTerm]
    count: int
    disclaimer: str = Field(default=(
        "Definitions are simplified for general understanding and "
        "are not a substitute for medical references."
    ))


# =====================================================
# Error response
# =====================================================

class ErrorResponse(BaseModel):
    """Standard error response shape."""
    error: str
    detail: Optional[str] = None

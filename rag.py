"""
RAG pipeline for the Medical Text Assistant.

This module handles the three core RAG stages:
1. Indexing — load documents, chunk them, compute embeddings
2. Retrieval — find the most relevant chunks for a query using cosine similarity
3. (Generation happens in llm.py)

The vector store is kept in-memory (numpy arrays) to keep the project simple
and free of external database dependencies. For production use you would
replace this with FAISS, Qdrant, Pinecone, etc.
"""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from openai import OpenAI


# =====================================================
# Configuration
# =====================================================

DOCS_DIR = Path(__file__).parent / "docs"
EMBEDDING_MODEL = "text-embedding-3-small"  # 1536-dim, cheap, good quality
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 100       # characters overlapping between consecutive chunks


# =====================================================
# Data classes
# =====================================================

@dataclass
class Chunk:
    """A single text chunk with its metadata and embedding."""
    chunk_id: int          # global id across all documents
    text: str              # chunk content
    source: str            # source filename (e.g. 'ibuprofen.md')
    embedding: np.ndarray  # vector representation, shape (1536,)


# =====================================================
# Document loading
# =====================================================

def load_documents(docs_dir: Path = DOCS_DIR) -> dict[str, str]:
    """
    Load all .md and .txt files from the docs directory.

    Returns:
        Dict mapping filename -> raw text content.
    """
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    documents = {}
    for path in sorted(docs_dir.iterdir()):
        if path.suffix.lower() in {".md", ".txt"}:
            documents[path.name] = path.read_text(encoding="utf-8")
    if not documents:
        raise ValueError(f"No .md or .txt files found in {docs_dir}")
    return documents


# =====================================================
# Chunking
# =====================================================

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping chunks of fixed character size.

    Why overlap? When a sentence happens to fall on a chunk boundary, important
    context might be lost. Overlap makes sure the same idea appears in two
    adjacent chunks, increasing the chance retrieval picks up the right one.

    For more sophisticated production systems you would use sentence- or
    token-aware splitting (e.g. tiktoken-based) — character splitting is
    a deliberately simple choice for this educational project.
    """
    if size <= overlap:
        raise ValueError("CHUNK_SIZE must be greater than CHUNK_OVERLAP")

    chunks = []
    start = 0
    text_len = len(text)
    step = size - overlap
    while start < text_len:
        end = min(start + size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_len:
            break
        start += step
    return chunks


# =====================================================
# Embedding
# =====================================================

def embed_texts(texts: List[str], client: OpenAI) -> np.ndarray:
    """
    Compute embeddings for a list of texts using the OpenAI API.

    OpenAI accepts batched input — sending all chunks in one call is faster
    and cheaper than calling once per chunk.

    Returns:
        Array of shape (len(texts), 1536), L2-normalized.
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    embeddings = np.array([item.embedding for item in response.data], dtype=np.float32)
    # L2-normalize so that cosine similarity = dot product (cheaper to compute)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
    return embeddings / norms


# =====================================================
# Vector store
# =====================================================

class VectorStore:
    """
    Minimal in-memory vector store.

    Stores all chunks plus a single matrix of their (normalized) embeddings.
    Search is a single matrix-vector product, which is fast enough for the
    sizes we deal with here (hundreds of chunks).
    """

    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.matrix: np.ndarray | None = None  # shape (N, 1536), L2-normalized

    @property
    def is_ready(self) -> bool:
        return self.matrix is not None and len(self.chunks) > 0

    def build(self, client: OpenAI) -> None:
        """Load documents, chunk them, compute embeddings, store in memory."""
        documents = load_documents()
        all_chunks: List[Chunk] = []
        global_id = 0

        # collect all chunk texts first so we can embed them in one batched call
        chunk_texts: List[str] = []
        chunk_meta: List[tuple[int, str]] = []  # (chunk_id, source)

        for filename, content in documents.items():
            pieces = chunk_text(content)
            for piece in pieces:
                chunk_texts.append(piece)
                chunk_meta.append((global_id, filename))
                global_id += 1

        embeddings = embed_texts(chunk_texts, client)

        for (cid, source), text, vec in zip(chunk_meta, chunk_texts, embeddings):
            all_chunks.append(Chunk(chunk_id=cid, text=text, source=source, embedding=vec))

        self.chunks = all_chunks
        self.matrix = embeddings

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[tuple[Chunk, float]]:
        """
        Cosine-similarity search.

        Since both the query and the index are L2-normalized,
        cosine similarity reduces to a simple dot product.

        Returns:
            List of (Chunk, similarity_score) tuples, sorted by score desc.
        """
        if not self.is_ready:
            raise RuntimeError("VectorStore is empty — call build() first")

        # query_embedding: (1536,), matrix: (N, 1536) -> scores: (N,)
        scores = self.matrix @ query_embedding
        top_idx = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_idx]

    def stats(self) -> dict:
        """Summary used by /documents and /health."""
        per_source: dict[str, dict] = {}
        for c in self.chunks:
            entry = per_source.setdefault(c.source, {"chunks": 0, "chars": 0})
            entry["chunks"] += 1
            entry["chars"] += len(c.text)
        return {
            "total_documents": len(per_source),
            "total_chunks": len(self.chunks),
            "per_source": per_source,
        }


# =====================================================
# Convenience: embed a single query
# =====================================================

def embed_query(query: str, client: OpenAI) -> np.ndarray:
    """Embed a single query string and return a 1-D normalized vector."""
    return embed_texts([query], client)[0]

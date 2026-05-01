"""
LLM-related logic for the Medical RAG Assistant.

Three operations:
1. answer_with_context — RAG generation: take retrieved chunks + question -> answer
2. simplify_text — rewrite a medical text in plain language
3. extract_terms — pull medical terms from a text and return them as structured JSON

All three call the OpenAI Chat Completions API. Term extraction uses
JSON-mode (response_format={"type": "json_object"}) to guarantee parseable
structured output.
"""
import json
from typing import List

from openai import OpenAI

from rag import Chunk

CHAT_MODEL = "gpt-4o-mini"  # good quality, very cheap, fast

# Disclaimer that the model must include in every answer.
DISCLAIMER = (
    "This information is for educational purposes only and is not a substitute "
    "for professional medical advice. Always consult a qualified healthcare "
    "provider regarding any medication."
)


# =====================================================
# 1. RAG: answer based on retrieved context
# =====================================================

ANSWER_SYSTEM_PROMPT = """You are a medical text assistant. You answer questions about medications using ONLY the provided context.

Strict rules:
- Use ONLY information from the CONTEXT section. Do not use prior knowledge.
- If the context does not contain the answer, say so explicitly. Never guess or invent details such as dosages, side effects, or warnings.
- Write clearly and in simple language a non-specialist can understand.
- When a number, dose, or warning matters, mention it precisely as it appears in the context.
- Always include a short disclaimer at the end of the answer.
- Keep the answer focused and concise (3-6 sentences usually enough).
"""


def answer_with_context(
    question: str,
    chunks: List[Chunk],
    client: OpenAI,
) -> str:
    """
    Generate an answer to `question` using only `chunks` as the source of truth.
    """
    if not chunks:
        return (
            "I could not find any relevant information in the documents for this question. "
            f"\n\n{DISCLAIMER}"
        )

    context_blocks = []
    for c in chunks:
        context_blocks.append(f"[Source: {c.source}, chunk {c.chunk_id}]\n{c.text}")
    context = "\n\n---\n\n".join(context_blocks)

    user_prompt = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer the question using only the context above. End with a one-sentence disclaimer."
    )

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,  # low randomness for medical content
    )
    return response.choices[0].message.content.strip()


# =====================================================
# 2. Simplify medical text
# =====================================================

SIMPLIFY_SYSTEM_PROMPT = """You rewrite medical texts into plain, friendly language for the general public.

Rules:
- Replace medical jargon with everyday words. When you keep a medical term, briefly explain it in parentheses.
- Use short sentences.
- Keep all factual information from the original (do not invent or omit warnings).
- Do not give personal medical advice. State the information neutrally.
- Aim for an 8th-grade reading level.
"""


def simplify_text(text: str, client: OpenAI) -> str:
    """Rewrite `text` in plain language."""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SIMPLIFY_SYSTEM_PROMPT},
            {"role": "user", "content": f"Rewrite this in plain language:\n\n{text}"},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# =====================================================
# 3. Extract medical terms (structured JSON output)
# =====================================================

EXTRACT_TERMS_SYSTEM_PROMPT = """You extract medical terms from a text and return them as JSON.

Rules:
- Identify only meaningful medical terms: drug names, conditions, symptoms, body parts, procedures, measurements.
- For each term provide:
  * "term": the term as it appears in the text
  * "category": one of "drug", "condition", "symptom", "body_part", "procedure", "measurement", "other"
  * "plain_definition": a one-sentence definition for non-specialists
- Return strict JSON in this format and nothing else:
  {"terms": [ {"term": "...", "category": "...", "plain_definition": "..."}, ... ]}
- If no medical terms are found, return {"terms": []}.
- Skip generic words like "pain", "fever" only if they were already explained earlier in the text. Default to including them.
"""


def extract_terms(text: str, client: OpenAI) -> List[dict]:
    """
    Extract medical terms as structured JSON.

    Uses OpenAI's JSON mode to guarantee the output is parseable JSON.
    """
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": EXTRACT_TERMS_SYSTEM_PROMPT},
            {"role": "user", "content": f"Extract medical terms from this text:\n\n{text}"},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        # Defensive: model returned non-JSON despite JSON mode.
        # Should not happen with response_format=json_object, but we fail safely.
        return []
    return data.get("terms", [])

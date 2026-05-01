"""
End-to-end smoke tests for the Medical Text Assistant API.

Run AFTER the server is up:

    # Terminal 1
    uvicorn app:app --reload

    # Terminal 2
    python test_api.py

The script hits every endpoint, prints the results, and saves them to
`test_results.json` for the homework writeup.
"""
import json
from datetime import datetime
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000"


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def call(method: str, path: str, **kwargs) -> dict:
    """Make a request and return parsed JSON, printing a short summary."""
    url = BASE_URL + path
    response = requests.request(method, url, timeout=60, **kwargs)
    print(f"[{method} {path}] -> HTTP {response.status_code}")
    response.raise_for_status()
    return response.json()


def main() -> None:
    results: dict = {"timestamp": datetime.now().isoformat(), "tests": []}

    # -----------------------------------------------------
    section("Test 1: GET /health")
    # -----------------------------------------------------
    data = call("GET", "/health")
    print(json.dumps(data, indent=2))
    results["tests"].append({"name": "health", "request": None, "response": data})

    # -----------------------------------------------------
    section("Test 2: GET /documents")
    # -----------------------------------------------------
    data = call("GET", "/documents")
    print(json.dumps(data, indent=2))
    results["tests"].append({"name": "documents", "request": None, "response": data})

    # -----------------------------------------------------
    section("Test 3: POST /rag/search — 'How much ibuprofen is safe per day?'")
    # -----------------------------------------------------
    body = {"query": "How much ibuprofen is safe per day?", "top_k": 3}
    data = call("POST", "/rag/search", json=body)
    print(json.dumps(data, indent=2)[:1500])  # first 1500 chars
    results["tests"].append({"name": "rag_search", "request": body, "response": data})

    # -----------------------------------------------------
    section("Test 4: POST /rag/ask — same question, full RAG with LLM")
    # -----------------------------------------------------
    body = {"question": "How much ibuprofen is safe per day for an adult?", "top_k": 3}
    data = call("POST", "/rag/ask", json=body)
    print(json.dumps(data, indent=2))
    results["tests"].append({"name": "rag_ask_dose", "request": body, "response": data})

    # -----------------------------------------------------
    section("Test 5: POST /rag/ask — antibiotic question")
    # -----------------------------------------------------
    body = {
        "question": "What should I do if I miss a dose of amoxicillin?",
        "top_k": 3,
    }
    data = call("POST", "/rag/ask", json=body)
    print(json.dumps(data, indent=2))
    results["tests"].append({"name": "rag_ask_amoxicillin", "request": body, "response": data})

    # -----------------------------------------------------
    section("Test 6: POST /rag/ask — out-of-scope question (model should refuse)")
    # -----------------------------------------------------
    body = {
        "question": "What is the recommended dose of warfarin for stroke prevention?",
        "top_k": 3,
    }
    data = call("POST", "/rag/ask", json=body)
    print(json.dumps(data, indent=2))
    results["tests"].append({"name": "rag_ask_out_of_scope", "request": body, "response": data})

    # -----------------------------------------------------
    section("Test 7: POST /simplify-text")
    # -----------------------------------------------------
    body = {
        "text": (
            "Ibuprofen is a nonsteroidal anti-inflammatory drug (NSAID) that "
            "inhibits cyclooxygenase enzymes, reducing prostaglandin synthesis "
            "and thereby decreasing inflammation, pain, and pyrexia. "
            "Concomitant use with anticoagulants increases hemorrhagic risk."
        )
    }
    data = call("POST", "/simplify-text", json=body)
    print(json.dumps(data, indent=2))
    results["tests"].append({"name": "simplify", "request": body, "response": data})

    # -----------------------------------------------------
    section("Test 8: POST /extract-terms")
    # -----------------------------------------------------
    body = {
        "text": (
            "The patient was prescribed amoxicillin 500 mg three times daily "
            "for acute otitis media. He also reported intermittent dyspepsia "
            "and was advised to take the antibiotic with food. Follow-up "
            "tympanometry was scheduled in 14 days."
        )
    }
    data = call("POST", "/extract-terms", json=body)
    print(json.dumps(data, indent=2))
    results["tests"].append({"name": "extract_terms", "request": body, "response": data})

    # -----------------------------------------------------
    # Save everything for the writeup
    # -----------------------------------------------------
    out = Path(__file__).parent / "test_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    section(f"All tests passed. Results saved to {out.name}")


if __name__ == "__main__":
    main()

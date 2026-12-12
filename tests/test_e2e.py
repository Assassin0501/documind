"""DocuMind Phase 2 — End-to-End Integration Test"""

import requests
import json
import sys

BASE = "http://localhost:8000"


def test_e2e():
    # Step 1: Health check
    print("=== Health Check ===")
    r = requests.get(f"{BASE}/health", timeout=10)
    h = r.json()
    gemini = h["gemini_api"]
    db = h["database"]
    docs = h["documents_count"]
    print(f"  Gemini: {gemini}  DB: {db}  Docs: {docs}")
    assert gemini == "connected", f"Gemini not connected: {gemini}"

    # Step 2: Upload a test document
    print("\n=== Upload Document ===")
    test_doc = """# Machine Learning Fundamentals

## Supervised Learning

Supervised learning is a type of machine learning where the model is trained on labeled data.
The algorithm learns a mapping function from input features to output labels.
Common algorithms include linear regression for continuous outputs and logistic regression for classification.

Decision trees are another popular supervised learning method.
They work by recursively splitting the data based on feature values that maximize information gain.
Random forests extend this by building multiple decision trees and aggregating their predictions.

## Neural Networks

Neural networks are inspired by the biological structure of the human brain.
They consist of interconnected layers of nodes (neurons) that process information.
Deep learning refers to neural networks with many hidden layers.

Convolutional Neural Networks (CNNs) are specialized for processing grid-like data such as images.
They use convolutional filters to detect spatial patterns and hierarchical features.

Transformers represent the latest breakthrough in neural network architectures.
They use self-attention mechanisms to process sequential data in parallel, enabling much faster training than recurrent networks.
Models like BERT and GPT are based on the transformer architecture.

## Evaluation Metrics

Model evaluation is crucial in machine learning.
For classification tasks, common metrics include accuracy, precision, recall, and F1-score.
For regression tasks, Mean Squared Error (MSE) and R-squared are widely used.

Cross-validation is a technique for assessing model generalization.
K-fold cross-validation divides the data into K subsets and trains the model K times, each time using a different subset for validation.
"""

    files = {"file": ("ml_fundamentals.md", test_doc.encode(), "text/markdown")}
    r = requests.post(f"{BASE}/api/documents/upload", files=files, timeout=120)
    data = r.json()
    print(f"  Status: {r.status_code}")
    print(f"  Pages: {data.get('page_count')}, Chunks: {data.get('chunk_count')}")
    print(f"  Message: {data.get('message')}")
    assert r.status_code == 201, f"Upload failed: {r.status_code}"
    doc_id = data["id"]

    # Step 3: Verify health updated
    print("\n=== Post-Upload Health ===")
    r = requests.get(f"{BASE}/health", timeout=10)
    h = r.json()
    print(f"  Docs: {h['documents_count']}  Chunks: {h['chunks_count']}")
    assert h["chunks_count"] > 0, "No chunks in DB after upload"

    # Step 4: Query the pipeline (non-streaming)
    print("\n=== RAG Query (non-streaming) ===")
    r = requests.post(
        f"{BASE}/api/chat",
        json={"query": "What are transformers in machine learning?"},
        timeout=60,
    )
    assert r.status_code == 200, f"Chat failed: {r.status_code}"
    data = r.json()
    answer = data["answer"]
    sources = data.get("sources", [])
    print(f"  Answer ({len(answer)} chars): {answer[:200]}...")
    print(f"  Sources: {len(sources)} citations")
    for s in sources[:3]:
        idx = s["index"]
        name = s["document_name"]
        page = s.get("page_number", "?")
        score = s["relevance_score"]
        print(f"    [{idx}] {name} (p{page}) score={score}")
    assert len(answer) > 50, "Answer too short"
    assert len(sources) > 0, "No sources returned"

    # Step 5: Test streaming endpoint
    print("\n=== RAG Query (streaming) ===")
    r = requests.post(
        f"{BASE}/api/chat/stream",
        json={"query": "Explain cross-validation"},
        stream=True,
        timeout=60,
    )
    events = []
    for line in r.iter_lines(decode_unicode=True):
        if line and line.startswith("data:"):
            try:
                d = json.loads(line[5:].strip())
                events.append(d.get("event", ""))
            except json.JSONDecodeError:
                pass
    event_types = set(events)
    print(f"  Events received: {len(events)}")
    print(f"  Event types: {event_types}")
    assert "sources" in event_types, "No sources event"
    assert "token" in event_types, "No token events"
    assert "done" in event_types, "No done event"
    token_count = events.count("token")
    print(f"  Token events: {token_count}")

    # Step 6: Cleanup
    print("\n=== Cleanup ===")
    r = requests.delete(f"{BASE}/api/documents/{doc_id}", timeout=10)
    print(f"  Delete: {r.status_code} - {r.json()['message']}")
    assert r.status_code == 200

    r = requests.get(f"{BASE}/health", timeout=10)
    h = r.json()
    print(f"  Post-delete docs: {h['documents_count']}  chunks: {h['chunks_count']}")

    print("\n" + "=" * 50)
    print("  ALL E2E TESTS PASSED!")
    print("=" * 50)


if __name__ == "__main__":
    try:
        test_e2e()
    except Exception as e:
        print(f"\n FAILED: {e}")
        sys.exit(1)

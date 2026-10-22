"""
tests/test_api.py
=================
Tests for FastAPI backend endpoints (/api/health, /api/chat, /api/capabilities, etc.).
"""

import pytest
from fastapi.testclient import TestClient
from app.ui.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    """Verify /api/health returns valid status, assistant name, and creator branding."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["assistant"] == "AEXN AI"
    assert "Abdullah Khan Suri" in data["creator"]
    assert data["model_params"] > 0


def test_capabilities_endpoint(client):
    """Verify /api/capabilities reports supported capabilities and autonomy level."""
    res = client.get("/api/capabilities")
    assert res.status_code == 200
    data = res.json()
    assert data["autonomy_level"] == 2
    assert "calculator" in data["capabilities"]
    assert "conversation" in data["capabilities"]


def test_chat_arithmetic(client):
    """Verify POST /api/chat calculates 2 + 3 = 5."""
    res = client.post("/api/chat", json={"message": "What is 2 + 3?"})
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert "5" in data["answer"]
    assert data["source"] == "calculator"


def test_chat_baseline_questions(client):
    """Verify baseline factual prompts return verified structured responses."""
    prompts = [
        ("Hello", "deterministic"),
        ("What is water?", "deterministic"),
        ("What is RAM?", "deterministic"),
        ("What can you do?", "deterministic"),
    ]
    for question, expected_source in prompts:
        res = client.post("/api/chat", json={"message": question})
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert len(data["answer"].strip()) > 0
        assert data["source"] == expected_source


def test_chat_streaming(client):
    """Verify POST /api/chat/stream returns valid Server-Sent Events."""
    res = client.post("/api/chat/stream", json={"message": "What is 2 + 3?"})
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    text = res.text
    assert "data:" in text
    assert "5" in text


def test_index_page(client):
    """Verify index.html is served on root path."""
    res = client.get("/")
    assert res.status_code == 200
    assert "<html" in res.text.lower()
    assert "AEXN AI" in res.text

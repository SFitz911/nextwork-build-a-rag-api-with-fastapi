"""Integration tests against the real local stack (Ollama + ChromaDB). Run embed.py first."""
from fastapi.testclient import TestClient
from app import app

c = TestClient(app)


def test_ask_career_goal():
    r = c.get("/ask", params={"question": "What is my career goal?"}).json()
    print(r)
    assert "solutions engineer" in r["answer"].lower() or "ai solutions" in r["answer"].lower()
    assert any("career goal" in d.lower() for d in r["context_used"])


def test_ask_hobbies_retrieves_right_chunk():
    r = c.get("/ask", params={"question": "What do I enjoy doing for fun?"}).json()
    print(r)
    assert any("hiking" in d for d in r["context_used"])


def test_multi_user_directory():
    assert c.post("/profiles", json={"user": "sam", "text": "Sam is a marine biologist who studies coral reefs.\n\nSam's favourite food is ramen."}).status_code == 201
    assert "sam" in c.get("/users").json()
    r = c.get("/users/sam/ask", params={"question": "What does Sam study?"}).json()
    print(r)
    assert "coral" in r["answer"].lower()
    assert all("Alex" not in d for d in r["context_used"]), "must not leak another user's data"


def test_validation():
    assert c.post("/profiles", json={"user": "Bad Name!", "text": "too short"}).status_code == 422

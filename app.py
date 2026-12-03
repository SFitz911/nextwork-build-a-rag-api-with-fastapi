"""RAG API: Retrieve (ChromaDB) -> Augment (prompt) -> Generate (Ollama), plus a multi-user directory (secret mission)."""
import os

import chromadb
import ollama
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("RAG_MODEL", "qwen2.5:0.5b")

app = FastAPI(title="NextWork RAG API")
client = chromadb.PersistentClient(path=os.environ.get("CHROMA_PATH", "./chroma_db"))
ef = OllamaEmbeddingFunction(model_name="nomic-embed-text", url=OLLAMA_URL)
collection = client.get_or_create_collection(name="personal_profile", embedding_function=ef)
llm = ollama.Client(host=OLLAMA_URL)


def answer(question: str, where: dict | None = None):
    # 1. RETRIEVE the 2 most relevant chunks
    results = collection.query(query_texts=[question], n_results=2, where=where)
    docs = results["documents"][0]
    if not docs:
        raise HTTPException(404, "No knowledge found for that user")
    context = "\n\n".join(docs)
    # 2. AUGMENT the prompt with that context
    prompt = (f"Answer the question using ONLY the context below. If the answer isn't there, say you don't know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
    # 3. GENERATE with the local model
    resp = llm.generate(model=MODEL, prompt=prompt, options={"temperature": 0})
    return {"question": question, "answer": resp["response"].strip(), "context_used": docs}


@app.get("/ask")
def ask(question: str):
    return answer(question, where={"user": "default"})


# ---------- Secret mission: multi-user AI directory ----------
class Profile(BaseModel):
    user: str = Field(pattern=r"^[a-z0-9_-]{2,32}$")
    text: str = Field(min_length=10, max_length=5000)


@app.post("/profiles", status_code=201)
def add_profile(p: Profile):
    chunks = [c.strip() for c in p.text.split("\n\n") if c.strip()]
    collection.upsert(ids=[f"{p.user}-{i}" for i in range(len(chunks))], documents=chunks,
                      metadatas=[{"source": "api", "user": p.user, "chunk_index": i} for i in range(len(chunks))])
    return {"user": p.user, "chunks": len(chunks)}


@app.get("/users")
def users():
    metas = collection.get(include=["metadatas"])["metadatas"]
    return sorted({m["user"] for m in metas})


@app.get("/users/{user}/ask")
def ask_user(user: str, question: str):
    return answer(question, where={"user": user})

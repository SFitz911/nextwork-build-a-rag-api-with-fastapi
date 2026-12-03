"""Build the knowledge base: chunk profile.txt by paragraph and store embeddings in ChromaDB."""
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction

with open("profile.txt") as f:
    text = f.read()
chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
print(f"Loaded {len(chunks)} chunks from profile.txt")

client = chromadb.PersistentClient(path="./chroma_db")
ef = OllamaEmbeddingFunction(model_name="nomic-embed-text", url="http://localhost:11434")
collection = client.get_or_create_collection(name="personal_profile", embedding_function=ef)
collection.upsert(ids=[f"chunk{i}" for i in range(len(chunks))], documents=chunks,
                  metadatas=[{"source": "profile", "user": "default", "chunk_index": i} for i in range(len(chunks))])
print(f"Added {len(chunks)} chunks to the 'personal_profile' collection.")

hit = collection.query(query_texts=["What does this person do for fun?"], n_results=1)
print("Test retrieval:", hit["documents"][0][0])

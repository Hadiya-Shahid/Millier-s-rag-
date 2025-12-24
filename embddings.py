import pickle
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

VECTOR_DIR = Path("vector_store")
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

if __name__ == "__main__":
    with open(VECTOR_DIR / "child_documents.pkl", "rb") as f:
        child_documents = pickle.load(f)

    child_texts = [c["text"] for c in child_documents]
    child_embeddings = embedding_model.encode(child_texts, batch_size=8, convert_to_numpy=True, show_progress_bar=True)

    embedding_dim = child_embeddings.shape[1]
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(child_embeddings)

    faiss.write_index(index, str(VECTOR_DIR / "faiss_index.bin"))
    with open(VECTOR_DIR / "child_metadata.pkl", "wb") as f:
        pickle.dump(child_documents, f)

    print(f"FAISS index created with {index.ntotal} vectors, dimension={embedding_dim}")

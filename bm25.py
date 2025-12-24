import pickle
from rank_bm25 import BM25Okapi
from fastapi import FastAPI
from pathlib import Path

app = FastAPI()
VECTOR_DIR = Path("vector_store")

# Load documents
with open(VECTOR_DIR / "child_documents.pkl", "rb") as f:
    child_documents = pickle.load(f)

# Tokenize and initialize BM25
tokenized_texts = [c["text"].lower().split() for c in child_documents]
bm25 = BM25Okapi(tokenized_texts)

def sparse_search(query, top_k=5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    ranked_indices = scores.argsort()[::-1][:top_k]
    return [child_documents[i] for i in ranked_indices]

@app.post("/query")
def query_rag(query: str):
    results = sparse_search(query)
    return {"results": results}



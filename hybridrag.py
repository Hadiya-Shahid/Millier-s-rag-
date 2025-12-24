import pickle
from embddings import embedding_model
import faiss
from rank_bm25 import BM25Okapi

VECTOR_DIR = "vector_store"

with open(f"{VECTOR_DIR}/child_metadata.pkl", "rb") as f:
    child_documents = pickle.load(f)
faiss_index = faiss.read_index(f"{VECTOR_DIR}/faiss_index.bin")
with open(f"{VECTOR_DIR}/bm25_index.pkl", "rb") as f:
    bm25_data = pickle.load(f)
bm25 = bm25_data["bm25"]

def search_faiss(query, top_k=3):
    vec = embedding_model.encode([query], convert_to_numpy=True)
    distances, indices = faiss_index.search(vec, top_k)
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        child = child_documents[idx]
        results.append({"text": child["text"], "metadata": child["metadata"], "distance": float(dist), "child_id": child["child_id"]})
    return results

def search_bm25(query, top_k=3):
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    top_indices = scores.argsort()[-top_k:][::-1]
    results = []
    for idx in top_indices:
        child = child_documents[idx]
        results.append({"text": child["text"], "metadata": child["metadata"], "score": float(scores[idx]), "child_id": child["child_id"]})
    return results

def reciprocal_rank_fusion(faiss_results, bm25_results, k=60):
    ranks = {}
    for rank, res in enumerate(faiss_results):
        ranks[res["child_id"]] = ranks.get(res["child_id"], 0) + 1/(k+rank+1)
    for rank, res in enumerate(bm25_results):
        ranks[res["child_id"]] = ranks.get(res["child_id"], 0) + 1/(k+rank+1)
    merged = []
    seen_texts = set()
    for res in faiss_results + bm25_results:
        if res["text"] in seen_texts:
            continue
        seen_texts.add(res["text"])
        merged.append({"text": res["text"], "section": res["metadata"]["section"], "source": res["metadata"]["source"], "rrf_score": ranks.get(res["child_id"], 0)})
    merged.sort(key=lambda x: x["rrf_score"], reverse=True)
    return merged

def hybrid_query(query, top_k=3):
    dense = search_faiss(query, top_k)
    sparse = search_bm25(query, top_k)
    merged = reciprocal_rank_fusion(dense, sparse)
    return merged[:top_k]

if __name__ == "__main__":
    q = "eggless cakes"
    results = hybrid_query(q, top_k=3)
    for r in results:
        print(f"{r['section']}: {r['text'][:200]} (RRF {r['rrf_score']:.4f})")

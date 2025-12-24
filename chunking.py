import pickle
import uuid
import re
from pathlib import Path

VECTOR_DIR = Path("vector_store")

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def build_parent_documents(documents):
    from collections import defaultdict
    section_map = defaultdict(list)
    for doc in documents:
        section = doc["metadata"].get("section", "General")
        section_map[section].append(doc["text"])

    parents = []
    for section, texts in section_map.items():
        merged_text = clean_text(" ".join(texts))
        if len(merged_text) < 80:
            continue
        parents.append({
            "parent_id": str(uuid.uuid4()),
            "parent_text": merged_text,
            "metadata": {"source": "millers_bakery", "section": section, "num_children": len(texts)}
        })
    return parents

def semantic_child_chunking(parent_docs, max_chunk_words=60, overlap_words=15):
    child_chunks = []
    for parent in parent_docs:
        words = parent["parent_text"].split()
        start = 0
        while start < len(words):
            end = min(start + max_chunk_words, len(words))
            chunk_text = clean_text(" ".join(words[start:end]))
            if len(chunk_text.split()) > 10:
                child_chunks.append({
                    "child_id": str(uuid.uuid4()),
                    "parent_id": parent["parent_id"],
                    "text": chunk_text,
                    "metadata": {"source": parent["metadata"]["source"], "section": parent["metadata"]["section"]}
                })
            start += max_chunk_words - overlap_words
    return child_chunks

if __name__ == "__main__":
    with open(VECTOR_DIR / "raw_documents.pkl", "rb") as f:
        documents = pickle.load(f)

    parent_documents = build_parent_documents(documents)
    child_documents = semantic_child_chunking(parent_documents)

    with open(VECTOR_DIR / "parent_documents.pkl", "wb") as f:
        pickle.dump(parent_documents, f)
    with open(VECTOR_DIR / "child_documents.pkl", "wb") as f:
        pickle.dump(child_documents, f)

    print(f"Created {len(parent_documents)} parents and {len(child_documents)} child chunks")

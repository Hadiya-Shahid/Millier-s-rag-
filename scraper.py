import requests
from bs4 import BeautifulSoup
import re
import pickle
from pathlib import Path

VECTOR_DIR = Path("vector_store")
VECTOR_DIR.mkdir(exist_ok=True)

BASE_URL = "https://www.themillersbakery.com/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"
}

def fetch_page(url: str) -> str:
    response = requests.get(url, headers=HEADERS, timeout=15)
    response.raise_for_status()
    return response.text

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()

def extract_sections(html: str, url: str):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "form", "button"]):
        tag.decompose()
    documents = []
    current_section = "General"
    for element in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        if element.name in ["h1", "h2", "h3"]:
            current_section = clean_text(element.get_text())
            continue
        text = clean_text(element.get_text())
        if len(text) < 30:
            continue
        documents.append({
            "text": text,
            "metadata": {"source": "millers_bakery", "url": url, "section": current_section}
        })
    return documents

if __name__ == "__main__":
    html = fetch_page(BASE_URL)
    documents = extract_sections(html, BASE_URL)
    with open(VECTOR_DIR / "raw_documents.pkl", "wb") as f:
        pickle.dump(documents, f)
    print(f"Scraped {len(documents)} documents from {BASE_URL}")

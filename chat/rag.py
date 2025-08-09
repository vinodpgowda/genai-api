import os, glob
import numpy as np
from openai import OpenAI

# Setup
CLIENT = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
DATA_DIR = os.getenv("RAG_DATA_DIR", "./data")

# Globals
DOCUMENTS = []
EMBEDDINGS = None

def load_documents():
    docs = []
    for ext in ("*.txt", "*.md"):
        for file in glob.glob(os.path.join(DATA_DIR, ext)):
            with open(file, "r", encoding="utf-8", errors="ignore") as f:
                docs.append({"source": os.path.basename(file), "text": f.read().strip()})
    return docs

def embed_text(text):
    resp = CLIENT.embeddings.create(model=EMBED_MODEL, input=text)
    return np.array(resp.data[0].embedding, dtype=np.float32)

def normalize(vec):
    norm = np.linalg.norm(vec)
    return vec / (norm + 1e-12)

def build_index():
    global DOCUMENTS, EMBEDDINGS
    DOCUMENTS = load_documents()
    if not DOCUMENTS:
        EMBEDDINGS = None
        return
    all_vecs = [normalize(embed_text(d["text"])) for d in DOCUMENTS]
    EMBEDDINGS = np.vstack(all_vecs)
    print(f"Indexed {len(DOCUMENTS)} documents from {DATA_DIR}")

def search(query, k=1):
    if EMBEDDINGS is None:
        return []
    qvec = normalize(embed_text(query))
    sims = EMBEDDINGS @ qvec
    idx = np.argsort(-sims)[:k]
    return [DOCUMENTS[i] for i in idx]

# Build on import
build_index()

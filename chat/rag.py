import os
import glob
import numpy as np
from pymongo import MongoClient
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
MONGO_URI = os.getenv("MONGODB_URI")
MONGO_DB = os.getenv("MONGODB_DB", "hackathon_db")
MONGO_COLLECTION = os.getenv("MONGODB_COLLECTION", "hackuta")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

mongo_client = MongoClient(MONGO_URI)
collection = mongo_client[MONGO_DB][MONGO_COLLECTION]
openai_client = OpenAI(api_key=OPENAI_API_KEY)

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
                docs.append(
                    {"source": os.path.basename(file), "text": f.read().strip()}
                )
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


def embed_query(query):
    embedding_response = openai_client.embeddings.create(
        input=query, model=OPENAI_EMBEDDING_MODEL
    )
    return embedding_response.data[0].embedding


def search(query, k=3):
    query_embedding = embed_query(query)
    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",  # Your Atlas vector index name
                "queryVector": query_embedding,
                "path": "embedding",
                "numCandidates": 100,
                "limit": k,
            }
        }
    ]
    results = list(collection.aggregate(pipeline))
    return [{"text": doc["text"], "source": doc.get("source", "")} for doc in results]


# Build on import
build_index()

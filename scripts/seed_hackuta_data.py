from pymongo import MongoClient
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
MONGO_URI = os.getenv("MONGODB_URI")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai_embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL")

mongo_client = MongoClient(MONGO_URI)
db = mongo_client["hackathon_db"]
collection = db["hackuta"]

# 1. Delete existing documents
collection.delete_many({})

# 2. Hackathon facts
facts = [
    "HackUTA is a hackathon organized by the ACM organization of The University of Texas at Arlington.",
    "HackUTA is scheduled on October 20th, 2025, in CSE department University of Texas at Arlington.",
    "HackUTA 2025 is sponsored by Apple, Meta, Google, and Microsoft.",
    "The winner of HackUTA 2025 is awarded with an internship at META.",
    "The runner-up of HackUTA 2025 is awarded with an internship at Google.",
    "The 3rd place is awarded with a $500 cash prize.",
    "There is no rewards just for participation but everyone can get goodies from the sponsors.",
]

# 3. Initialize OpenAI client
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# 4. Generate embeddings and create documents
docs = []
for i, fact in enumerate(facts):
    embedding_response = openai_client.embeddings.create(
        input=fact, model=openai_embedding_model
    )
    embedding = embedding_response.data[0].embedding
    docs.append(
        {
            "hackathon": "Hack UTA",
            "text": fact,
            "source": f"seed.txt#{i+1}",
            "embedding": embedding,
        }
    )

# 5. Insert into MongoDB Atlas
result = collection.insert_many(docs)
print(
    f"Inserted {len(result.inserted_ids)} documents with embeddings into MongoDB Atlas"
)

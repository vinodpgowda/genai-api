# Save this as test_openai.py
import os
from dotenv import load_dotenv

load_dotenv()
from openai import OpenAI

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("OPENAI_API_KEY not set in environment.")
    exit(1)

client = OpenAI(api_key=api_key)
try:
    models = client.models.list()
    print("API key is valid. Available models:")
    for m in models.data:
        print("-", m.id)
except Exception as e:
    print("API key is invalid or there was an error:", e)

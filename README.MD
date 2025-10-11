# GenAI Hackathon API

## Overview

This project is a modular, scalable backend for conversational AI, designed for hackathon use and rapid prototyping. It combines **memory/context engineering** with **Retrieval-Augmented Generation (RAG)** using MongoDB Atlas vector search and OpenAI LLMs. The system intelligently decides whether to answer from session memory/summary or perform a full RAG search for each user query, optimizing both latency and relevance.

## Features

- **Hybrid Context Handling:**  
  Uses a summary memory for fast, context-aware responses and triggers RAG only when needed.
- **MongoDB Atlas Vector Search:**  
  Efficient retrieval of relevant documents using native vector search.
- **OpenAI Integration:**  
  Supports multiple models for both decision logic and answer generation.
- **Easy Extensibility:**  
  Modular codebase allows for quick changes and experimentation.
- **Demo-Friendly:**  
  Shared memory and simple update logic for easy local testing.

## How It Works

1. **User Query:**  
   The API receives a user message.
2. **Decision Logic:**  
   A lightweight LLM (can be local or API-based) determines if the query can be answered from memory/summary or requires a RAG search.
3. **Response Generation:**
   - If memory is sufficient, the answer is generated using the summary.
   - If not, the system retrieves relevant context from MongoDB Atlas and generates the answer using RAG.
4. **Summary Update:**  
   Conversation history is summarized asynchronously to keep memory concise and relevant.

## Quick Start

1. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
2. **Set up environment variables:**
   - `OPENAI_API_KEY`
   - `MONGODB_URI`
   - `OPENAI_MODEL`
   - `OPENAI_EMBEDDING_MODEL`
3. **Seed MongoDB with context data:**
   ```
   python scripts/seed_hackuta_data.py
   ```
4. **Run the server:**
   ```
   python manage.py runserver
   ```
5. **Test endpoints:**  
   Use Postman, curl, or your frontend to interact with `/chat/rag_generate/`.

## Future Scope

- **Session Management:**  
  Add per-user sessions for personalized memory, preferences, and context.
- **Local Model Integration:**  
  Use lightweight local models for decision logic to further reduce latency and cost.
- **Advanced Summarization:**  
  Implement smarter, windowed, or hierarchical summarization for long conversations.
- **Frontend UI:**  
  Build a chat interface for real-time user interaction.
- **Security & Monitoring:**  
  Add authentication, rate limiting, and logging for production deployment.
- **Scalable Deployment:**  
  Containerize and deploy on cloud platforms with auto-scaling and load balancing.
- **Multi-modal Support:**  
  Extend to handle images, audio, or other data types in RAG.

## Thoughts

This project showcases the power of combining memory and retrieval for conversational AI. By intelligently deciding when to use memory or external knowledge, it achieves both speed and relevance—key for real-world applications. The modular design makes it easy to adapt, scale, and innovate, whether for hackathons or production systems.

---

**Built for GenAI Hackathon 2025.**

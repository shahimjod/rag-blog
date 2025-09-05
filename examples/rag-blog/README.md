RAG Blog (Gemini + Pinecone + LangChain)

Minimal Retrieval-Augmented Generation example:
- Embeddings: Google Gemini models/embedding-001
- Vector DB: Pinecone (serverless)
- LLM (query): Gemini chat

Setup
1) Copy .env.example to .env and fill in real keys.
2) Install deps:
```
python -m pip install google-generativeai langchain-google-genai
```

Ingest
```
python ingest.py
```
Splits blog.txt, builds embeddings, upserts to Pinecone.

Query
```
python query.py
```
Retrieves and answers using Gemini.

Notes
- Pinecone index dimension must match embeddings (Gemini: 768). Example uses gemini-rag-blog.
- Disable LangSmith tracing unless configured.


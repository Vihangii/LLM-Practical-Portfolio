# Settings shared by ingest.py, rag_pipeline.py and app.py

DATA_DIR = "data"              # folder with the PDF documents
DB_DIR = "chroma_db"           # folder where ChromaDB saves the vectors
COLLECTION_NAME = "university_docs"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"   # Ollama embedding model
LLM_MODEL = "llama3.2:3b"                  # Ollama chat model

CHUNK_SIZE = 700       # characters per chunk
CHUNK_OVERLAP = 120    # overlap so sentences are not cut between chunks
TOP_K = 6              # number of chunks retrieved for each question

# instruction added in front of every question before it is embedded (recommended for Qwen3-Embedding)
QUERY_INSTRUCTION = ("Instruct: Given a question, retrieve passages from the documents "
                     "that answer the question\nQuery: ")
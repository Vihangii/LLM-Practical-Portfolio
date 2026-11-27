"""
ingest.py - loads PDF files, splits them into chunks, creates embeddings
and stores them in ChromaDB.

Run:  python ingest.py
"""

import hashlib
import os

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

import config


class QueryInstructEmbeddings(OllamaEmbeddings):
    """Qwen3-Embedding works better when the question has a short instruction in
    front of it. Only questions get the instruction - documents are embedded as they are."""

    def embed_query(self, text):
        return super().embed_query(config.QUERY_INSTRUCTION + text)


def get_vectorstore():
    embeddings = QueryInstructEmbeddings(model=config.EMBEDDING_MODEL)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.DB_DIR,
    )


def load_pdf(path):
    """Read a PDF page by page and keep the file name and page number as metadata."""
    docs = []
    file_name = os.path.basename(path)
    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if text:  # skip empty / image-only pages
                docs.append(Document(page_content=text,
                                     metadata={"source": file_name, "page": page_number}))
    return docs


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def make_chunk_ids(chunks):
    """Same file + page + chunk position always gives the same id, so adding a PDF
    again updates its chunks instead of storing duplicates."""
    ids = []
    counters = {}
    for chunk in chunks:
        key = f"{chunk.metadata['source']}-{chunk.metadata['page']}"
        counters[key] = counters.get(key, 0) + 1
        raw_id = f"{key}-{counters[key]}"
        ids.append(hashlib.md5(raw_id.encode()).hexdigest())
    return ids


def ingest_files(pdf_paths, vectorstore=None):
    """Load, split and store a list of PDF files. Returns (pages, chunks)."""
    vectorstore = vectorstore or get_vectorstore()
    pages = []
    for path in pdf_paths:
        pages.extend(load_pdf(path))

    if not pages:
        return 0, 0

    chunks = split_documents(pages)
    vectorstore.add_documents(chunks, ids=make_chunk_ids(chunks))
    return len(pages), len(chunks)


def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    pdf_paths = [os.path.join(config.DATA_DIR, f)
                 for f in sorted(os.listdir(config.DATA_DIR)) if f.lower().endswith(".pdf")]

    if not pdf_paths:
        print(f"No PDF files found in the '{config.DATA_DIR}' folder.")
        return

    print("PDF files found:")
    for path in pdf_paths:
        print("  -", os.path.basename(path))

    vectorstore = get_vectorstore()
    pages, chunks = ingest_files(pdf_paths, vectorstore)

    print(f"\nPages loaded   : {pages}")
    print(f"Chunks created : {chunks}")
    print(f"Total chunks in ChromaDB: {vectorstore._collection.count()}")
    print("Ingestion complete.")


if __name__ == "__main__":
    main()
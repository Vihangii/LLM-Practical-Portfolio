

import os

import streamlit as st

import config
from ingest import get_vectorstore, ingest_files
from rag_pipeline import answer_question, get_llm

UPLOAD_DIR = os.path.join(config.DATA_DIR, "uploads")

st.set_page_config(page_title="University AI Assistant", page_icon="🎓")
st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents")


@st.cache_resource
def load_resources():
    return get_vectorstore(), get_llm()


vectorstore, llm = load_resources()

# ---------- Sidebar: upload PDFs ----------
with st.sidebar:
    st.header("📄 Documents")
    uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

    if st.button("Add to knowledge base", disabled=not uploaded_files):
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        saved_paths = []
        for file in uploaded_files:
            path = os.path.join(UPLOAD_DIR, file.name)
            with open(path, "wb") as f:
                f.write(file.getbuffer())
            saved_paths.append(path)

        with st.spinner("Reading and embedding the PDFs..."):
            pages, chunks = ingest_files(saved_paths, vectorstore)

        if chunks:
            st.success(f"Added {len(saved_paths)} file(s): {pages} pages, {chunks} chunks")
        else:
            st.warning("No text found in the uploaded PDF(s). Scanned PDFs are not supported.")

    st.divider()
    st.metric("Chunks in database", vectorstore._collection.count())

    stored = vectorstore.get(include=["metadatas"])["metadatas"]
    file_names = sorted({m["source"] for m in stored})
    if file_names:
        st.write("**Documents loaded:**")
        for name in file_names:
            st.write("-", name)

    if st.button("Clear chat"):
        st.session_state.messages = []

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.write("-", source)

question = st.chat_input("Ask your university question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            answer, docs = answer_question(question, vectorstore, llm)
        sources = sorted({f"{d.metadata['source']} (page {d.metadata['page']})" for d in docs})
        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for source in sources:
                    st.write("-", source)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
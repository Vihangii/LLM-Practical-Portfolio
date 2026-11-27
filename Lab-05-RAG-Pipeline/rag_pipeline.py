

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

import config
from ingest import get_vectorstore


PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful university assistant. Answer the question using ONLY the context "
     "from the university documents below. If the answer is not in the context, say that "
     "you could not find it in the documents. Do not make up information.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def get_llm():
    return ChatOllama(model=config.LLM_MODEL, temperature=0)


def format_context(docs):
    parts = []
    for doc in docs:
        source = f"[{doc.metadata.get('source')}, page {doc.metadata.get('page')}]"
        parts.append(f"{source}\n{doc.page_content}")
    return "\n\n".join(parts)


def answer_question(question, vectorstore=None, llm=None):
    """Returns the answer and the list of retrieved chunks."""
    vectorstore = vectorstore or get_vectorstore()
    llm = llm or get_llm()

    retriever = vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})
    docs = retriever.invoke(question)

    if not docs:
        return "No documents have been added yet. Please add some PDFs first.", []

    chain = PROMPT | llm
    response = chain.invoke({"context": format_context(docs), "question": question})
    return response.content, docs


def main():
    vectorstore = get_vectorstore()
    llm = get_llm()
    print(f"Chunks in database: {vectorstore._collection.count()}")

    while True:
        question = input("\nAsk a university question (or exit): ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        answer, docs = answer_question(question, vectorstore, llm)
        print("\nAnswer:", answer)

        sources = sorted({f"{d.metadata['source']} (page {d.metadata['page']})" for d in docs})
        print("\nSources:", ", ".join(sources))


if __name__ == "__main__":
    main()
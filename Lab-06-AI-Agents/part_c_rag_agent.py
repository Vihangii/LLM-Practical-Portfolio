"""
Part C - RAG powered AI Agent

Tools:
  - calculator              : maths
  - search_student_memory   : long-term memory from Part B (SQLite)
  - search_university_knowledge : RAG search in the Lab 05 ChromaDB knowledge base

Run:  python part_c_rag_agent.py
"""

import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from part_b_memory_agent import (calculator, extract_and_save_memories, get_all_memories,
                                 init_db, llm, search_student_memory)

# ---------- use the RAG pipeline from Lab 05 ----------
LAB5_DIR = Path(__file__).resolve().parent.parent / "Lab-05-RAG-Pipeline"
sys.path.insert(0, str(LAB5_DIR))

import config as rag_config                       # Lab 05 config.py
rag_config.DB_DIR = str(LAB5_DIR / "chroma_db")    # point to the Lab 05 database
from ingest import get_vectorstore                 # Lab 05 ingest.py

vectorstore = get_vectorstore()
SHORT_TERM_LIMIT = 10


@tool
def search_university_knowledge(query: str) -> str:
    """Search the university knowledge base (PDF documents such as handbooks, module
    briefs, lab sheets and research papers) for information that answers the question."""
    print(f'[EXECUTING] Searching university knowledge for: "{query}"...')
    docs = vectorstore.similarity_search(query, k=4)
    if not docs:
        return "No documents found in the knowledge base."

    parts = []
    for doc in docs:
        source = f"Source: {Path(doc.metadata['source']).name}, Page: {doc.metadata['page']}"
        parts.append(f"{source}\n{doc.page_content[:800]}")
    return "\n\n".join(parts)


tools = {"calculator": calculator,
         "search_student_memory": search_student_memory,
         "search_university_knowledge": search_university_knowledge}
llm_with_tools = llm.bind_tools(list(tools.values()))

SYSTEM_PROMPT = (
    "You are an intelligent AI assistant for university students. You have three tools:\n"
    "- calculator: for maths calculations\n"
    "- search_student_memory: for information about the user (their name, degree, interests)\n"
    "- search_university_knowledge: for questions about university documents, modules, "
    "lab sheets, assessments or research papers\n"
    "Choose the right tool for the question. When you use search_university_knowledge, answer "
    "only from the returned text and mention the source. If the answer is not there, say so."
)


def run_agent(user_input, history, max_steps=5):
    messages = [SystemMessage(SYSTEM_PROMPT)] + history + [HumanMessage(user_input)]

    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            if call["name"] in tools:
                result = tools[call["name"]].invoke(call["args"])
            else:
                result = f"Unknown tool: {call['name']}"
            preview = str(result) if len(str(result)) < 400 else str(result)[:400] + " ..."
            print(f"[TOOL RESULT] {preview}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Stopped: too many steps."


def main():
    init_db()
    history = []

    print("=" * 40)
    print("RAG POWERED STUDENT AI AGENT")
    print("TOOLS: calculator, memory, university knowledge")
    print(f"KNOWLEDGE BASE: {vectorstore._collection.count()} chunks")
    print("=" * 40)
    print("Type 'memories' to see saved memories, 'exit' to quit.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue
        if user_input.lower() == "memories":
            print("\n".join(f"- {m}" for m in get_all_memories()) or "No memories saved.")
            continue

        extract_and_save_memories(user_input)
        answer = run_agent(user_input, history)

        history.extend([HumanMessage(user_input), AIMessage(answer)])
        history = history[-SHORT_TERM_LIMIT:]
        print("[SHORT-TERM MEMORY] Conversation updated.")
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
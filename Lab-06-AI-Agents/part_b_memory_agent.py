"""
Part B - AI Agent with Memory (SQLite)

Short-term memory : the recent conversation messages (kept while the program runs)
Long-term memory  : facts about the user saved in a SQLite database (kept after restarting)
Tools             : calculator, search_student_memory

Run with memory    :  python part_b_memory_agent.py
Run without memory :  python part_b_memory_agent.py --no-memory
Type 'memories' to see everything saved in the database.
"""

import re
import sqlite3
import sys
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from part_a_calculator_agent import safe_eval

DB_PATH = "student_memory.db"
SHORT_TERM_LIMIT = 10        # number of recent messages kept in short-term memory

llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ---------------- Long-term memory (SQLite) ----------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS memories (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            content TEXT UNIQUE,
                            created_at TEXT)""")


def save_memory(fact):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("INSERT OR IGNORE INTO memories (content, created_at) VALUES (?, ?)",
                              (fact, datetime.now().strftime("%Y-%m-%d %H:%M")))
        return cursor.rowcount == 1          # False if the same fact was already saved


def get_all_memories():
    with sqlite3.connect(DB_PATH) as conn:
        return [row[0] for row in conn.execute("SELECT content FROM memories ORDER BY id")]


STOP_WORDS = {"what", "is", "my", "the", "a", "an", "do", "you", "i", "me", "am", "are",
              "who", "which", "where", "when", "how", "know", "about", "remember", "tell", "of",
              "to", "in", "and", "did", "say", "your", "it", "can"}


def search_memories(query):
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOP_WORDS]
    memories = get_all_memories()
    if not words:
        return memories[-5:]
    # compare only the start of each word, so "interests" also matches "interested"
    stems = [w[:5] for w in words]
    return [m for m in memories if any(stem in m.lower() for stem in stems)]


EXTRACT_PROMPT = """Extract personal facts that the user tells you about themselves
(name, degree, year of study, university, interests, goals, plans or preferences).
Write each fact on its own line starting with "- User". If there are no personal facts, write NONE.

Examples:
Message: My name is Amal and I study IT.
- User's name is Amal.
- User studies IT.

Message: I want to learn more about robotics.
- User wants to learn more about robotics.

Message: I like playing cricket on weekends.
- User likes playing cricket on weekends.

Message: Hello, how are you
NONE

Message: {message}
"""

# a fact line can start with "-", "*", "•" or a number like "1."
FACT_LINE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s*(User.*)$", re.IGNORECASE)


# phrases that show the LLM wrote a "non-fact" instead of NONE
NOT_A_FACT = ("not mention", "does not", "doesn't", "no personal", "not provide",
              "not state", "unknown", "none", "asking", "question")


def is_real_fact(fact):
    return len(fact) > 5 and not any(phrase in fact.lower() for phrase in NOT_A_FACT)


def extract_and_save_memories(user_input):
    """Ask the LLM to pick out personal facts and save them in SQLite."""
    # keep only the statement sentences - questions are not facts to remember
    sentences = re.split(r"(?<=[.!?])\s+", user_input.strip())
    statements = " ".join(s for s in sentences if s and not s.endswith("?"))
    if not statements:
        print("[MEMORY] No new information to save.")
        return

    reply = llm.invoke(EXTRACT_PROMPT.format(message=statements)).content
    facts = [match.group(1).strip() for line in reply.splitlines()
             if (match := FACT_LINE.match(line))]
    facts = [fact for fact in facts if is_real_fact(fact)]

    new_facts = [fact for fact in facts if fact and save_memory(fact)]
    if new_facts:
        print("[NEW MEMORIES DETECTED]")
        for fact in new_facts:
            print(f"[SAVED] {fact}")
    else:
        print("[MEMORY] No new information to save.")


# ---------------- Tools ----------------
@tool
def calculator(expression: str) -> str:
    """Calculate a maths expression such as '25*4' or '(10+5)/3'."""
    expression = expression.replace("×", "*").replace("x", "*").replace("÷", "/").replace(" ", "")
    try:
        result = safe_eval(expression)
    except Exception as error:
        return f"Could not calculate '{expression}': {error}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


@tool
def search_student_memory(query: str) -> str:
    """Search the saved long-term memory for information the user told you before,
    such as their name, degree, interests or goals."""
    results = search_memories(query)
    if results:
        return "Saved memories:\n" + "\n".join(f"- {m}" for m in results)

    # nothing matched the keywords - give all saved memories so the LLM can check them
    all_memories = get_all_memories()
    if not all_memories:
        return "No memories saved yet."
    return ("No exact match. All saved memories:\n"
            + "\n".join(f"- {m}" for m in all_memories))


tools = {"calculator": calculator, "search_student_memory": search_student_memory}
llm_with_tools = llm.bind_tools(list(tools.values()))

SYSTEM_PROMPT = (
    "You are a friendly AI assistant for university students. "
    "Use the calculator tool for maths. If the user asks about themselves or something "
    "they told you before (their name, degree, interests...), use the search_student_memory tool. "
    "Answer briefly and only use information from the conversation or the tools."
)


# ---------------- Agent ----------------
def run_agent(user_input, history, use_memory=True, max_steps=5):
    # working memory = system prompt + short-term memory + the new message
    messages = [SystemMessage(SYSTEM_PROMPT)] + history + [HumanMessage(user_input)]
    model = llm_with_tools if use_memory else llm

    for _ in range(max_steps):
        response = model.invoke(messages)
        messages.append(response)

        if not getattr(response, "tool_calls", None):
            return response.content

        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            if call["name"] in tools:
                result = tools[call["name"]].invoke(call["args"])
            else:
                result = f"Unknown tool: {call['name']}"
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Stopped: too many steps."


def main():
    use_memory = "--no-memory" not in sys.argv
    history = []                                   # short-term memory

    print("=" * 40)
    print("INTELLIGENT STUDENT AI AGENT")
    if use_memory:
        init_db()
        print("SHORT-TERM MEMORY")
        print("LONG-TERM SQLITE MEMORY")
        print("WORKING MEMORY")
    else:
        print("MEMORY OFF")
    print("=" * 40)
    print("Type 'memories' to see saved memories, 'exit' to quit.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue
        if user_input.lower() == "memories":
            saved = get_all_memories() if use_memory else []
            print("\n".join(f"- {m}" for m in saved) or "No memories saved.")
            continue

        if use_memory:
            extract_and_save_memories(user_input)

        answer = run_agent(user_input, history, use_memory)

        if use_memory:
            history.extend([HumanMessage(user_input), AIMessage(answer)])
            history = history[-SHORT_TERM_LIMIT:]
            print("[SHORT-TERM MEMORY] Conversation updated.")

        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
# Lab 06 - Building a Tool-Using AI Agent with Ollama

## Laboratory Session

**Lab 06:** Building a Tool-Using AI Agent with Ollama  
**Parts completed:** A (Calculator Agent + Multiple Tools), B (Memory), C (RAG Agent), D (Google Calendar)  
**Environment:** Local machine (Windows 11), Python 3.12 (`rag_env` from Lab 05), Ollama

This lab is built as Python scripts run from the terminal (not a Jupyter notebook), because the agents open desktop apps, take keyboard input and sign in to Google in the browser.

## Objective

To build AI agents that use a local LLM to decide **when and which tool to use**, and to extend them step by step with desktop tools, long-term memory, a RAG knowledge base and the Google Calendar API.

## Tools and Technologies

| Part | Tool |
|------|------|
| LLM | Llama 3.2 3B (via Ollama) |
| Agent framework | LangChain (`@tool`, `bind_tools`, tool calling) |
| Desktop control | pyautogui, pygetwindow, pyperclip |
| System information | psutil, platform |
| Long-term memory | SQLite |
| Knowledge base (Part C) | ChromaDB + Qwen3-Embedding from Lab 05 |
| Calendar (Part D) | Google Calendar API, OAuth 2.0 |

## Files

| File | Purpose |
|------|---------|
| `part_a_calculator_agent.py` | Part A - agent with a calculator tool that opens Windows Calculator |
| `part_a_multi_tool_agent.py` | Part A Exercise - agent with 6 tools |
| `part_b_memory_agent.py` | Part B - agent with short-term and long-term (SQLite) memory |
| `part_c_rag_agent.py` | Part C - agent with calculator, memory and RAG search tools |
| `part_d_calendar_agent.py` | Part D - agent that reads and creates Google Calendar events |

`credentials.json`, `token.json` and `student_memory.db` are not uploaded (listed in `.gitignore`) because they contain Google login details and personal data.

## How the Agent Works

All agents use the same **agent execution loop**:

```
User message
    -> LLM decides: answer directly OR call a tool
    -> if a tool is called: run the tool, give the result back to the LLM
    -> repeat (max 5 steps) until the LLM gives a final answer
```

Each tool is a Python function with the `@tool` decorator. Its docstring tells the LLM what the tool does, and `bind_tools()` registers the tools with Llama 3.2. The terminal prints `[TOOL SELECTED]`, `[TOOL ARGUMENTS]` and `[TOOL RESULT]` so the agent's decisions can be seen.

---

## Part A - Calculator Agent

### Setup

![Ollama models](screenshots/ollama_list.png)

![Installing libraries](screenshots/install.png)

### Implementation
Following the lab sheet steps:
1. Imported the libraries (LangChain, langchain-ollama, pyautogui, pygetwindow)
2. Initialised the LLM - `ChatOllama(model="llama3.2:3b", temperature=0)`
3. Created the `calculator` tool - opens `calc.exe`, types the expression with pyautogui and presses Enter
4. Registered the tool with `llm.bind_tools()`
5. Implemented the agent execution loop

The calculation is also done in Python so the result can be returned to the agent. A **safe evaluator** using Python's `ast` module is used instead of `eval()`, so only numbers and `+ - * / % **` are allowed (for example, `__import__('os')` is rejected).

### Result
The agent selected the calculator tool, Windows Calculator opened and showed **25 × 4 = 100**.

![Calculator agent](screenshots/part_a_calculator.png)

## Part A Exercise - Multiple Tools

Five tools were added to the calculator:

| Tool | What it does |
|------|--------------|
| `get_date_time` | Returns the current date and time |
| `open_notepad` | Opens Notepad and pastes the text (via clipboard, so any characters work) |
| `search_files` | Searches a folder and its sub-folders by extension or file name (max 20 results shown) |
| `create_file` | Creates a text file - **refuses to overwrite** an existing file |
| `get_system_info` | Returns OS, processor, CPU cores and RAM (psutil) |

Errors inside a tool are caught and returned to the agent, so the program does not crash.

### Test results

The lab sheet used `D:\MSC AI`; my own project folder was used instead.

| No. | User query | Tool selected | Result |
|-----|-----------|---------------|--------|
| 1 | Calculate 25 x 4 | calculator | Calculator opened, 100 ✅ |
| 2 | What is the date today? | get_date_time | Saturday, 28 November 2026 ✅ |
| 3 | Open Notepad and write Hello Students | open_notepad | Notepad opened with "Hello Students" ✅ |
| 4 | Find all PDF files in C:\Projects\Practical_Portfolio | search_files | Found 4 PDF files ✅ |
| 5 | Create a file called test.txt ... with Hello World | create_file | test.txt created ✅ |
| 5b | Same request again | create_file | Tool refused to overwrite ✅ - but the LLM said it was created ❌ |
| 6 | Show my computer specifications | get_system_info | Windows 11, 10 cores / 12 threads, 15.6 GB RAM ✅ |

![Query 1 - calculator](screenshots/exercise_1_calculator.png)

![Query 2 - date and time](screenshots/exercise_2_datetime.png)

![Query 3 - Notepad](screenshots/exercise_3_notepad.png)

![Query 4 - file search](screenshots/exercise_4_search.png)

![Query 5 - create file](screenshots/exercise_5_create_file.png)

![Query 5b - overwrite blocked](screenshots/exercise_5_no_overwrite.png)

![Query 6 - system information](screenshots/exercise_6_sysinfo.png)

---

## Part B - Agent with Memory (SQLite)

### Memory types

| Memory | What it stores | Implementation |
|--------|----------------|----------------|
| Short-term | The last 10 messages of the current conversation | Python list (`history`) |
| Long-term | Facts about the user, kept after the program closes | SQLite table `memories` |
| Working | What the LLM sees for one request | System prompt + short-term memory + new message |

After every message, the LLM is asked to extract personal facts (name, degree, interests...). New facts are saved in SQLite (`INSERT OR IGNORE`, so duplicates are skipped). The agent has two tools: `calculator` and `search_student_memory`.

### Without memory vs with memory

Running with `--no-memory` reproduces the lab sheet example - the agent forgets the name immediately.

![Without memory](screenshots/part_b_without_memory.png)

With memory, the facts are saved and the agent chooses the right tool for each request:

![With memory - saving facts](screenshots/part_b_with_memory_1.png)

### Problems found and how they were fixed

| Problem | Cause | Fix |
|---------|-------|-----|
| A question ("What is my name?") was saved as a junk fact: *"User does not have a name mentioned"* | The 3B model did not follow the instruction to answer NONE | Filter that removes "facts" containing phrases like *does not* / *not mentioned* |
| "What do you know about my interests?" found nothing, although "User is **interested** in AI" was saved | Exact keyword search - *interests* ≠ *interested* | Compare word stems (first 5 letters), and give the LLM all memories if nothing matches |
| "I want to learn more about transformers. What does...?" saved nothing | My first fix skipped every message ending with "?" | Split the message into sentences and only skip the question sentences |
| Statements were still sometimes not saved | The model did not use the expected `- User ...` format | **Few-shot prompting** (examples in the prompt) and accepting `-`, `*`, `•` or `1.` bullets |

![Junk memory saved](screenshots/part_b_memory_bug.png)

![Search limitation](screenshots/part_b_search_limitation.png)

### Long-term memory after restarting

After the fixes, the database only contained real facts, and the agent still remembered them after the program was restarted.

![Saved memories](screenshots/part_b_memories_list.png)

![Long-term memory after restart](screenshots/part_b_long_term_memory.png)

---

## Part C - RAG Powered AI Agent

The agent has three tools: **calculator**, **search_student_memory** (Part B) and a new **search_university_knowledge** tool.

Following the lab sheet hint, the RAG tool **reuses the Lab 05 pipeline**: it imports `config.py` and `ingest.py` from `Lab-05-RAG-Pipeline` and connects to the same ChromaDB database (118 chunks - the "Attention Is All You Need" paper, the PUSL3205 assessment brief and Lab Sheet 4). Nothing had to be ingested again.

### Test results

| Question | Tool selected | Answer |
|----------|---------------|--------|
| How many attention heads does the Transformer use? | search_university_knowledge | Found page 5 of the paper (multi-head attention) |
| What is the minimum number of Q&A pairs for the fine-tuning lab? | search_university_knowledge | **30**, from Lab sheet 4 ✅ |
| What is 120 divided by 8? | calculator | 15 ✅ |
| What is my name? | search_student_memory | Vihangi ✅ (saved in Part B) |
| I want to learn more about transformers. What does the Transformer replace? | memory saved + search_university_knowledge | Saved the interest, and answered "recurrent layers ... with multi-headed self-attention" ✅ |

![RAG - attention heads](screenshots/part_c_rag_1.png)

![RAG - Lab Sheet 4](screenshots/part_c_rag_2.png)

![Calculator](screenshots/part_c_calculator.png)

![Memory](screenshots/part_c_memory.png)

![Memory and RAG together](screenshots/part_c_memory_and_rag.png)

---

## Part D - Google Calendar Agent

### Google Cloud setup
1. Created a Google Cloud project (`LLM-Lab6-Calendar`)
2. Enabled the **Google Calendar API**
3. Configured the OAuth consent screen (External) and added my account as a **test user**
4. Created an **OAuth client (Desktop app)** and downloaded `credentials.json`
5. On the first run the browser opens to sign in; the login is saved in `token.json`

![OAuth client](screenshots/part_d_oauth_client.png)

![Sign-in completed](screenshots/part_d_auth_completed.png)

### Tools
| Tool | What it does |
|------|--------------|
| `get_date_time` | Current date and time |
| `get_today_schedule` | Lists today's events from Google Calendar |
| `create_calendar_event` | Creates an event - **asks the user to approve first** |

The current date is added to the system prompt so the agent can turn "tomorrow at 3 PM" into `2026-11-30 15:00`.

### Security
- The OAuth scope is only `calendar.events` (read and create events), not full calendar access.
- **Human approval** is required before any event is created.
- `credentials.json` and `token.json` are excluded from GitHub with `.gitignore`.

### Results

**Today's schedule** - the agent read the event I added in Google Calendar.

![Today's schedule](screenshots/part_d_today_schedule.png)

**Creating an event** - "Create an event called Study group tomorrow at 3 PM for 2 hours" → approved → created on Monday 30 November, 3-5 PM.

![Create event](screenshots/part_d_create_event.png)

![Event in Google Calendar](screenshots/part_d_google_calendar.png)

**Rejecting an event** - I answered `n`. The tool did **not** create the event, but the LLM still replied that it had been created, even though the system prompt says to only report what the tool result says.

![Rejected event - LLM misreported](screenshots/part_d_rejected.png)

The approval step still protected my real calendar, because the event was not created. But a user who only reads the agent's final reply would wrongly think the meeting exists. A future improvement would be to show the tool's own message directly for actions like this, instead of the LLM's summary.

---

## Observations

- **Tool selection worked well.** Llama 3.2 3B chose the correct tool for almost every request, including choosing between 3-6 tools, and answered normally when no tool was needed.
- **Tools give the LLM information it does not have** - for example today's date, my computer's specifications and my calendar events.
- **The LLM sometimes misreports tool results.** In Part A it said test.txt was created when the tool had refused, and in Part D it said an event was created after I rejected it. The safety checks in the code still protected the files and the calendar, so **important rules should be enforced in code, not only in the prompt**.
- **Small models use tools when not needed** - e.g. searching memory when I was only introducing myself - and sometimes offered things they cannot do (saving the Notepad file).
- **Memory needs filtering.** The LLM saved useless "facts", and simple keyword search missed different word forms. Each fix improved the agent, and few-shot examples made the 3B model much more reliable.
- **Long-term memory works across sessions and agents** - the Part C and Part D agents could use facts saved in Part B.
- **RAG + agent:** the agent rewrote my question into a shorter search query, which found the Lab Sheet 4 answer that basic RAG in Lab 05 first missed. Equations and tables from the PDF still came out messy.
- **Speed:** every request needs one or more LLM calls on the laptop CPU, so answers took around 5-60 seconds.

## Learning Outcomes

- Understood how an AI agent works: the LLM chooses tools, the code runs them and the results go back to the LLM.
- Built tools with LangChain's `@tool` decorator and connected them to a local LLM with tool calling.
- Implemented short-term, long-term (SQLite) and working memory, and learned why memory must be filtered.
- Combined an agent with a RAG knowledge base by reusing the Lab 05 pipeline.
- Used OAuth 2.0 and the Google Calendar API, and added human approval for actions that change real data.
- Learned that prompts alone cannot guarantee safe behaviour from small models - important checks must be in the code.

## References

- LangChain documentation - Tool calling: https://docs.langchain.com
- Ollama: https://ollama.com
- Meta (2024) *Llama 3.2*. Available at: https://ollama.com/library/llama3.2
- Google (2025) *Google Calendar API - Python quickstart*. Available at: https://developers.google.com/workspace/calendar/api/quickstart/python
- PyAutoGUI documentation: https://pyautogui.readthedocs.io
- Python `sqlite3` documentation: https://docs.python.org/3/library/sqlite3.html
- Yao, S. et al. (2023) 'ReAct: Synergizing Reasoning and Acting in Language Models', *ICLR 2023*.

import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil
import pyautogui
import pygetwindow as gw
import pyperclip
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from part_a_calculator_agent import calculator   # reuse the tool from Part A

llm = ChatOllama(model="llama3.2:3b", temperature=0)


@tool
def get_date_time() -> str:
    """Get the current date and time."""
    now = datetime.now()
    return now.strftime("Today is %A, %d %B %Y and the time is %I:%M %p")


@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text in it."""
    subprocess.Popen("notepad.exe")
    time.sleep(2)  # wait for Notepad to open

    windows = gw.getWindowsWithTitle("Notepad")
    if windows:
        try:
            windows[0].activate()
        except Exception:
            pass
        time.sleep(0.5)

    pyperclip.copy(text)              # paste instead of typing so any characters work
    pyautogui.hotkey("ctrl", "v")
    return f"Opened Notepad and wrote: {text}"


@tool
def search_files(directory: str, pattern: str) -> str:
    """Search for files in a directory (and its sub-folders).
    pattern can be an extension like '.pdf' or part of a file name like 'report'."""
    folder = Path(directory)
    if not folder.is_dir():
        return f"The folder '{directory}' does not exist."

    if pattern.startswith("."):          # '.pdf' -> '*.pdf'
        pattern = "*" + pattern
    elif "*" not in pattern:             # 'report' -> '*report*'
        pattern = f"*{pattern}*"

    matches = [str(p) for p in folder.rglob(pattern) if p.is_file()]
    if not matches:
        return f"No files matching '{pattern}' found in {directory}."

    shown = matches[:20]
    result = f"Found {len(matches)} file(s):\n" + "\n".join(shown)
    if len(matches) > 20:
        result += f"\n... and {len(matches) - 20} more"
    return result


@tool
def create_file(file_path: str, content: str) -> str:
    """Create a new text file at file_path with the given content."""
    path = Path(file_path)
    if path.exists():
        return f"The file {file_path} already exists, so it was not changed."
    if not path.parent.is_dir():
        return f"The folder '{path.parent}' does not exist."

    path.write_text(content, encoding="utf-8")
    return f"Created {file_path} with the content: {content}"


@tool
def get_system_info() -> str:
    """Get the computer's operating system, processor and memory (RAM) information."""
    memory = psutil.virtual_memory()
    return (
        f"Operating system: {platform.system()} {platform.release()} ({platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical\n"
        f"Memory: {memory.total / 1024**3:.1f} GB total, {memory.available / 1024**3:.1f} GB available"
    )


tools = {t.name: t for t in [calculator, get_date_time, open_notepad,
                             search_files, create_file, get_system_info]}
llm_with_tools = llm.bind_tools(list(tools.values()))

SYSTEM_PROMPT = ("You are a helpful desktop assistant on a Windows computer. "
                 "Use the available tools when they are needed to answer the user. "
                 "Use the calculator for maths, get_date_time for the date or time, "
                 "open_notepad to write text in Notepad, search_files to find files, "
                 "create_file to make a new text file and get_system_info for computer "
                 "specifications. After using a tool, give a short answer based on its result.")


def run_agent(user_input, max_steps=5):
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(user_input)]

    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            if call["name"] in tools:
                try:
                    result = tools[call["name"]].invoke(call["args"])
                except Exception as error:
                    result = f"Tool error: {error}"
            else:
                result = f"Unknown tool: {call['name']}"
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Stopped: too many steps."


if __name__ == "__main__":
    print("Multi-Tool Agent (type 'exit' to quit)")
    print("Tools:", ", ".join(tools))
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input:
            print("Agent:", run_agent(user_input))
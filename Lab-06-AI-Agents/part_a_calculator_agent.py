import ast
import operator
import subprocess
import time

import pyautogui
import pygetwindow as gw
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# 4. Initialize LLM
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# safe maths (instead of eval, which could run any Python code)
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expression):
    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("Only numbers and + - * / % ** are allowed")
    return evaluate(ast.parse(expression, mode="eval").body)


def open_calculator_and_type(expression):
    subprocess.Popen("calc.exe")
    time.sleep(2)  # wait for the Calculator window to open

    windows = gw.getWindowsWithTitle("Calculator")
    if windows:
        try:
            windows[0].activate()
        except Exception:
            pass  # pygetwindow sometimes raises an error even when it works
        time.sleep(0.5)

    pyautogui.press("esc")                       # clear the calculator
    pyautogui.write(expression, interval=0.1)    # type the calculation
    pyautogui.press("enter")


# 5. Create tool for calculator
@tool
def calculator(expression: str) -> str:
    """Calculate a maths expression such as '25*4' or '(10+5)/3'.
    Opens Windows Calculator, types the calculation and returns the result."""
    expression = expression.replace("×", "*").replace("x", "*").replace("÷", "/").replace(" ", "")
    try:
        result = safe_eval(expression)
    except Exception as error:
        return f"Could not calculate '{expression}': {error}"

    open_calculator_and_type(expression)
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


# 6. Register tool with LLM
tools = {"calculator": calculator}
llm_with_tools = llm.bind_tools(list(tools.values()))

SYSTEM_PROMPT = ("You are a helpful assistant. When the user asks for a calculation, "
                 "always use the calculator tool. Otherwise answer normally.")


# 7. Implement the agent execution loop
def run_agent(user_input, max_steps=5):
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(user_input)]

    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:          # no tool needed -> final answer
            return response.content

        for call in response.tool_calls:     # run every tool the LLM asked for
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            result = tools[call["name"]].invoke(call["args"])
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Stopped: too many steps."


# 8. Run and test
if __name__ == "__main__":
    print("Calculator Agent (type 'exit' to quit)")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input:
            print("Agent:", run_agent(user_input))
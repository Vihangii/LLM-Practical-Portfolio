"""
Part D - Calendar Agent (Google Calendar API)

Tools:
  - get_date_time          : current date and time (so the agent understands "today", "tomorrow")
  - get_today_schedule     : lists today's events from Google Calendar
  - create_calendar_event  : creates a new event (asks the user to approve first)

Needs credentials.json from Google Cloud in this folder.
The first run opens the browser to sign in with Google; the login is then saved in token.json.

Run:  python part_d_calendar_agent.py
"""

import os
from datetime import datetime, timedelta

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]   # read and create events only
CREDENTIALS_FILE = "credentials.json"
TOKEN_FILE = "token.json"
SHORT_TERM_LIMIT = 10

llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ---------------- Google authentication (OAuth) ----------------
def get_calendar_service():
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)      # opens the browser to sign in
        with open(TOKEN_FILE, "w") as token:
            token.write(creds.to_json())

    return build("calendar", "v3", credentials=creds)


service = get_calendar_service()


def parse_datetime(text):
    """Accepts '2026-11-29 15:00' or '2026-11-29T15:00' and returns a local datetime."""
    return datetime.fromisoformat(text.strip().replace(" ", "T")).astimezone()


# ---------------- Tools ----------------
@tool
def get_date_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("Today is %A, %Y-%m-%d and the time is %H:%M")


@tool
def get_today_schedule() -> str:
    """Get all events in the user's Google Calendar for today."""
    now = datetime.now().astimezone()
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end_of_day = start_of_day + timedelta(days=1)

    result = service.events().list(
        calendarId="primary",
        timeMin=start_of_day.isoformat(),
        timeMax=end_of_day.isoformat(),
        singleEvents=True,
        orderBy="startTime",
    ).execute()
    events = result.get("items", [])

    if not events:
        return "You have no events today."

    lines = []
    for event in events:
        start = event["start"].get("dateTime", event["start"].get("date"))
        if "T" in start:
            start = datetime.fromisoformat(start).strftime("%H:%M")
        else:
            start = "All day"
        lines.append(f"- {start}: {event.get('summary', '(no title)')}")
    return "Today's events:\n" + "\n".join(lines)


@tool
def create_calendar_event(title: str, start_time: str, duration_minutes: int = 60,
                          description: str = "") -> str:
    """Create a new event in Google Calendar.
    start_time must be in the format 'YYYY-MM-DD HH:MM' (24-hour clock).
    duration_minutes is how long the event lasts (default 60)."""
    try:
        start = parse_datetime(start_time)
    except ValueError:
        return "Invalid start_time. Use the format 'YYYY-MM-DD HH:MM'."
    end = start + timedelta(minutes=int(duration_minutes))

    # ask the user to approve before changing their calendar
    print(f"\n[APPROVAL NEEDED] Create '{title}' on {start:%A %Y-%m-%d} "
          f"from {start:%H:%M} to {end:%H:%M}?")
    if input("Approve? (y/n): ").strip().lower() != "y":
        return "The user did not approve, so the event was NOT created."

    event = {
        "summary": title,
        "description": description,
        "start": {"dateTime": start.isoformat()},
        "end": {"dateTime": end.isoformat()},
    }
    created = service.events().insert(calendarId="primary", body=event).execute()
    return (f"Event created: '{title}' on {start:%Y-%m-%d} from {start:%H:%M} to {end:%H:%M}. "
            f"Link: {created.get('htmlLink')}")


tools = {t.name: t for t in [get_date_time, get_today_schedule, create_calendar_event]}
llm_with_tools = llm.bind_tools(list(tools.values()))


def system_prompt():
    today = datetime.now().strftime("%A, %Y-%m-%d, %H:%M")
    return ("You are a helpful university assistant that manages the user's Google Calendar. "
            f"The current date and time is {today}. "
            "Use get_today_schedule to check today's events and create_calendar_event to add "
            "new events. Convert words like 'tomorrow' or '3 PM' into the format "
            "'YYYY-MM-DD HH:MM' before calling create_calendar_event. "
            "Only say an event was created if the tool result says so.")


# ---------------- Agent ----------------
def run_agent(user_input, history, max_steps=5):
    messages = [SystemMessage(system_prompt())] + history + [HumanMessage(user_input)]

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


def main():
    history = []
    print("=" * 40)
    print("GOOGLE CALENDAR AI AGENT")
    print("TOOLS: date/time, today's schedule, create event")
    print("=" * 40)
    print("Type 'exit' to quit.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        answer = run_agent(user_input, history)
        history.extend([HumanMessage(user_input), AIMessage(answer)])
        history = history[-SHORT_TERM_LIMIT:]
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
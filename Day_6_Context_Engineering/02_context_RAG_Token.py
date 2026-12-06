"""
Day 6 - Context Engineering: Vacation Planner Agent
====================================================

An AI agent that shows every part of context engineering:

  * Context window      -> instructions + history + tool results sent each turn
  * Memory management   -> short-term (chat thread) + long-term (scratchpad file)
  * Tool usage          -> the agent calls read_scratchpad / update_scratchpad itself
  * Context optimization-> old messages are summarized by a history reducer
  * Token tracking      -> tokens per turn, reduction impact and a final summary
  * Sessions            -> every run is a numbered session, saved to sessions_log.json

Run:   python 01_contextPackage.py
Chat commands:  /memory   /tokens   /sessions   /help   quit
"""

# ===== Step 1: Import necessary packages =====
import json
import os
import asyncio
import uuid
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv

from semantic_kernel.agents import ChatCompletionAgent, ChatHistoryAgentThread
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
from semantic_kernel.connectors.ai.completion_usage import CompletionUsage
from semantic_kernel.contents import (
    ChatHistorySummarizationReducer,
    ChatMessageContent,
    FunctionCallContent,
)
from semantic_kernel.functions import kernel_function

BASE_DIR = Path(__file__).parent          # Day_6_Context_Engineering folder
os.system("")                             # enables colours in the Windows terminal


# ===== Step 2: Display helpers (coloured terminal output) =====
class C:
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    PURPLE = "\033[95m"
    CYAN = "\033[96m"
    RED = "\033[91m"
    GREY = "\033[90m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


ROLE_STYLE = {
    "User": (C.BLUE, "🧑"),
    "Agent": (C.GREEN, "🤖"),
    "Tool": (C.YELLOW, "🔧"),
    "System": (C.PURPLE, "⚙️ "),
    "Error": (C.RED, "❌"),
}


def display_message(role: str, content: str, label: str = ""):
    """Print one message with a colour and icon for its role"""
    color, icon = ROLE_STYLE.get(role, ("", "•"))
    tag = f" {C.GREY}{label}{C.RESET}" if label else ""
    print(f"{color}{C.BOLD}{icon} {role}{C.RESET}{tag}: {content}\n")


def banner(title: str, color: str = C.CYAN):
    line = "═" * 64
    print(f"\n{color}{line}\n  {title}\n{line}{C.RESET}")


# ===== Step 3: Environment configuration =====
load_dotenv()  # loads PYTHON_TRAINING/.env

MODEL_ID = os.getenv("OPENAI_CHAT_MODEL_ID", "gpt-4o-mini")
chat_service = OpenAIChatCompletion(
    ai_model_id=MODEL_ID,
    api_key=os.getenv("OPENAI_API_KEY"),
)
print(f"✅ OpenAI service configured (model: {MODEL_ID})")


# ===== Step 4: Scratchpad plugin (long-term memory) =====
class ScratchpadPlugin:
    """Plugin for managing agent scratchpad - a persistent memory for user preferences and completed tasks"""

    def __init__(self, filepath: str = "agent_scratchpad.md"):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            self.filepath.write_text(
                "# Agent Scratchpad\n\n## User Preferences\n\n## Completed Tasks\n\n",
                encoding="utf-8",
            )

    @kernel_function(
        description="Read the current agent scratchpad to get user's travel preferences and completed tasks"
    )
    def read_scratchpad(self) -> Annotated[str, "The contents of the agent scratchpad"]:
        """Read the current scratchpad contents"""
        return self.filepath.read_text(encoding="utf-8")

    @kernel_function(
        description="Update the agent scratchpad with new user's travel preference or completed tasks"
    )
    def update_scratchpad(
        self,
        category: Annotated[str, "Category to update: 'preferences' or 'tasks'"],
        content: Annotated[str, "The new content to add"],
    ) -> Annotated[str, "Confirmation of the update"]:
        """Update the scratchpad with new information"""
        current_content = self.read_scratchpad()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

        if category.lower() in ("preferences", "preference"):
            heading = "## User Preferences"
        elif category.lower() in ("tasks", "task"):
            heading = "## Completed Tasks"
        else:
            return f"❌ Unknown category '{category}'. Use 'preferences' or 'tasks'."

        # Find the section heading and add the new item just below it (newest first)
        lines = current_content.split("\n")
        for i, line in enumerate(lines):
            if heading in line:
                lines.insert(i + 1, f"- [{timestamp}] {content}")
                break
        current_content = "\n".join(lines)

        self.filepath.write_text(current_content, encoding="utf-8")
        return f"✅ Scratchpad updated with {category}: {content}"

    def count_items(self) -> tuple[int, int]:
        """(number of preferences, number of tasks) - used for the session header"""
        prefs = tasks = 0
        section = None
        for line in self.read_scratchpad().split("\n"):
            if line.startswith("## User Preferences"):
                section = "prefs"
            elif line.startswith("## Completed Tasks"):
                section = "tasks"
            elif line.startswith("- "):
                prefs += section == "prefs"
                tasks += section == "tasks"
        return prefs, tasks


scratchpad_plugin = ScratchpadPlugin(BASE_DIR / "vacation_agent_scratchpad.md")
print("✅ Scratchpad plugin created")


# ===== Step 5: Create the agent =====
agent = ChatCompletionAgent(
    service=chat_service,
    name="VacationPlannerAgent",
    instructions="""
You are a helpful vacation planning assistant. Your job is to help users plan their perfect vacation.

CRITICAL SCRATCHPAD RULES - YOU MUST FOLLOW THESE:
1. FIRST ACTION: When starting ANY conversation, immediately call read_scratchpad() to check existing preferences.
2. AFTER LEARNING PREFERENCES: When the user mentions ANY preference (destinations, activities, budget, dates, food, travel style),
   immediately call update_scratchpad() with category 'preferences'.
3. AFTER COMPLETING TASKS: When you finish creating an itinerary or completing any task,
   immediately call update_scratchpad() with category 'tasks'.
4. BEFORE NEW ITINERARY: Always call read_scratchpad() before creating any itinerary.

EXAMPLES OF WHEN TO UPDATE SCRATCHPAD:
- User says "I love beaches" → update_scratchpad('preferences', 'Loves beach destinations')
- User says "budget is $3000" → update_scratchpad('preferences', 'Budget: $3000 per person for a week')
- You create an itinerary → update_scratchpad('tasks', 'Created Bali itinerary for beach vacation')

PLANNING PROCESS:
1. Read the scratchpad to recall the user's preferences and past trips.
2. Ask short clarifying questions if key details are missing (destination, dates, budget, number of travellers).
3. Suggest destinations that match the saved preferences and avoid repeating past trips.
4. Create a clear day-by-day itinerary with activities, food suggestions and rough costs.
5. Save the completed itinerary as a task in the scratchpad.

Keep responses friendly, clear and concise.
""",
    plugins=[scratchpad_plugin],
)
print("✅ Vacation planner agent created")


# ===== Step 6: Chat history reducer (context optimization) =====
REDUCER_TARGET_COUNT = 5   # Messages to keep after reduction
REDUCER_THRESHOLD = 15     # Extra messages allowed before reducing (reduces when > 5 + 15 = 20)
# Quick test: set both to 2 so a reduction happens after a few messages

history_reducer = ChatHistorySummarizationReducer(
    service=chat_service,               # the same AI writes the summary
    target_count=REDUCER_TARGET_COUNT,
    threshold_count=REDUCER_THRESHOLD,
)
print(f"✅ History reducer created (keeps {REDUCER_TARGET_COUNT} messages, "
      f"reduces when more than {REDUCER_TARGET_COUNT + REDUCER_THRESHOLD})")


# ===== Step 7: Token tracking =====
# Estimated prices in USD per 1 million tokens. Check current prices at
# https://openai.com/api/pricing and update these if they change.
PRICE_PER_1M_INPUT = 0.15
PRICE_PER_1M_OUTPUT = 0.60


class TokenTracker:
    def __init__(self):
        self.history = []                     # one entry per turn
        self.total_usage = CompletionUsage()  # running total of all tokens
        self.reduction_events = []            # turn numbers where history was summarized

    def add_usage(self, usage: CompletionUsage, message_num: int, thread_length: int = None):
        """Record the tokens used by one turn"""
        if usage:
            self.total_usage += usage
            prompt = usage.prompt_tokens or 0
            completion = usage.completion_tokens or 0
            self.history.append({
                "message_num": message_num,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
                "cumulative_tokens": self.total_tokens,
                "thread_length": thread_length,
            })

    def mark_reduction(self, message_num: int):
        """Remember that the history was summarized at this turn"""
        self.reduction_events.append(message_num)

    @property
    def total_tokens(self) -> int:
        return (self.total_usage.prompt_tokens or 0) + (self.total_usage.completion_tokens or 0)

    @property
    def estimated_cost(self) -> float:
        return ((self.total_usage.prompt_tokens or 0) * PRICE_PER_1M_INPUT
                + (self.total_usage.completion_tokens or 0) * PRICE_PER_1M_OUTPUT) / 1_000_000

    def reduction_impact(self):
        """Tokens at the first reduction vs the turn after it -> (before, after, saved, percent)"""
        if not self.reduction_events:
            return None
        first = self.reduction_events[0]
        before = next((h["prompt_tokens"] for h in self.history if h["message_num"] == first), None)
        after = next((h["prompt_tokens"] for h in self.history if h["message_num"] == first + 1), None)
        if not before or after is None:
            return None
        saved = before - after
        return first, before, after, saved, saved / before * 100

    def display_summary(self):
        """Print the token summary and chart in the terminal"""
        banner("📊 TOKEN USAGE SUMMARY", C.CYAN)
        if not self.history:
            print("No token usage recorded yet.\n")
            return

        print(f"{C.GREEN}Prompt tokens per turn (size of context sent to the model){C.RESET}\n")
        max_prompt = max(h["prompt_tokens"] for h in self.history) or 1
        for h in self.history:
            bar = "█" * max(1, int(h["prompt_tokens"] / max_prompt * 40))
            mark = f"  {C.RED}← REDUCTION!{C.RESET}" if h["message_num"] in self.reduction_events else ""
            print(f"  Turn {h['message_num']:>2} {C.CYAN}{bar:<40}{C.RESET} "
                  f"{h['prompt_tokens']:>6,} | history: {h['thread_length']:>2} msgs{mark}")

        impact = self.reduction_impact()
        if impact:
            first, before, after, saved, pct = impact
            print(f"\n{C.GREEN}Reduction impact{C.RESET}")
            print(f"  Before reduction (turn {first}):     {before:,} tokens")
            print(f"  After reduction  (turn {first + 1}):     {after:,} tokens")
            print(f"  {C.YELLOW}Tokens saved: {saved:,} ({pct:.1f}%){C.RESET}")

        turns = len(self.history)
        print(f"\n{C.GREEN}Totals{C.RESET}")
        print(f"  Turns tracked:             {turns}")
        print(f"  Total prompt tokens:       {self.total_usage.prompt_tokens or 0:,}")
        print(f"  Total completion tokens:   {self.total_usage.completion_tokens or 0:,}")
        print(f"  Grand total tokens:        {self.total_tokens:,}")
        print(f"  Average tokens per turn:   {self.total_tokens // turns:,}")
        print(f"  Reductions happened at:    {self.reduction_events or 'none'}")
        print(f"  Estimated cost ({MODEL_ID}): ${self.estimated_cost:.5f}\n")

    def save_html_chart(self, session_label: str) -> Path | None:
        """Save the same chart as an HTML page (the notebook's display(HTML(...)) version)"""
        if not self.history:
            return None
        max_prompt = max(h["prompt_tokens"] for h in self.history) or 1
        rows = ""
        for h in self.history:
            bar = "█" * max(1, int(h["prompt_tokens"] / max_prompt * 50))
            mark = (" <span style='color:#ff6b6b'>← REDUCTION!</span>"
                    if h["message_num"] in self.reduction_events else "")
            rows += (f"<span style='color:#aaa'>Turn {h['message_num']:2d}:</span> "
                     f"<span style='color:#4fc3f7'>{bar}</span> {h['prompt_tokens']} tokens{mark}\n")
        impact = self.reduction_impact()
        impact_html = ""
        if impact:
            first, before, after, saved, pct = impact
            impact_html = (f"\n<span style='color:#81c784'>Reduction Impact</span>\n"
                           f"Before (turn {first}): {before} tokens\nAfter (turn {first + 1}): {after} tokens\n"
                           f"<span style='color:#ffd54f'>Tokens saved: {saved} ({pct:.1f}%)</span>\n")
        html = (
            "<html><body style='background:#1e1e1e'>"
            "<div style='font-family:monospace;background:#2d2d2d;color:#f0f0f0;padding:15px;border-radius:8px'>"
            f"<h4 style='color:#4fc3f7;margin-top:0'>📊 Token Usage Analysis - {session_label}</h4>"
            "<pre style='color:#f0f0f0;margin:0'>"
            "<span style='color:#81c784'>Prompt Tokens per Turn (shows conversation context size)</span>\n\n"
            f"{rows}{impact_html}"
            "\n<span style='color:#81c784'>Totals</span>\n"
            f"Total prompt tokens:     {self.total_usage.prompt_tokens or 0:,}\n"
            f"Total completion tokens: {self.total_usage.completion_tokens or 0:,}\n"
            f"Grand total tokens:      {self.total_tokens:,}\n"
            f"Estimated cost:          ${self.estimated_cost:.5f}\n"
            "</pre></div></body></html>"
        )
        report = BASE_DIR / "token_report.html"
        report.write_text(html, encoding="utf-8")
        return report


# ===== Step 8: Session manager (every run = one numbered session) =====
class SessionManager:
    """Keeps a log of all sessions in sessions_log.json"""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.past_sessions = self._load()
        self.session_number = len(self.past_sessions) + 1
        self.session_id = f"S{self.session_number:03d}-{uuid.uuid4().hex[:6]}"
        self.start_time = datetime.now()
        self.turns = []

    def _load(self) -> list:
        if self.log_path.exists():
            try:
                return json.loads(self.log_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return []
        return []

    @property
    def label(self) -> str:
        return f"Session #{self.session_number} ({self.session_id})"

    def turn_label(self, turn: int) -> str:
        return f"[Session #{self.session_number} | Turn {turn} | {datetime.now():%H:%M:%S}]"

    def add_turn(self, turn: int, user: str, agent_reply: str, tools: list, usage):
        self.turns.append({
            "turn": turn,
            "time": datetime.now().isoformat(timespec="seconds"),
            "user": user,
            "agent": agent_reply,
            "tools_called": tools,
            "prompt_tokens": (usage.prompt_tokens or 0) if usage else 0,
            "completion_tokens": (usage.completion_tokens or 0) if usage else 0,
        })

    def end(self, tracker: TokenTracker, scratchpad_ops: int) -> dict:
        end_time = datetime.now()
        record = {
            "session_number": self.session_number,
            "session_id": self.session_id,
            "start_time": self.start_time.isoformat(timespec="seconds"),
            "end_time": end_time.isoformat(timespec="seconds"),
            "duration_seconds": int((end_time - self.start_time).total_seconds()),
            "model": MODEL_ID,
            "turns": len(self.turns),
            "scratchpad_operations": scratchpad_ops,
            "reductions": tracker.reduction_events,
            "prompt_tokens": tracker.total_usage.prompt_tokens or 0,
            "completion_tokens": tracker.total_usage.completion_tokens or 0,
            "total_tokens": tracker.total_tokens,
            "estimated_cost_usd": round(tracker.estimated_cost, 6),
            "conversation": self.turns,
        }
        self.past_sessions.append(record)
        self.log_path.write_text(json.dumps(self.past_sessions, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
        return record

    def show_past_sessions(self):
        banner("🗂️  PAST SESSIONS", C.PURPLE)
        if not self.past_sessions:
            print("No previous sessions yet.\n")
            return
        print(f"  {'#':>3}  {'Session ID':<12} {'Started':<20} {'Turns':>5} {'Tokens':>8}")
        for s in self.past_sessions[-10:]:
            print(f"  {s['session_number']:>3}  {s['session_id']:<12} "
                  f"{s['start_time'].replace('T', ' '):<20} {s['turns']:>5} {s['total_tokens']:>8,}")
        print()


def format_duration(seconds: int) -> str:
    minutes, secs = divmod(seconds, 60)
    return f"{minutes}m {secs}s" if minutes else f"{secs}s"


# ===== Step 9: Run one agent turn (tools + tokens) =====
async def run_turn(user_input: str, thread: ChatHistoryAgentThread):
    """Send one message to the agent. Returns (reply, tools_called, usage, thread)."""
    full_response = ""
    function_calls = []           # tools the agent called during this turn
    turn_usage = CompletionUsage()

    # Runs for each in-between message: tool calls made by the model, and tool results
    async def handle_intermediate(message: ChatMessageContent):
        nonlocal turn_usage
        for item in message.items:
            if isinstance(item, FunctionCallContent):
                function_calls.append(item.function_name)
        usage = (message.metadata or {}).get("usage")
        if usage:                 # the model call that decided to use a tool also costs tokens
            turn_usage += usage

    async for response in agent.invoke(
        messages=user_input,
        thread=thread,
        on_intermediate_message=handle_intermediate,
    ):
        full_response += str(response.content)
        thread = response.thread
        usage = (response.message.metadata or {}).get("usage")
        if usage:
            turn_usage += usage

    has_usage = (turn_usage.prompt_tokens or 0) + (turn_usage.completion_tokens or 0) > 0
    return full_response, function_calls, (turn_usage if has_usage else None), thread


def print_help():
    display_message("System", "Commands: /memory = show scratchpad | /tokens = token summary so far | "
                              "/sessions = past sessions | /help | quit")


# ===== Step 10: Main chat session =====
async def main():
    session = SessionManager(BASE_DIR / "sessions_log.json")
    token_tracker = TokenTracker()
    thread = ChatHistoryAgentThread(chat_history=history_reducer)
    turn = 0
    scratchpad_operations = 0
    all_tools_called = []

    # ---- Session header ----
    prefs, tasks = scratchpad_plugin.count_items()
    banner(f"🚀 VACATION PLANNER - {session.label}")
    print(f"  Started:          {session.start_time:%Y-%m-%d %H:%M:%S}")
    print(f"  Model:            {MODEL_ID}")
    print(f"  Previous sessions:{len(session.past_sessions):>3}")
    print(f"  Memory loaded:    {prefs} preferences, {tasks} completed tasks")
    print(f"  History reducer:  keeps {REDUCER_TARGET_COUNT}, reduces above "
          f"{REDUCER_TARGET_COUNT + REDUCER_THRESHOLD} messages\n")
    print_help()

    while True:
        try:
            user_input = input(f"{C.BLUE}{C.BOLD}You: {C.RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        # ---- Commands ----
        command = user_input.lower()
        if command in ("quit", "exit", "/quit"):
            break
        if not user_input:
            continue
        if command == "/memory":
            display_message("System", "Current scratchpad:\n\n" + scratchpad_plugin.read_scratchpad())
            continue
        if command == "/tokens":
            token_tracker.display_summary()
            continue
        if command == "/sessions":
            session.show_past_sessions()
            continue
        if command == "/help":
            print_help()
            continue

        # ---- Normal message: send to the agent ----
        turn += 1
        print()
        display_message("User", user_input, session.turn_label(turn))

        try:
            reply, tools, usage, thread = await run_turn(user_input, thread)
        except Exception as exc:  # e.g. wrong API key, no credit, no internet
            display_message("Error", f"{type(exc).__name__}: {exc}")
            turn -= 1
            continue

        if tools:
            scratchpad_operations += sum(1 for t in tools if "scratchpad" in t)
            all_tools_called.extend(tools)
            display_message("Tool", "Called → " + ", ".join(tools))

        display_message("Agent", reply)

        # ---- Tokens for this turn ----
        token_tracker.add_usage(usage, turn, len(history_reducer.messages))
        if usage:
            print(f"   {C.GREY}🔢 Tokens: {usage.prompt_tokens or 0:,} prompt + "
                  f"{usage.completion_tokens or 0:,} reply = "
                  f"{(usage.prompt_tokens or 0) + (usage.completion_tokens or 0):,} | "
                  f"session total: {token_tracker.total_tokens:,} | "
                  f"history: {len(history_reducer.messages)} msgs{C.RESET}\n")

        session.add_turn(turn, user_input, reply, tools, usage)

        # ---- Context optimization: summarize old history if it is too long ----
        if await thread.reduce():
            token_tracker.mark_reduction(turn)
            display_message("System", f"🗜️  History summarized! Now {len(history_reducer.messages)} messages.")

    # ===== End of session =====
    record = session.end(token_tracker, scratchpad_operations)
    banner(f"🏁 SESSION SUMMARY - {session.label}", C.GREEN)
    print(f"  Started:               {record['start_time'].replace('T', ' ')}")
    print(f"  Ended:                 {record['end_time'].replace('T', ' ')}")
    print(f"  Duration:              {format_duration(record['duration_seconds'])}")
    print(f"  Turns:                 {record['turns']}")
    print(f"  Tool calls:            {len(all_tools_called)}")
    print(f"  Scratchpad operations: {scratchpad_operations}")
    print(f"  History reductions:    {len(token_tracker.reduction_events)}")
    print(f"  Session saved to:      {session.log_path.name}")

    token_tracker.display_summary()

    banner("📒 FINAL SCRATCHPAD (long-term memory)", C.YELLOW)
    print(scratchpad_plugin.read_scratchpad())

    report = token_tracker.save_html_chart(session.label)
    if report:
        print(f"📊 Token chart saved: {report}")
        webbrowser.open(report.resolve().as_uri())
    print(f"\n👋 Goodbye! See you in session #{session.session_number + 1}.\n")


if __name__ == "__main__":
    asyncio.run(main())
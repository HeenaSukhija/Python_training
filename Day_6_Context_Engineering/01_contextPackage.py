import json
import os
import asyncio
from datetime import datetime
from pathlib import Path
from semantic_kernel.contents import ChatHistorySummarizationReducer
from dotenv import load_dotenv
from IPython.display import display, HTML, Markdown
from typing import Annotated, Optional

from semantic_kernel.agents import ChatCompletionAgent, ChatHistoryAgentThread
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
from semantic_kernel.connectors.ai.completion_usage import CompletionUsage
from semantic_kernel.contents import ChatHistorySummarizationReducer
from semantic_kernel.functions import kernel_function

# ===== Step 2: Environment configuration =====
# Load environment variables from PYTHON_TRAINING/.env
load_dotenv()

chat_service = OpenAIChatCompletion(
    ai_model_id=os.getenv("OPENAI_CHAT_MODEL_ID"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

print("✅ OpenAI service configured")
# print("Model:     ", os.getenv("OPENAI_CHAT_MODEL_ID"))
# print("Key loaded:", bool(os.getenv("OPENAI_API_KEY")))


class ScratchpadPlugin:
    """Plugin for managing agent scratchpad - a persistent memory for user preferences and completed tasks"""

    def __init__(self, filepath: str = "agent_scratchpad.md"):
        self.filepath = Path(filepath)
        # Initialize scratchpad if it doesn't exist
        if not self.filepath.exists():
            self.filepath.write_text("# Agent Scratchpad\n\n## User Preferences\n\n## Completed Tasks\n\n")

    @kernel_function(
        description="Read the current agent scratchpad to get user's travel preferences and completed tasks"
    )
    def read_scratchpad(self) -> Annotated[str, "The contents of the agent scratchpad"]:
        """Read the current scratchpad contents"""
        return self.filepath.read_text()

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

        if category.lower() == "preferences":
            # Find the preferences section and append
            lines = current_content.split("\n")
            for i, line in enumerate(lines):
                if "## User Preferences" in line:
                    lines.insert(i + 1, f"- [{timestamp}] {content}")
                    break
            current_content = "\n".join(lines)

        elif category.lower() == "tasks":
            # Find the tasks section and append
            lines = current_content.split("\n")
            for i, line in enumerate(lines):
                if "## Completed Tasks" in line:
                    lines.insert(i + 1, f"- [{timestamp}] {content}")
                    break
            current_content = "\n".join(lines)

        else:
            return f"❌ Unknown category '{category}'. Use 'preferences' or 'tasks'."

        self.filepath.write_text(current_content, encoding="utf-8")
        return f"✅ Scratchpad updated with {category}: {content}"

scratchpad_plugin = ScratchpadPlugin(Path(__file__).parent / "vacation_agent_scratchpad.md")
print("✅ Scratchpad plugin created")


# ===== Step 4: Create the agent =====
agent = ChatCompletionAgent(
    service=chat_service,
    name="VacationAgent",
    instructions=(
        "You are a helpful vacation planning assistant. "
        "At the start of each conversation, call read_scratchpad to recall the user's preferences "
        "and past tasks, and use them in your answers. "
        "When the user shares a new preference (food, seats, budget, places they like or dislike), "
        "call update_scratchpad with category 'preferences'. "
        "When you finish a task for the user (a plan, a booking, a suggestion list), "
        "call update_scratchpad with category 'tasks'. "
        "Keep answers short and friendly."
    ),
    plugins=[scratchpad_plugin],
)
print("✅ Vacation agent created")

# ===== Step 4b: Chat history reducer (context optimization) =====
# Configure reduction parameters
REDUCER_TARGET_COUNT = 5    # Messages to keep after reduction
REDUCER_THRESHOLD = 15      # Extra messages allowed before reducing (reduces when > 5 + 15 = 20)

# Create the history summarization reducer
history_reducer = ChatHistorySummarizationReducer(
    service=chat_service,               # the same AI writes the summary
    target_count=REDUCER_TARGET_COUNT,
    threshold_count=REDUCER_THRESHOLD,
)
print(f"✅ History reducer created (keeps {REDUCER_TARGET_COUNT} messages, "
      f"reduces when more than {REDUCER_TARGET_COUNT + REDUCER_THRESHOLD})")

# ===== Step 4c: Token tracking class =====
class TokenTracker:
    def __init__(self):
        self.history = []                     # one entry per message
        self.total_usage = CompletionUsage()  # running total of all tokens
        self.reduction_events = []            # message numbers where history was summarized

    def add_usage(self, usage: CompletionUsage, message_num: int, thread_length: int = None):
        """Record the tokens used by one message"""
        if usage:
            self.total_usage += usage
            prompt = usage.prompt_tokens or 0
            completion = usage.completion_tokens or 0
            entry = {
                "message_num": message_num,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
                "cumulative_tokens": (self.total_usage.prompt_tokens or 0)
                                     + (self.total_usage.completion_tokens or 0),
                "thread_length": thread_length,
            }
            self.history.append(entry)

    def mark_reduction(self, message_num: int):
        """Remember that the history was summarized at this message"""
        self.reduction_events.append(message_num)

    def display_chart(self):
        """Display a chart showing token usage per message and the impact of reduction"""
        if not self.history:
            print("No token usage recorded yet.")
            return

        print("\n📊 TOKEN USAGE PER MESSAGE")
        print("-" * 70)
        max_tokens = max(e["prompt_tokens"] for e in self.history)
        for e in self.history:
            bar = "█" * max(1, int(e["prompt_tokens"] / max_tokens * 40))
            mark = "  🗜️ reduced" if e["message_num"] in self.reduction_events else ""
            print(f"Msg {e['message_num']:>2} | {bar:<40} {e['prompt_tokens']:>6} prompt"
                  f" | history: {e['thread_length']}{mark}")
        print("-" * 70)
        print(f"Total prompt tokens:     {self.total_usage.prompt_tokens or 0:,}")
        print(f"Total completion tokens: {self.total_usage.completion_tokens or 0:,}")
        print(f"Grand total tokens:      {self.history[-1]['cumulative_tokens']:,}")
        print(f"Reductions happened at:  {self.reduction_events or 'none'}")


token_tracker = TokenTracker()
print("✅ Token tracker created")


def get_usage(response):
    """Get the CompletionUsage object from an agent response (if available)"""
    message = getattr(response, "message", response)
    return (message.metadata or {}).get("usage")

    # def display_chart(self):
    #     """Display a chart showing token usage per message and the impact of reduction"""
    #     if not self.history:
    #         print("No token usage recorded yet.")
    #         return

    #     # ---- 1. Start the HTML box (dark background, monospace font) ----
    #     html = "<div style='font-family: monospace; background: #2d2d2d; color: #f0f0f0; padding: 15px; border-radius: 8px;'>"
    #     html += "<h4 style='color: #4fc3f7; margin-top: 0;'>📊 Token Usage Analysis</h4>"
    #     html += "<pre style='color: #f0f0f0; margin: 0;'>"

    #     # ---- 2. One bar per message (prompt tokens = size of context sent) ----
    #     html += "<span style='color: #81c784;'>Prompt Tokens per Message (shows conversation context size)</span>\n\n"
    #     max_prompt = max(h["prompt_tokens"] for h in self.history)
    #     scale = 50 / max_prompt if max_prompt > 0 else 1   # longest bar = 50 blocks

    #     for h in self.history:
    #         bar_length = int(h["prompt_tokens"] * scale)
    #         bar = "█" * bar_length
    #         reduction_marker = (" <span style='color: #ff6b6b;'>← REDUCTION!</span>"
    #                             if h["message_num"] in self.reduction_events else "")
    #         html += (f"<span style='color: #aaa;'>Msg {h['message_num']:2d}:</span> "
    #                  f"<span style='color: #4fc3f7;'>{bar}</span> "
    #                  f"{h['prompt_tokens']} tokens{reduction_marker}\n")

    #     # ---- 3. Reduction impact: compare tokens before vs after first reduction ----
    #     if self.reduction_events:
    #         first_reduction_msg = self.reduction_events[0]
    #         before_reduction = None
    #         after_reduction = None
    #         for h in self.history:
    #             if h["message_num"] == first_reduction_msg:
    #                 before_reduction = h["prompt_tokens"]
    #             elif h["message_num"] == first_reduction_msg + 1:
    #                 after_reduction = h["prompt_tokens"]

    #         if before_reduction and after_reduction:
    #             saved = before_reduction - after_reduction
    #             percent = saved / before_reduction * 100
    #             html += "\n<span style='color: #81c784;'>Reduction Impact</span>\n"
    #             html += f"Before reduction (msg {first_reduction_msg}):  {before_reduction} tokens\n"
    #             html += f"After reduction  (msg {first_reduction_msg + 1}):  {after_reduction} tokens\n"
    #             html += f"<span style='color: #ffd54f;'>Tokens saved: {saved} ({percent:.1f}%)</span>\n"

    #     # ---- 4. Totals ----
    #     html += "\n<span style='color: #81c784;'>Totals</span>\n"
    #     html += f"Total prompt tokens:     {self.total_usage.prompt_tokens or 0:,}\n"
    #     html += f"Total completion tokens: {self.total_usage.completion_tokens or 0:,}\n"
    #     html += f"Grand total tokens:      {self.history[-1]['cumulative_tokens']:,}\n"
    #     html += "</pre></div>"

    #     # ---- 5. Show it: save to a file and open in the browser (instead of display(HTML(html))) ----
    #     report = Path(__file__).parent / "token_report.html"
    #     report.write_text(f"<html><body style='background:#1e1e1e'>{html}</body></html>", encoding="utf-8")
    #     webbrowser.open(report.resolve().as_uri())
    #     print(f"📊 Token chart saved and opened: {report}")

# ===== Step 5: Chat with the agent =====
async def main():
    print("\n💬 Chat with the Vacation Agent. Type 'quit' to exit.\n")

    # The thread now uses the reducer as its chat history
    thread = ChatHistoryAgentThread(chat_history=history_reducer)

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue

        response = await agent.get_response(messages=user_input, thread=thread)
        thread = response.thread
        print(f"Agent: {response.content}")

        # Show how many messages are in the history
        print(f"   📊 Messages in history: {len(history_reducer.messages)}")

        # Summarize if the history is too long
        reduced = await thread.reduce()
        if reduced:
            print(f"   🗜️ History summarized! Now {len(history_reducer.messages)} messages.")
        print()

    print("\n📒 Scratchpad now contains:\n")
    print(scratchpad_plugin.read_scratchpad())


if __name__ == "__main__":
    asyncio.run(main())
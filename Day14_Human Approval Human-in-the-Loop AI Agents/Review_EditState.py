"""
LangGraph: Human reviews and edits the state  (node_1 -> human -> node_2)

Install:  pip install langgraph
Run:      python review_and_edit_state.py
"""

from typing import TypedDict
from langgraph.types import interrupt, Command
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


# ---------- State ----------
class State(TypedDict):
    topic: str
    summary: str
    status: str


# ---------- Nodes ----------
def node_1(state: State):
    """Pretend AI: writes a draft summary (it has a mistake on purpose)."""
    draft = f"{state['topic']} was invented in 1995 by Guido van Rossum."  # wrong year!
    print(f"\n[node_1] AI draft summary: {draft}")
    return {"summary": draft}


def human_editing(state: State):
    """Pause and let a human review / edit the summary."""
    result = interrupt(
        {
            "task": "Review the summary. Approve it or send an edited version.",
            "summary": state["summary"],
        }
    )
    # 'result' is whatever the human sends with Command(resume=...)
    if result["action"] == "approve":
        return {"status": "approved"}
    return {"summary": result["edited_summary"], "status": "edited by human"}


def node_2(state: State):
    """Uses the (possibly corrected) state."""
    print(f"\n[node_2] Publishing summary: {state['summary']}")
    print(f"[node_2] Status: {state['status']}")
    return {}


# ---------- Graph ----------
builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_node("human_editing", human_editing)
builder.add_node("node_2", node_2)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "human_editing")
builder.add_edge("human_editing", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile(checkpointer=MemorySaver())


def main():
    config = {"configurable": {"thread_id": "review-1"}}

    # 1. Run until the human step
    result = graph.invoke({"topic": "Python", "summary": "", "status": ""}, config=config)

    # 2. Show what the human must review
    payload = result["__interrupt__"][0].value
    print("\n--- HUMAN REVIEW ---")
    print(payload["task"])
    print("Current summary:", payload["summary"])

    choice = input("\nType 'a' to approve, or 'e' to edit: ").strip().lower()
    if choice == "e":
        edited = input("Enter corrected summary: ").strip()
        human_answer = {"action": "edit", "edited_summary": edited}
    else:
        human_answer = {"action": "approve"}

    # 3. Resume with the human's decision
    final = graph.invoke(Command(resume=human_answer), config=config)

    print("\n--- FINAL STATE ---")
    print(final)


if __name__ == "__main__":
    main()
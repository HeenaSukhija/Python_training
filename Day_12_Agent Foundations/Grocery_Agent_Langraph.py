"""
The SAME grocery invoice agent - rebuilt with LangGraph
=======================================================

Compare with grocery_agent.py. There, we wrote the loop and the approval
gate by hand. Here LangGraph gives us:

  * a GRAPH:          [agent] --wants a tool?--> [tools] --> back to [agent]
  * a CHECKPOINTER:   saves the whole conversation after every step
                      (short-term memory that survives pauses and crashes)
  * interrupt():      pauses the graph mid-tool to ask a human, then resumes
                      exactly where it stopped - even hours later

Long-term memory (memory.db) and the database are reused from grocery_agent.py,
so keep both files in the same folder.

How to run
----------
  pip install langgraph langchain-anthropic
  python grocery_agent_langgraph.py           # offline (FakeBrain as the model)
  python grocery_agent_langgraph.py --yes     # offline, auto-approve payments
  export ANTHROPIC_API_KEY="your-key"
  python grocery_agent_langgraph.py --real    # Claude as the model
"""

import json
import sys
import uuid

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

import Grocery_Agent as g   # database, plain tool functions, prompt, FakeBrain


# ---------------------------------------------------------------------------
# 1. TOOLS - @tool turns a function + docstring into something the model reads
# ---------------------------------------------------------------------------
@tool
def list_unpaid_invoices(supplier: str = "") -> str:
    """List UNPAID supplier invoices. Optionally filter by supplier name."""
    return json.dumps(g.list_unpaid_invoices(supplier or None))


@tool
def find_duplicate_invoices() -> str:
    """Find invoices billed twice (same supplier, bill number and amount)."""
    return json.dumps(g.find_duplicate_invoices())


@tool
def check_delivery_receipt(invoice_id: str) -> str:
    """Check whether the goods for an invoice were actually delivered."""
    return json.dumps(g.check_delivery_receipt(invoice_id))


@tool
def pay_invoice(invoice_id: str, amount: float, note: str = "") -> str:
    """Pay a supplier invoice. A human must approve. Amount may be lower than
    the bill if a discount applies; explain it in note."""
    # ---- HUMAN-IN-THE-LOOP: the graph PAUSES here and saves its state ----
    decision = interrupt({"action": "pay_invoice", "invoice_id": invoice_id,
                          "amount": amount, "note": note})
    # ---- ...and continues from here once a human answers ----
    if decision.get("type") == "reject":
        return json.dumps({"status": "rejected",
                           "reason": decision.get("reason", "rejected by human")})
    if decision.get("type") == "edit":
        note = f"Amount changed by human from {amount:,.0f}"
        amount = decision["amount"]
    return json.dumps(g.pay_invoice(invoice_id, amount, note))


@tool
def hold_invoice(invoice_id: str, reason: str) -> str:
    """Put an invoice ON HOLD (do not pay) with a reason."""
    return json.dumps(g.hold_invoice(invoice_id, reason))


@tool
def recall_memory(keyword: str = "") -> str:
    """Search long-term memory for rules and past lessons. Empty = all.
    ALWAYS check memory before paying."""
    return json.dumps(g.recall_memory(keyword))


@tool
def save_memory(fact: str) -> str:
    """Save a lesson or rule to long-term memory for future runs."""
    return json.dumps(g.save_memory(fact))


@tool
def get_payment_summary() -> str:
    """Count and total of invoices by status (PAID / UNPAID / ON_HOLD)."""
    return json.dumps(g.get_payment_summary())


TOOLS = [list_unpaid_invoices, find_duplicate_invoices, check_delivery_receipt,
         pay_invoice, hold_invoice, recall_memory, save_memory, get_payment_summary]


# ---------------------------------------------------------------------------
# 2. THE MODEL
# ---------------------------------------------------------------------------
class FakeBrainModel(BaseChatModel):
    """Wraps grocery_agent.FakeBrain as a LangChain chat model, so the graph
    can run offline. Swap in ChatAnthropic and nothing else changes."""
    brain: object = None

    @property
    def _llm_type(self):
        return "fake-brain"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.brain is None:
            self.brain = g.FakeBrain()
            step = next(self.brain.plan)
        else:
            last = messages[-1]
            step = self.brain.plan.send(json.loads(last.content))
        calls = [{"id": c["id"], "name": c["name"], "args": c["input"]}
                 for c in step["tool_calls"]]
        msg = AIMessage(content=step["text"], tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def make_model(real):
    if real:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-sonnet-5-5", max_tokens=3000).bind_tools(TOOLS)
    return FakeBrainModel().bind_tools(TOOLS)


# ---------------------------------------------------------------------------
# 3. THE GRAPH - this replaces the hand-written while-loop
# ---------------------------------------------------------------------------
def build_graph(model):
    def agent_node(state: MessagesState):
        reply = model.invoke([SystemMessage(g.SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)   # tool call? -> tools, else END
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=InMemorySaver())      # saves state every step


# ---------------------------------------------------------------------------
# 4. RUN IT - stream steps, and answer interrupts when the graph pauses
# ---------------------------------------------------------------------------
def ask_human(request, auto_approve):
    print("\n  " + "-" * 60 + "\n  ⏸  GRAPH PAUSED - approval needed")
    for k, v in request.items():
        print(f"       {k}: {v}")
    if auto_approve:
        print("     → auto-approved (--yes)")
        return {"type": "approve"}
    try:
        ans = input("     Approve? [y]es / [n]o / [e]dit amount: ").strip().lower()
        if ans.startswith("e"):
            return {"type": "edit", "amount": float(input("     New amount: "))}
        if ans.startswith("y"):
            return {"type": "approve"}
        return {"type": "reject", "reason": "rejected by human"}
    except (EOFError, ValueError):
        print("     → no valid answer, REJECTED for safety")
        return {"type": "reject", "reason": "no human available to approve"}


def print_step(update):
    for node, data in update.items():
        if node == "__interrupt__" or not data:
            continue
        for m in data.get("messages", []):
            if isinstance(m, AIMessage):
                if m.tool_calls and m.content:
                    text = m.content if isinstance(m.content, str) else \
                        " ".join(b.get("text", "") for b in m.content if isinstance(b, dict))
                    print(f"\n[agent] 🧠 {text}")
                for c in m.tool_calls:
                    print(f"[agent] 🔧 wants {c['name']}({json.dumps(c['args'])[:80]})")
            elif isinstance(m, ToolMessage):
                print(f"[tools] ↳ {m.content[:110]}")


def main():
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    words = [a for a in sys.argv[1:] if not a.startswith("--")]
    g.create_store_database()
    g.create_memory_database()

    app = build_graph(make_model("--real" in flags))
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}   # one conversation
    task = words[0] if words else \
        "Check all unpaid supplier invoices and pay the ones that are correct."
    print(f"TASK: {task}\n" + "=" * 70)

    next_input = {"messages": [("user", task)]}
    while True:
        paused = []
        for update in app.stream(next_input, config, stream_mode="updates"):
            print_step(update)
            if "__interrupt__" in update:
                paused.extend(update["__interrupt__"])
        if not paused:
            break                                              # graph reached END
        # A real model may ask to pay several invoices at once -> one answer each
        answers = {p.id: ask_human(p.value, "--yes" in flags) for p in paused}
        next_input = Command(resume=answers)                   # continue where it paused

    final = app.get_state(config).values["messages"][-1]
    print("\n" + "=" * 70 + "\nFINAL REPORT\n" + (final.content if isinstance(final.content, str)
          else " ".join(b.get("text", "") for b in final.content if isinstance(b, dict))))


if __name__ == "__main__":
    main()
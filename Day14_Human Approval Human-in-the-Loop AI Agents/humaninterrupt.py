"""
LangGraph human-interrupt demo.

Install:  pip install langgraph
Run:      python human_interrupt.py
"""

from langgraph.types import interrupt, Command
from langgraph.graph import StateGraph, MessagesState
from langgraph.checkpoint.memory import MemorySaver


def human_node(state: MessagesState):
    # Pauses the graph here and sends this question back to the caller.
    # On resume, interrupt() returns the value passed in Command(resume=...).
    value = interrupt(f"what should i say in response to {state['messages']}")
    return {"messages": [{"role": "assistant", "content": value}]}


def main():
    checkpointer = MemorySaver()
    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node(human_node)
    graph_builder.set_entry_point("human_node")
    graph = graph_builder.compile(checkpointer=checkpointer)  # checkpointer is required for interrupt

    thread_config = {"configurable": {"thread_id": "some_id"}}

    # 1. Run the graph until the interrupt
    user_text = input("You (user message): ") or "hi!"
    graph.invoke({"messages": [{"role": "user", "content": user_text}]}, config=thread_config)

    # 2. Inspect the paused state
    state = graph.get_state(thread_config)
    print("\nGraph paused. Next node:", state.next)
    question = state.tasks[0].interrupts[0].value
    print("Interrupt question:", question)

    # 3. Get the human's answer and resume
    answer = input("\nYour answer (sent as assistant reply): ") or "hows it going"
    result = graph.invoke(Command(resume=answer), config=thread_config)

    # 4. Show the final conversation
    print("\nFinal messages:")
    for msg in result["messages"]:
        print(f"  {msg.type}: {msg.content}")


if __name__ == "__main__":
    main()
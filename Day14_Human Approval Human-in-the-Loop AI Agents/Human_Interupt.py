from langgraph.types import interrupt
from langgraph.graph import StateGraph,MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

def human_node(state: MessagesState):
    value = interrupt(f"what should I say in response to {state['messages']}")
    return {"messages": [{"role": "assistant", "content": value}]}

checkpointer = MemorySaver()
graph_builder = StateGraph(MessagesState)
graph_builder.add_node(human_node)
graph_builder.set_entry_point("human_node")
graph = graph_builder.compile(
    checkpointer=checkpointer  # Required for `interrupt` to work
)

# Run the graph until the interrupt
thread_config = {"configurable": {"thread_id": "some_id"}}
result = graph.invoke({"messages": [{"role": "user", "content": "hi!"}]}, config=thread_config)
print(result)

# Resume the graph with the human's answer
final = graph.invoke(Command(resume="Hello! How can I help you?"), config=thread_config)
print(final)


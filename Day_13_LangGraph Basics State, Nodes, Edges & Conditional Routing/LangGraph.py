from typing import TypedDict  ## build dict with fixed set of dictionary

class state(TypedDict):
    text:str
    steps:int

def shout(state:state)->dict:
    _text=str(state['text']).upper()
    _steps=state['steps']+1

    return {"text":_text, "steps":_steps}

def exite(state:state)->dict:
     _text=str(state['text'])+ "!!!"
     _steps=state['steps']+1
     return {"text":_text, "steps":_steps}

from langgraph.graph import StateGraph, START, END

## build graph
builder=StateGraph(state)
 ## add node Register the node

builder.add_node("shout",shout)
builder.add_node("exite",exite)

##Add the Edge

builder.add_edge(START,"shout")
builder.add_edge("shout","exite")
builder.add_edge("exite",END)

##compile
graph=builder.compile()

# # 1. Show the graph (in Jupyter / Colab)
# from IPython.display import Image, display
# display(Image(graph.get_graph().draw_mermaid_png()))

# # 2. Run the graph
# result = graph.invoke({"text": "hello", "steps": 0})
# print(result)   # {'text': 'HELLO!!!', 'steps': 2}

print(graph.get_graph().draw_mermaid())   # paste the output into mermaid.live to view it
graph.get_graph().print_ascii()           # text diagram; needs: pip install grandalf

initial_state = {"text": "hello", "steps": 0}

# full state after each node
for value in graph.stream(initial_state, stream_mode="values"):
    print(value)
# {'text': 'hello', 'steps': 0}
# {'text': 'HELLO', 'steps': 1}
# {'text': 'HELLO!!!', 'steps': 2}

# only what each node changed
for update in graph.stream(initial_state, stream_mode="updates"):
    print(update)
# {'shout': {'text': 'HELLO', 'steps': 1}}
# {'exite': {'text': 'HELLO!!!', 'steps': 2}}
    


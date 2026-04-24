from typing import Annotated,TypedDict
from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langchain_groq.chat_models import ChatGroq
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage,SystemMessage




class State(TypedDict):
    message : Annotated[list,add_messages]



llm = ChatGroq(model="llama-23b-1232")

#Node:
def chatbot(state:State):
    system_msg = SystemMessage(content="You are a helpful assistant.")
    return {"message":[llm.invoke([system_msg] + state['message'])]}


graph_build = StateGraph(State)
#Add node:
graph_build.add_node("llm_chatbot",chatbot)
#Add Edges:
graph_build.add_edge(START,"llm_chatbot")
graph_build.add_edge("llm_chatbot",END)

#Add Memory:
memory = MemorySaver()
graph = graph_build.compile(checkpointer=memory)
config = {"configurable":{"thread_id":"2"}}

while True:
    user_inp = input("You: ")
    if user_inp== ("quit" or "exit" or ""):
        break
    ans = graph.invoke({"message":user_inp} , config)
    print("Bot : ",ans["message"][-1].content)
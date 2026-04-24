from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langgraph.graph import START,END,StateGraph
from typing import TypedDict,Literal,Annotated
from langchain.tools import tool
import os
from dotenv import load_dotenv


load_dotenv()

os.environ['GROQ_API_KEY']=os.getenv("GROQ_API_KEY")            #Can be used but not for simple purpose


class State(TypedDict):
    query:str
    search_result:str
    summary:str
    output:str


def search_node(state:State)->State:
    query = state['query']
    result = f"Search for query : {query}"

    return {**state,"search_result":result}


def summarize_node(state:State)->State:
    summary = state['search_result']
    result = f"Summarising the text {summary}"

    return {**state,"summary":result}

def format_node(state:State)->State:
    formats = state['summary']
    result = f"Formatting the text {formats}"

    return {**state,"output":result}



builder = StateGraph(State)

#Add Node:
builder.add_node("search",search_node)
builder.add_node("summarize",summarize_node)
builder.add_node("format",format_node)

#Add Edges:
builder.add_edge(START,"search")
builder.add_edge("search","summarize")
builder.add_edge("summarize","format")
builder.add_edge("format",END)


graph = builder.compile()



response = graph.invoke({
    "query":"What is an AI",
    "search_result":"",
    "summary":"",
    "output":""
})

Answer = response['output']
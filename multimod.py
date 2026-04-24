from typing import Annotated,List,TypedDict
from langgraph.graph import StateGraph,END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tools_condition
from langchain_groq import ChatGroq
from langchain_community.tools import TavilySearchResults
from langchain_core.messages import HumanMessage,SystemMessage
from langchain_core.tools import tool
import os
from dotenv import load_dotenv

load_dotenv()


os.environ['GROQ_API_KEY']=os.getenv('GROQ_API_KEY')
os.environ['TAVILY_API_KEY']=os.getenv('TAVILY_API_KEY')


class State(TypedDict):
    query:str
    answer:str
    research:str
    decision:str
    human:str
    writer:str


llm = ChatGroq(model="llama-23b-2345",temperature=0)


@tool
def researcher_tool(query:str):
    """It can research on the given query."""
    search = TavilySearchResults(max_results = 2)
    res = search.invoke(query)

    return res



@tool
def writer_tool(writer:str)->str:
    """It is able to write in the best format and in neat and cleaned manner"""

    res = llm.invoke(writer)
    return res



def research(state:State)->State:
    """this function is used to research on the given question or data"""
    query = state["query"]

    system_msg = SystemMessage(content = "You have to research on the given topic")
    res = llm.bind_tools([researcher_tool])
    result = res.invoke([system_msg] + query)

    return {
        **state,
        "research":result.content
    }


def writer(state:State)->State:
    """It writes a perfect and  well-cleaned answers"""
    text = state['research']
    system_msg = SystemMessage(content="You are an Proffesional Writer.")

    res = llm.bind_tools([writer_tool])
    result = res.invoke([system_msg] + text)

    return {
        **state,
        "writer":result.content
    }


def format(state:State)->State:
    """It can write the answers in very well and neat manner"""

    text = state["writer"]
    system_msg = SystemMessage(content="You are a proffesional writer, who can able to write in very neat and clean maneer and in proper format")

    res = llm.invoke([system_msg] + text)

    return {
        **state,
        "answer":res
    }


def human(state:State)->State:
    """It can take input from the user in form of yes/no."""

    user = input("Is this helpful just answer in (yes/no)").strip().lower()

    res = state['answer']
    if user=='no':
        res = state['research']
    
    return {
        **state,
        "human":user,
        "decision":res
    }


def route_human(state:State)->str:
    return "research" if state["human"]=='no' else "end"



builder = StateGraph(State)

#Add node:
builder.add_node("research",research)
builder.add_node("writer",writer)
builder.add_node("answer",format)

#Add node:
builder.set_entry_point("research")
builder.add_edge("research","writer")
builder.add_edge("writer","answer")
builder.add_conditional_edges(
    "answer",
    route_human,
    {"research":"research" , "end":END}
)
builder.add_edge("answer",END)



graph = builder.compile()


ans = graph.invoke({
    "query":"What is an AI",
    "research":"",
    "writer":"",
    "human":"",
    "decision":"",
    "answer":""
})

answer = ans['answer']

print(answer)
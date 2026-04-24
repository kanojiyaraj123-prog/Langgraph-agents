from typing import Annotated,TypedDict
from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages,AnyMessage
from langchain_groq.chat_models import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage,SystemMessage
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_community.tools.tavily_search import TavilySearchResults
import os
from dotenv import load_dotenv
load_dotenv()


os.environ['TAVILY_API_KEY']=os.getenv("TAVILY_API_KEY")
os.environ['GROQ_API_KEY']=os.getenv("GROQ_API_KEY")



class State(TypedDict):
    messages : Annotated[list[AnyMessage],add_messages]


llm = ChatGroq(model = "llama-23b-9878",temperature=0)

tavily = TavilySearchResults()

@tool
def add(a:int,b:int,c:str):
    if(c=='+'):
        return a+b
    if(c=='-'):
        return a-b
    if(c=='*'):
        return a*b
    if(c=='/'):
        return a/b
    if(c=='%'):
        return a%b
    


tools = [tavily,add]
tool_llm = llm.bind_tools(tools)


def call_llm(state:State):

    system =SystemMessage(content="You are an helpful assistant.")
    return {"messages":[tool_llm.invoke([system] + state['messages'])]}


memory = MemorySaver()


#Graph:
builder = StateGraph(State)
builder.add_node("call_llm",call_llm)
builder.add_node("tool_node",ToolNode(tools))
#Add Edge:
builder.add_edge(START,"call_llm")
builder.add_conditional_edges("call_llm",tools_condition)
builder.add_edge("tool_node","call_llm")

graph = builder.compile(checkpointer=memory)

config = {"configurable":{"thread_id":"user_1234"}}

ans = graph.invoke({"messages":"What is 2+3"},config)

fin_ans = ans['messages'][-1].content
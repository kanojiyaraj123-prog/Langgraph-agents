from langgraph.prebuilt import tools_condition,ToolNode
from langgraph.graph.message import add_messages
from langgraph.graph import START,END,StateGraph
from langchain_groq import ChatGroq
from typing import TypedDict,Literal
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()
import os
import io,sys


os.environ['GROQ_API_KEY']=os.getenv('GROQ_API_KEY')


class AgentState(TypedDict):
    input:str
    route:Literal['tool','chat','code']
    Output:str


llm = ChatGroq(model="llama-32b-1932")


classifier_prompt = ChatPromptTemplate.from_messages([
    ("system","Classify the user query in one of them : tool,chat,code"),
    ("human","{input}")
])

def classify(state:AgentState):
    chain = classifier_prompt | llm
    resp = chain.invoke({
        "input":state['input']
    }).content.strip().lower()

    if resp not in ["tool","chat","code"]:
        resp = "chat"

    return {"route":resp}


def route(state:AgentState):
    return state['route']

def chat_node(state:AgentState):
    ans = llm.invoke(state['input']).content
    return {"Output":ans}

@tool
def add(a:int,b:int)->int:
    return a+b


tool_agent = llm.bind_tools([add])

def tool_node(state:AgentState):
    ans = tool_agent.invoke(state["input"])
    return {"Output":ans.content}



#For Coding:
class python_executor:
    def run(self,code:str):
        buffer = io.StringIO()
        sys.stdout = buffer
        exec(code)
        sys.stdout = sys.__stdout__
        return buffer.getvalue()

executor = python_executor()

def code_tool(state:AgentState):
    ans = executor.run(state["input"])
    return {'Output':ans}



#Graph:
builder = StateGraph(AgentState)

builder.add_node("classifier",classify)
builder.add_node("chat",chat_node)
builder.add_node("tool",tool_node)
builder.add_node("code",code_tool)

#Add Edge:
builder.set_entry_point("classifier")
builder.add_conditional_edges(
    "classifier",
    route,{
        "chat":"chat",
        "tool":"tool",
        "code":"code"
    }
)

#End Edge:
builder.add_edge('chat',END)
builder.add_edge('tool',END)
builder.add_edge('code',END)

graph = builder.compile()


Response = graph.invoke({
    "input":"What is 5%4"
})

print(Response['Output'])
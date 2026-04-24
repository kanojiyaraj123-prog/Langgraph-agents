from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Literal,Annotated
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq.chat_models import ChatGroq

import os
from dotenv import load_dotenv
load_dotenv()

os.environ['GROQ_API_KEY']=os.getenv("GROQ_API_KEY")



class State(TypedDict):
    code_input:str
    ai_suggestion:str
    human_decision:str
    output:str

llm = ChatGroq(model="llama-13b-1948",temperature=0)

prompt_temp = ChatPromptTemplate.from_messages([
    ("system","You are a helpful assistant.")
    ("Human","Review this code.")
])

def ai_output(state:State)->State:
    """Suggesting the better or enhanced version of the code and find the errors using Groq AI"""
    ai_suggest = state['code_input']
    result = llm.invoke(prompt_temp.format_messages(code=ai_suggest))
    return {
        **state,
        "ai_suggestion":result.content
    }


def human_resp(state:State)->State:
    """Taking the response or approval from the human only in approved/no/edit"""
    # human = state['ai_suggestion']

    decision = input("Just answer in approved / No /Edit")
    
    if decision=='Edit':
        result = input("Enter the edited code : ")

    return {
        **state,
        "human_resp":decision,
        "ai_suggestion":result
    }


def final(state:State)->State:
    """Finalize the output"""

    decision = state['human_decision']
    
    if decision=="Approved":
        output = state['code_input']
    if decision=="Edit":
        output = state['human_decision']
    if decision=="Approved":
        output = "No code Executed"

        
    return {
        "output":output
    }




#Graph:
builder = StateGraph(State)

#Add node:
builder.add_node('ai_output',ai_output)
builder.add_node('human',human_resp)
builder.add_node('final',final)


#Add edges:
builder.set_entry_point("ai_output")
builder.add_edge("ai_output","human")
builder.add_edge("human","final")
builder.add_edge("final",END)


graph = builder.compile()


response = graph.invoke({
    "code_input":"print(hello World)",
    "ai_suggestion":"",
    "human_decision":"",
    "output":""
})


Output = response['output']
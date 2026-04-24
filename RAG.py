from langchain.agents import create_agent
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from typing import Annotated,TypedDict,List
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph import StateGraph,START,END




llm = ChatGroq(mode="llama-23b-1938")


class State(TypedDict):
    query:str
    expanded_query:List[str]
    reranked_docs : List[str]
    retrieved_docs:List[str]
    confidence:float
    retries:int
    answer:str


embedding = OllamaEmbeddings()


docs = [
    "RAG stands for Retrieval Augment Generation.",
    "It combines retrieval with LLM generation.",
    "RAG improves factual accuracy.",
    "LangGraph hepls build agent workflows."
]


vectorstore = FAISS.from_texts(docs,embedding)
retriever = vectorstore.as_retriever()



query_pro = ChatPromptTemplate.from_messages([
    ("System","You have to check or expand the query in the proper or more enhanced version"),
    ("Human","{query}")
])


answer_pro = ChatPromptTemplate.from_messages([
    ("System","You are an helpful assistant.Have to answer to query in very professional manner.If you are unsure about the answer just say I don't know."),
    ("Human","Query :{query}\nContext : {docs}")
])


confidence_pro = ChatPromptTemplate.from_messages([
    ("System","You are an helpful assistany , You have to give the score to the answer in between 0 to 1"),
    ("human","Answer : {answer}")
])



def expand_node(state:State)->State:
    response = llm.invoke(query_pro.format_messages(query=state["query"]))

    queries = response.content.split()

    return {
        **state,
        "expanded_query":queries
    }


def retrieve(state:State)->State:
    all_docs = []

    query = state["expanded_query"]

    for i in query:
        docs = retriever._get_relevant_documents(i)

        all_docs.extend([d.page_content for d in docs])

    return {
        **state,
        "retrieved_docs":list(all_docs)
    }


def ranked(state:State)->State:
    top_doc = state['retrieved_docs'][:2]

    return {
        **state,
        "reranked_docs":top_doc
    }


def generate_node(state:State)->State:
    response = (
        llm.invoke(
            answer_pro.format_messages(query=state["query"], docs = state['reranked_docs'])
        )
    )

    return {**state,
            "answer":response.content}


def confidence(state:State)->State:
    response = llm.invoke(confidence_pro.format_messages(answer=state["answer"]))

    try:
        conf = float(response)
    except:
        conf = 0.5

    return {
        **state,
        "confidence":conf
    }


def fallback(state:State)->State:

    new_query = state['query'] + "latest information"


    return {
        **state,
        "query":new_query,
        "retries":state['retries']+1
    }


def route(state:State):

    if state['confidence']>0.6:
        return "end"
    if state['retries']>3:
        return "end"
    
    return "fallback"



#Graph:
builder = StateGraph(State)

builder.add_node("expand",expand_node)
builder.add_node("retrieve",retrieve)
builder.add_node("ranked",ranked)
builder.add_node("generate",generate_node)
builder.add_node("confidence",confidence)
builder.add_node("fallback",fallback)
builder.add_node("route",route)


#Add Edges:
builder.add_edge(START,"expand")
builder.add_edge("expand","retrieve")
builder.add_edge("retrieve","ranked")
builder.add_edge("ranked","generate")
builder.add_edge("generate","confidence")
builder.add_conditional_edges("confidence",
                              route,
                              {
                                  "end":END,
                                  "fallback":"fallback"
                              })


builder.add_edge("fallback","expand")


graph = builder.compile()


#RUN:

input = {
    "query":"What is an RAG",
    "expanded_query":"",
    "reranked_docs":"",
    "retrieved_docs":"",
    "confidence":0.00,
    "retries":0,
    "answer":""
}


result = graph.invoke(input)


final_answer = result['answer']

print(final_answer)

print(f"Confidence : {result['confidence']}")


print(f"retries : {result['retries']}")

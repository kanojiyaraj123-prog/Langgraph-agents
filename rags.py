from typing import TypedDict,List
from langgraph.graph import START,StateGraph,END
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings




class RAGState(TypedDict):
    query:str
    retrieved_docs:List[str]
    relevance_score:str             #Yes/No
    answer:str
    retries:int


llm = init_chat_model("groq:llama-13b-2387")

embeding = OllamaEmbeddings()


docs = [
    "RAG stands for Retrieval Augment Generation.",
    "It combines retrieval with LLM generation.",
    "RAG improves factual accuracy.",
    "LangGraph hepls build agent workflows.",
]

vectorstore = FAISS.from_texts(docs,embeding)
retriever = vectorstore.as_retriever()



grade_prompt = ChatPromptTemplate.from_messages([
    ("system","Check if docs are relevant. Answer ONLY 'yes' or 'no'."),
    ("human","Query: {query}\nDocs: {docs}")
])


answer_prompt = ChatPromptTemplate.from_messages([
    ("system","Answer the question using the provided documents"),
    ("human","Query: {query}\nDocs: {docs}")
])


rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system","Rewrite query to improve retrieval."),
    ("human","Original query: {docs}")
])



def retrieve_node(state:RAGState)->RAGState:
    query = state['query']

    docs = retriever._get_relevant_documents(query)
    texts = [d.page_content for d in docs]

    return {
        **state,
        "retrieved_docs":texts
    }

def grade_node(state:RAGState)->RAGState:
    query = state["query"]
    docs = state['retrieved_docs']

    response = llm.invoke(
        grade_prompt.format_messages(query,docs)
    )

    decision = response.content.strip().lower()

    return {
        **state,
        "relevance_score":decision
    }


def generate_node(state:RAGState)->RAGState:
    query = state["query"]
    docs = state['retrieved_docs']

    response = llm.invoke(
        answer_prompt.format_messages(query,docs)
    )

    return {
        **state,
        "answer":response.content
    }


def rewrite_node(state:RAGState)->RAGState:
    response = llm.invoke(
        rewrite_prompt.format_messages(query = state["query"])
    )

    return {
        **state,
        "query":response.content,
        "retries":state['retries']+1
    }


def route(state:RAGState)->RAGState:
    if state['relevance_score']=='yes':
        return "generate"
    
    if state["retries"] >= 2:
        return "generate"
    
    return "rewrite"


builder = StateGraph(RAGState)


builder.add_node("retrieve",retrieve_node)
builder.add_node("grade",grade_node)
builder.add_node("generate",generate_node)
builder.add_node("rewrite",rewrite_node)


builder.set_entry_point("retrieve")

builder.add_edge("retrieve","grade")

builder .add_conditional_edges(
    "grade",
    route,
    {
        "generate":"generate",
        "rewrite":"rewrite"
    }
)


builder.add_edge("rewrite","retrieve")
builder.add_edge("generate",END)


app = builder.compile()


result = app.invoke({
    "query":"Explain RAG in AI",
    "retrieve_docs":[],
    "relevance_score":"",
    "answer":"",
    "retries":0
})



print(result['answer'])
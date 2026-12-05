import os 
import re
from typing import List, TypedDict
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_postgres.vectorstores import PGVector
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_tavily import TavilySearch 

# Loading API-Keys :
load_dotenv()
llmModel = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    reasoning_effort="low",
    max_tokens=512,
)
openrouter_api_key = os.environ["OPENROUTER_API_KEY"]

#****************************************************************************************************************************
# PostgreSQL vector Database Connection 

raw_db_url = os.environ["DATABASE_URL"]
if raw_db_url.startswith("postgres://"):
    CONNECTION_STRING = raw_db_url.replace("postgres://", "postgresql+psycopg://", 1)
elif raw_db_url.startswith("postgresql://"):
    CONNECTION_STRING = raw_db_url.replace("postgresql://", "postgresql+psycopg://", 1)
else:
    CONNECTION_STRING = raw_db_url

COLLECTION_NAME = "threadsync_pdfVector"

#*****************************************************************************************************************************
# Emebedding Model :
from langchain_openai import OpenAIEmbeddings

embeddings_model = OpenAIEmbeddings(
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=openrouter_api_key,
    model="nvidia/nemotron-3.5-embed-8b:free",
    check_embedding_ctx_length=False # skips that check and sends your plain text straight to OpenRouter
)

#*****************************************************************************************************************************
# function that accepts the location of a PDF file on system and saves Vectors :
vector_store = PGVector(
    embeddings=embeddings_model,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
    engine_args={
#  Tests a connection with a lightweight query before using it, automatically discarding and replacing dead connections.        
        "pool_pre_ping": True,
# Closes and refreshes any connection in the pool once it reaches 240 seconds (4 minutes) old so it never goes stale.        
        "pool_recycle": 240,

    },
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)

def ingest_rag_document(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    vector_store.delete_collection()
    vector_store.create_collection()
    vector_store.add_documents(chunks)


#*****************************************************************************************************************************
# CRAG State
class State(TypedDict):
    question: str
    docs: List[Document]

    good_docs: List[Document]
    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str
    
    web_docs: List[Document]


#*****************************************************************************************************************************
# Retrieve
def retrieve_node(state: State) -> State:
    return {"docs": retriever.invoke(state["question"])}

    
#*****************************************************************************************************************************
UPPER_TH = 0.7
LOWER_TH = 0.3


#*****************************************************************************************************************************
# Score-based doc evaluator
class DocEvalScore(BaseModel):
    scores: List[float]

doc_eval_prompt = ChatPromptTemplate.from_messages([
    ("system", "Score each chunk from 0.0 (irrelevant) to 1.0 (relevant). Return JSON with one score per chunk."),
    ("human", "Question: {question}\n\nChunks:\n{chunks}"),
])

doc_eval_chain = doc_eval_prompt | llmModel.with_structured_output(DocEvalScore)

def eval_each_doc_node(state: State) -> State:
    q = state["question"]
    docs = state["docs"]

    # 1. Combine all chunks into one text block
    all_chunks = ""
    for i in range(len(docs)):
        all_chunks += f"Chunk {i + 1}: {docs[i].page_content[:700]}\n\n"

    # 2. Score all chunks in 1 LLM call
    out = doc_eval_chain.invoke({"question": q, "chunks": all_chunks})
    scores = out.scores

    # 3. Keep chunks that scored above LOWER_TH
    good: List[Document] = []
    for i in range(len(docs)):
        if i < len(scores) and scores[i] > LOWER_TH:
            good.append(docs[i])

    # CORRECT: at least one doc > UPPER_TH
    if any(s > UPPER_TH for s in scores):
        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"At least one retrieved chunk scored > {UPPER_TH}.",
        }

    # INCORRECT: all docs < LOWER_TH
    if len(scores) > 0 and all(s < LOWER_TH for s in scores):
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"All retrieved chunks scored < {LOWER_TH}.",
        }

    # AMBIGUOUS: otherwise
    return {
        "good_docs": good,
        "verdict": "AMBIGUOUS",
        "reason": f"No chunk scored > {UPPER_TH}, but not all were < {LOWER_TH}.",
    }

#*****************************************************************************************************************************
# Web search 
tavily = TavilySearch(max_results=3)

def web_search_node(state: State) -> State:

    q = state["question"]  # no query rewrite
    response = tavily.invoke({"query": q})
    results = response.get("results", [])

    web_docs = []
    for r in results or []:

        title = r.get("title", "")
        url = r.get("url", "")
        content = (r.get("content", "") or r.get("snippet", ""))[:700]
        
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"

        web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))

    return {"web_docs": web_docs}

#*****************************************************************************************************************************
# REFINING PROCESS

refine_prompt = ChatPromptTemplate.from_messages([
    ("system", "Keep only the facts and URLs from the context that answer the question. Be concise."),
    ("human", "Question: {question}\n\nContext:\n{context}"),
])

refine_chain = refine_prompt | llmModel
def refine(state: State) -> State:
    q = state["question"]

    # Skip extra LLM call when PDF chunks are already verified CORRECT
    if state.get("verdict") == "CORRECT":
        context = ""
        for d in state["good_docs"]:
            context += d.page_content + "\n\n"
        return {"refined_context": context[:3500].strip()}

    if state.get("verdict") == "INCORRECT":
        docs_to_use = state["web_docs"]
    else:  # AMBIGUOUS
        docs_to_use = state["good_docs"] + state["web_docs"]

    context = ""
    for d in docs_to_use:
        context += d.page_content + "\n\n"
    context = context[:3500]

    response = refine_chain.invoke({"question": q, "context": context})
    refined_context = response.text.strip()

    if state.get("verdict") == "INCORRECT" and refined_context:
        refined_context = "[Web Fallback Result]\n" + refined_context

    return {"refined_context": refined_context}

#*****************************************************************************************************************************
# Routing
# CORRECT => refine
# INCORRECT / AMBIGUOUS => web_search -> refine
# -----------------------------
def route_after_eval(state: State) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    else:
        return "web_search"

#*****************************************************************************************************************************
# Build and compile CRAG graph
g = StateGraph(State)

g.add_node("retrieve", retrieve_node)
g.add_node("eval_each_doc", eval_each_doc_node)
g.add_node("web_search", web_search_node)
g.add_node("refine", refine)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "eval_each_doc")

g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {
        "refine": "refine",
        "web_search": "web_search",
    },
)

g.add_edge("web_search", "refine")
g.add_edge("refine", END)

crag_app = g.compile()

#*****************************************************************************************************************************
@tool
def rag_tool(query: str) -> str:
    """
    Run Corrective RAG (CRAG) on the currently uploaded PDF document stored in
    PostgreSQL (PGVector) to retrieve information from resumes, reports, invoices,
    receipts, or any uploaded file.

    Internally, this tool retrieves matching PDF chunks, grades their relevance,
    automatically triggers a web search fallback if the PDF chunks are irrelevant
    or ambiguous, and refines the context down to only relevant sentences.

    Always call this tool whenever the user asks about an uploaded PDF, document,
    personal details, payments, reports, or specific file data, even if a different
    document was discussed earlier in the chat.

    Args:
        query: The question or search query to evaluate against the PDF and web fallback.
    """
    result = crag_app.invoke({"question": query})
    refined = result.get("refined_context", "").strip()

    if not refined:
        return "No relevant information was found in the PDF or web search."

    return refined
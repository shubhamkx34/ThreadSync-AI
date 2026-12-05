import os 
import re
from typing import List, TypedDict
from pydantic import BaseModel
from langchain_groq import ChatGroq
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
llmModel = ChatGroq(model='openai/gpt-oss-120b')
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
# function that accepts the location of a PDF file on system    and saves Vectors :
def ingest_rag_document(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    PGVector.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    pre_delete_collection=True,
    use_jsonb=True,
)
  

#*****************************************************************************************************************************
# Loads the database Vectors for searching :
def get_retriever():
    vector_store = PGVector(
    embeddings=embeddings_model, # Uses the same embedding model to convert user queries into vectors for similarity matching.
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
    engine_args={
        "pool_pre_ping": True,
        "pool_recycle": 240,
    },
)
    
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    return retriever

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
    q = state["question"]
    return {"docs": get_retriever().invoke(q)}

    
#*****************************************************************************************************************************
UPPER_TH = 0.7
LOWER_TH = 0.3


#*****************************************************************************************************************************
# Score-based doc evaluator
class DocEvalScore(BaseModel):
    score: float
    reason: str

doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

doc_eval_chain = doc_eval_prompt | llmModel.with_structured_output(DocEvalScore)

def eval_each_doc_node(state: State) -> State:
    q = state["question"]
    scores: List[float] = []
    good: List[Document] = []

    for d in state["docs"]:
        out = doc_eval_chain.invoke({"question": q, "chunk": d.page_content})
        scores.append(out.score)

        # Keep any doc above LOWER_TH as "weakly relevant"
        if out.score > LOWER_TH:
            good.append(d)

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
tavily = TavilySearch(max_results=5)

def web_search_node(state: State) -> State:

    q = state["question"]  # no query rewrite
    response = tavily.invoke({"query": q})
    results = response.get("results", [])

    web_docs = []
    for r in results or []:

        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")
        
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"

        web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))

    return {"web_docs": web_docs}

#*****************************************************************************************************************************
# -----------------------------
# KNOWLEDGE REFINEMENT
# Sentence-level DECOMPOSER
# -----------------------------
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


# -----------------------------
# FILTER (LLM judge)
# -----------------------------
class KeepOrDrop(BaseModel):
    keep: bool


filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llmModel.with_structured_output(KeepOrDrop)


# Knowledge refinement
# (CORRECT => internal only)
# (INCORRECT => web only)
# (AMBIGUOUS => internal + web)

def refine(state: State) -> State:
    q = state["question"]

    if state.get("verdict") == "CORRECT":
        docs_to_use = state["good_docs"]
    elif state.get("verdict") == "INCORRECT":
        docs_to_use = state["web_docs"]
    else:  # AMBIGUOUS
        docs_to_use = state["good_docs"] + state["web_docs"]

    context = "\n\n".join(d.page_content for d in docs_to_use).strip()

    strips = decompose_to_sentences(context)

    kept: List[str] = []
    for s in strips:
        if filter_chain.invoke({"question": q, "sentence": s}).keep:
            kept.append(s)

    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }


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
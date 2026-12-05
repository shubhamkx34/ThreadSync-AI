# Agent Workflow :
import os 
from langgraph.graph import START , StateGraph , END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from tools_feature import search_tool, get_stock_price, get_weather_data
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from CRAG_feature import rag_tool
from HITL_feature import purchase_stock
from pathlib import Path
import certifi
from langchain_core.runnables import RunnableConfig

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

os.environ["SSL_CERT_FILE"]=certifi.where()
os.environ["REQUESTS_CA_BUNDLE"]=certifi.where()
load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"

ALLOWED_MODELS={
    "GPT-OSS 120B": "openai/gpt-oss-120b",
    "Gemini 4 Hydrogen": "gemini-4-hydrogen",
    "Gemini 3.5 Flash-Lite": "gemini-3.5-flash-lite",
    "Nemotron 3.5 Lightning":"nvidia/nemotron-3.5-lightning:free",
    "GPT-OSS 20B": "openai/gpt-oss-20b",
    "Nemotron 3 Ultra":"nvidia/nemotron-3-ultra-550b-a55b:free"
}

#*************************************************************************************************************************************
def get_llm(model_id):
    if "gemini" in model_id.lower(): # If the model string contains "gemini", use the Google provider
        return ChatGoogleGenerativeAI(
            model=model_id,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            max_output_tokens=1500,
            max_retries=3)
    
    if "nvidia" in model_id.lower():
        return ChatOpenAI(
            model=model_id,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            max_tokens=1500,
        )
    
    return ChatGroq(
        model=model_id,
        temperature=0,
        reasoning_effort="low",
        max_tokens=1500)    # Otherwise, use the Groq provider

#*************************************************************************************************************************************

# LLM + Tools Connection:
tools = [search_tool, get_stock_price,get_weather_data, rag_tool, purchase_stock] # tool list

from langgraph.graph.message import add_messages
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

#*************************************************************************************************************************************
# Nodes 1 : message history sent to the AI
def chat_node(state: ChatState, config: RunnableConfig):

    # 1. Read the selected model from the config
    model_id = config.get("configurable", {}).get("model_id", DEFAULT_MODEL)
    active_llm = get_llm(model_id)
    llm_with_tools = active_llm.bind_tools(tools)

    # 2. Inject the model_id into the SystemMessage using an f-string
    system_message = SystemMessage(
        content=(
            f"You are ThreadSync, an Agentic AI Chat System powered by {model_id}. "
            "Platform features: Corrective RAG (CRAG) with PostgreSQL PGVector, MCP web search, "
            "Human-in-the-Loop (HITL) trade guardrails, speech-to-text voice input, persistent thread memory, "
            "and LangSmith evaluation.\n\n"
            "Tools & routing:\n"
            "- `rag_tool` (CRAG): Call at most ONCE per user turn using a clear, self-contained query for any PDF/document question. Never call `rag_tool` repeatedly in the same turn; answer from its first result.\n"
            "- `search_tool` (MCP): Current events, news, and web searches.\n"
            "- `get_stock_price`: Live stock quotes.\n"
            "- `get_weather_data`: Current weather.\n"
            "- `purchase_stock` (HITL guardrail): Buying shares; pauses for explicit user approval.\n"
            "- Answer general questions directly without tools. Never invent PDF facts; ask the user to upload a PDF if none exists.\n\n"
            "Formatting:\n"
            "- Clean Markdown only—never use raw HTML (`<br>`, `<b>`, `<div>`). Put blank lines around headings, lists, tables, and code blocks.\n"
            "- Start with a 1-sentence direct summary.\n"
            "- Web/news results: bullet points only (no tables) formatted as `- **[Headline](URL)** (*Date*) — 1-sentence summary.`\n"
            "- Multi-field details (PDFs, resumes, forms): `###` headings with **Bold Labels:** bullets.\n"
            "- Tables: compact uniform metrics only (stocks, weather, comparisons).\n"
            "- Format all web sources as clickable Markdown links `[Title](https://...)`.\n"
        )
    )
    
    # Keep recent conversation history within a token limit
    recent_messages = trim_messages(
        state["messages"],
        max_tokens=2000,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        include_system=False
    )
    
    # Universal Sanitization Loop
    sanitized_messages = []
    for msg in recent_messages:
        if isinstance(msg, AIMessage):
            # Strips ALL provider-specific metadata (Groq reasoning, Gemini safety ratings)
            # Guarantees no cross-provider crashes during mid-conversation switches
            sanitized_messages.append(AIMessage(content=msg.content, tool_calls=msg.tool_calls))
        else:
            sanitized_messages.append(msg)

    # Use the universally sanitized messages
    messages = [system_message, *sanitized_messages]
    
    # Send to LLM
    response = llm_with_tools.invoke(messages)
    
    return {'messages': [response]}

#*************************************************************************************************************************************
# Nodes 2 - tool node
tool_node = ToolNode(tools)

# Memory Persistence: A MemorySaver checkpointer (an in-memory storage tool) is attached to the compiled graph, allowing the backend to save and recall conversation snapshots.
DATABASE_URL = os.getenv("DATABASE_URL")
pool = ConnectionPool(
    conninfo=DATABASE_URL,
    max_size=10,
    max_idle=240,
    check=ConnectionPool.check_connection,
    kwargs={
        "autocommit": True,
        "row_factory": dict_row,
        "prepare_threshold": 0,
    },
)

#*************************************************************************************************************************************
checkpoint = PostgresSaver(pool)
checkpoint.setup()


# Graph Node Structures:
graph = StateGraph(ChatState)

# add nodes
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

#add edges
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)# If the LLM asked for a tool, go to ToolNode; else finish
graph.add_edge("tools", "chat_node")    # Send the contents provided by Tools to LLM So that more refined output user can get

chatbot = graph.compile(checkpointer=checkpoint)    


#*************************************************************************************************************************************
# Helper function for Streamlit frontend to list all the threads in the Chatlist Sidebar
def get_all_threads():
    all_threads = set()
    for ckpt in checkpoint.list(None):
        all_threads.add(ckpt.config['configurable']['thread_id'])

    return list(all_threads)
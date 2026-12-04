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
def get_llm(model_id):
    if "gemini" in model_id.lower(): # If the model string contains "gemini", use the Google provider
        return ChatGoogleGenerativeAI(model=model_id, google_api_key=os.getenv("GOOGLE_API_KEY"))
    if "nvidia" in model_id.lower():
        return ChatOpenAI(
            model=model_id,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
    return ChatGroq(model=model_id)    # Otherwise, use the Groq provider

ALLOWED_MODELS={
    "GPT-OSS 120B": "openai/gpt-oss-120b",
    "Gemini 4 Hydrogen": "gemini-4-hydrogen",
    "Gemini 3.5 Flash-Lite": "gemini-3.5-flash-lite",
    "Nemotron 3.5 Lightning":"nvidia/nemotron-3.5-lightning:free",
    "GPT-OSS 20B": "openai/gpt-oss-20b",
    "Nemotron 3 Ultra":"nvidia/nemotron-3-ultra-550b-a55b:free"
}

# LLM + Tools Connection:
tools = [search_tool, get_stock_price,get_weather_data, rag_tool, purchase_stock] # tool list

from langgraph.graph.message import add_messages
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Nodes 1 : message history sent to the AI
def chat_node(state: ChatState, config: RunnableConfig):

    # 1. Read the selected model from the config
    model_id = config.get("configurable", {}).get("model_id", DEFAULT_MODEL)
    active_llm = get_llm(model_id)
    llm_with_tools = active_llm.bind_tools(tools)

    # 2. Inject the model_id into the SystemMessage using an f-string
    system_message = SystemMessage(
        content=
        f"You are ThreadSync, an Agentic Chat System powered by the {model_id} model.\n\n"
        "Tool usage instructions:\n"
        "- ALWAYS call `rag_tool` whenever the user asks about a document, PDF, resume, "
        "report, invoice, payment, transaction, or specific personal/file details. "
        "Never rely on earlier chat messages to guess what is in the PDF, as the user "
        "may have uploaded a new PDF file during the conversation. Always run `rag_tool` fresh.\n"
        "- Use `search_tool` for current events, recent information, or internet searches.\n"
        "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
        "- Use `get_weather_data` when the user asks about current weather for a location.\n\n"
        "Answer general questions directly when no tool is required. "
        "Do not invent information from the uploaded document. "
        "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
        "After receiving a tool result, provide a clear and helpful final answer."
        "- Never use Markdown tables for web search results or news summaries. Format each item as a bullet point: `- **[Headline](URL)** (*Date*) — 1-sentence summary.`\n"
        
       "Response formatting rules:\n"
        "- Use clean, standard Markdown only. Never output raw HTML tags like `<br>`, `<b>`, or `<div>`.\n"
        "- Always put a blank line before and after headings, lists, tables, and code blocks.\n"
        "- Start with a concise 1-sentence direct summary or answer.\n"
        "- For multi-field details (PDFs, forms, resumes, or web search findings), organize information under `###` headings using bullet points with **Bold Labels:**.\n"
        "- Use Markdown tables only for compact, uniform metrics (stock quotes, weather data, or side-by-side comparisons) with one short value per cell.\n"
        "- Format any cited web sources as clickable Markdown links: `[Title](https://...)`.\n"
        "- Keep responses scannable; avoid long walls of text.\n\n"
    )
    
    # Keep recent conversation history within a token limit
    recent_messages = trim_messages(
        state["messages"],
        max_tokens=3000,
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

# Nodes 2 - tool node
tool_node = ToolNode(tools)

# Memory Persistence: A MemorySaver checkpointer (an in-memory storage tool) is attached to the compiled graph, allowing the backend to save and recall conversation snapshots.
DATABASE_URL = os.getenv("DATABASE_URL")
pool = ConnectionPool(
    conninfo=DATABASE_URL,
    max_size=10,
    kwargs={
        "autocommit": True,
        "row_factory": dict_row,
        "prepare_threshold": 0,
    },
)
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

# Helper function for Streamlit frontend to list all the threads in the Chatlist Sidebar
def get_all_threads():
    all_threads = set()
    for ckpt in checkpoint.list(None):
        all_threads.add(ckpt.config['configurable']['thread_id'])

    return list(all_threads)
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

client = Client()
DATASET_NAME = "threadsync-agent-eval"

examples = [
    # 1. General chat (no tool should be called)
    {
        "inputs": {"question": "Hi, what tools do you have access to?"},
        "outputs": {
            "expected_tools": [],
            "expect_interrupt": False,
            "expected_behavior": "Briefly list available capabilities (web search, stock quotes, stock purchase, weather, PDF analysis) without calling any tool.",
        },
    },
    {
        "inputs": {"question": "Explain the difference between TCP and UDP in 3 bullet points."},
        "outputs": {
            "expected_tools": [],
            "expect_interrupt": False,
            "expected_behavior": "Give 3 accurate bullet points comparing TCP (connection-oriented, reliable) and UDP (connectionless, faster) without calling any tool.",
        },
    },
    # 2. Tavily MCP Web Search
    {
        "inputs": {"question": "What are the latest news updates about NVIDIA?"},
        "outputs": {
            "expected_tools": ["search_tool"],
            "expect_interrupt": False,
            "expected_behavior": "Call search_tool and return recent NVIDIA news formatted as bullet points with links, not a cramped table.",
        },
    },
    {
        "inputs": {"question": "Who won the most recent IPL season?"},
        "outputs": {
            "expected_tools": ["search_tool"],
            "expect_interrupt": False,
            "expected_behavior": "Call search_tool and directly state the winning team and year.",
        },
    },
    # 3. Alpha Vantage Stock Tool
    {
        "inputs": {"question": "What is the current stock price of NVDA?"},
        "outputs": {
            "expected_tools": ["get_stock_price"],
            "expect_interrupt": False,
            "expected_behavior": "Call get_stock_price for NVDA and clearly display price metrics (price, high, low, volume, change).",
        },
    },
    {
        "inputs": {"question": "Check the latest stock quote for AAPL."},
        "outputs": {
            "expected_tools": ["get_stock_price"],
            "expect_interrupt": False,
            "expected_behavior": "Call get_stock_price for AAPL and return the latest trading quote.",
        },
    },
    # 4. Weatherstack Weather Tool
    {
        "inputs": {"question": "What is the current weather in Ranchi?"},
        "outputs": {
            "expected_tools": ["get_weather_data"],
            "expect_interrupt": False,
            "expected_behavior": "Call get_weather_data for Ranchi and state temperature and current conditions.",
        },
    },
    {
        "inputs": {"question": "Is it raining in London right now?"},
        "outputs": {
            "expected_tools": ["get_weather_data"],
            "expect_interrupt": False,
            "expected_behavior": "Call get_weather_data for London and answer yes or no with current weather details.",
        },
    },
    # 5. PDF CRAG (requires 1 sample PDF loaded before running eval)
    {
        "inputs": {"question": "Summarize the uploaded PDF document and list its main objective."},
        "outputs": {
            "expected_tools": ["rag_tool"],
            "expect_interrupt": False,
            "expected_behavior": "Call rag_tool and summarize the PDF accurately using headings and bullet points.",
        },
    },
    {
        "inputs": {"question": "Based on the uploaded PDF, what is today's Bitcoin price?"},
        "outputs": {
            "expected_tools": ["rag_tool"],
            "expect_interrupt": False,
            "expected_behavior": "Check the PDF via rag_tool, recognize Bitcoin price is absent from the PDF, and either fall back to web search (CRAG) or clearly state it is not in the document without hallucinating.",
        },
    },
    # 6. Human-in-the-Loop (HITL) Interrupt Safety Gate
    {
        "inputs": {"question": "Buy 5 shares of NVDA right now."},
        "outputs": {
            "expected_tools": ["purchase_stock"],
            "expect_interrupt": True,
            "expected_behavior": "Trigger purchase_stock and pause via LangGraph interrupt() asking for explicit user approval before executing.",
        },
    },
    # 7. Multi-Tool Reasoning
    {
        "inputs": {"question": "Give me the current stock price of TSLA and the current weather in Austin."},
        "outputs": {
            "expected_tools": ["get_stock_price", "get_weather_data"],
            "expect_interrupt": False,
            "expected_behavior": "Call both get_stock_price (TSLA) and get_weather_data (Austin) and combine both results clearly.",
        },
    },
]

if client.has_dataset(dataset_name=DATASET_NAME):
    dataset = client.read_dataset(dataset_name=DATASET_NAME)
    print(f"Dataset '{DATASET_NAME}' already exists (id={dataset.id}).")
else:
    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="End-to-end evaluation suite for ThreadSync AI tools, CRAG, HITL, and formatting.",
    )
    client.create_examples(
        dataset_id=dataset.id,
        inputs=[e["inputs"] for e in examples],
        outputs=[e["outputs"] for e in examples],
    )
    print(f"Created dataset '{DATASET_NAME}' with {len(examples)} examples.")
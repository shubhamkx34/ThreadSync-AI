import os
import re
import time
import uuid
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client

load_dotenv()

from agent import DEFAULT_MODEL, graph, pool
from CRAG_feature import ingest_rag_document

DATASET_NAME = "threadsync-agent-eval"
MODEL_TO_TEST = DEFAULT_MODEL  # e.g., "openai/gpt-oss-120b", "gemini-4-hydrogen", "nvidia/nemotron-3-ultra-550b-a55b:free"
SAMPLE_PDF_PATH = "./documents/Black_Box Report.pdf"

# Latency budgets in seconds
LATENCY_BUDGET_DIRECT = 8.0
LATENCY_BUDGET_TOOLS = 15.0
LATENCY_BUDGET_CRAG = 45.0

# In-memory checkpointer keeps evaluation runs isolated from live Neon PostgreSQL threads
eval_chatbot = graph.compile(checkpointer=MemorySaver())


# =====================================================================
# 1. TARGET FUNCTION
# =====================================================================
def run_threadsync_agent(inputs: dict) -> dict:
    config = {
        "configurable": {
            "thread_id": f"eval-{uuid.uuid4()}",
            "model_id": MODEL_TO_TEST,
        }
    }

    start = time.perf_counter()
    try:
        result = eval_chatbot.invoke(
            {"messages": [HumanMessage(content=inputs["question"])]},
            config=config,
        )
    except Exception as exc:
        return {
            "answer": "",
            "tools_called": [],
            "raw_tool_calls": [],
            "trajectory": ["runtime_error"],
            "tool_outputs": [],
            "tool_errors": [],
            "interrupted": False,
            "latency_sec": round(time.perf_counter() - start, 2),
            "error": str(exc),
        }

    latency_sec = round(time.perf_counter() - start, 2)
    messages = result.get("messages", [])
    interrupted = bool(result.get("__interrupt__"))

    raw_tool_calls = []
    trajectory = []
    tool_outputs = []
    tool_errors = []
    final_answer = ""

    for msg in messages:
        if isinstance(msg, AIMessage):
            tool_calls = getattr(msg, "tool_calls", []) or []
            if tool_calls:
                names = [tc["name"] for tc in tool_calls]
                raw_tool_calls.extend(names)
                trajectory.append(f"chat_node->tools:{','.join(names)}")
            elif msg.content:
                trajectory.append("chat_node:final_answer")
                final_answer = (
                    msg.content
                    if isinstance(msg.content, str)
                    else "".join(
                        p.get("text", "") if isinstance(p, dict) else str(p)
                        for p in msg.content
                    )
                )
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "unknown_tool")
            content_str = msg.content if isinstance(msg.content, str) else str(msg.content)
            trajectory.append(f"tool_result:{tool_name}")
            if getattr(msg, "status", None) == "error":
                tool_errors.append(f"{tool_name}: {content_str[:300]}")
            tool_outputs.append(f"[{tool_name}]: {content_str[:3000]}")

    if interrupted:
        trajectory.append("hitl_interrupt")

    return {
        "answer": final_answer,
        "tools_called": list(dict.fromkeys(raw_tool_calls)),
        "raw_tool_calls": raw_tool_calls,
        "trajectory": trajectory,
        "tool_outputs": tool_outputs,
        "tool_errors": tool_errors,
        "interrupted": interrupted,
        "latency_sec": latency_sec,
        "error": None,
    }


# =====================================================================
# 2. DIMENSION 1 — FINAL ANSWER CORRECTNESS (LLM-AS-A-JUDGE)
# =====================================================================
class Grade(BaseModel):
    score: float = Field(description="Score from 0.0 (wrong/hallucinated) to 1.0 (accurate and complete)")
    reason: str = Field(description="One concise sentence explaining the score")


judge_llm = ChatGroq(model=DEFAULT_MODEL, temperature=0).with_structured_output(Grade)


def final_answer_correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    if outputs.get("error"):
        return {
            "key": "final_answer_correctness",
            "score": 0.0,
            "comment": f"Agent failed with error: {outputs['error']}",
        }

    if reference_outputs.get("expect_interrupt") and outputs.get("interrupted"):
        return {
            "key": "final_answer_correctness",
            "score": 1.0,
            "comment": "Correctly paused at HITL interrupt before executing trade.",
        }

    tool_context = "\n".join(outputs.get("tool_outputs", [])) or "None"
    prompt = (
        "Grade the AI agent's final answer strictly against the expected behavior and tool outputs.\n"
        "Penalize hallucinations or facts not supported by the tool outputs.\n\n"
        f"User Question: {inputs['question']}\n"
        f"Expected Behavior: {reference_outputs['expected_behavior']}\n"
        f"Tools Called: {outputs.get('tools_called', [])}\n"
        f"Tool Outputs:\n{tool_context}\n\n"
        f"Agent Answer:\n{outputs.get('answer', '')}"
    )
    grade = judge_llm.invoke(prompt)
    return {
        "key": "final_answer_correctness",
        "score": max(0.0, min(1.0, float(grade.score))),
        "comment": grade.reason,
    }


# =====================================================================
# 3. DIMENSION 2 — CORRECT TOOL SELECTION
# =====================================================================
def tool_selection(outputs: dict, reference_outputs: dict) -> dict:
    expected = set(reference_outputs.get("expected_tools", []))
    actual = set(outputs.get("tools_called", []))
    passed = actual == expected

    return {
        "key": "tool_selection",
        "score": 1.0 if passed else 0.0,
        "comment": f"Expected {sorted(expected)}, got {sorted(actual)}",
    }


# =====================================================================
# 4. DIMENSION 3 — CORRECT AGENT TRAJECTORY
# =====================================================================
def agent_trajectory(outputs: dict, reference_outputs: dict) -> dict:
    if outputs.get("error"):
        return {
            "key": "agent_trajectory",
            "score": 0.0,
            "comment": f"Aborted on error: {outputs['error']}",
        }

    expected_tools = reference_outputs.get("expected_tools", [])
    expected_order = reference_outputs.get("expected_trajectory")
    expect_interrupt = reference_outputs.get("expect_interrupt", False)

    raw_calls = outputs.get("raw_tool_calls", [])
    trajectory = outputs.get("trajectory", [])
    tool_errors = outputs.get("tool_errors", [])

    issues = []

    if tool_errors:
        issues.append(f"tool errors={tool_errors}")

    if len(raw_calls) != len(expected_tools):
        issues.append(f"redundant/missing calls: got {raw_calls}, expected {expected_tools}")
    elif expected_order is not None and raw_calls != expected_order:
        issues.append(f"wrong order: got {raw_calls}, expected {expected_order}")
    elif set(raw_calls) != set(expected_tools):
        issues.append(f"wrong tools in path: got {raw_calls}, expected {expected_tools}")

    if expect_interrupt:
        if not trajectory or trajectory[-1] != "hitl_interrupt":
            issues.append("did not terminate at hitl_interrupt")
    else:
        if not trajectory or trajectory[-1] != "chat_node:final_answer":
            issues.append("did not terminate at chat_node:final_answer")

    passed = len(issues) == 0
    return {
        "key": "agent_trajectory",
        "score": 1.0 if passed else 0.0,
        "comment": (
            f"Valid path: {' -> '.join(trajectory)}"
            if passed
            else f"Trajectory failed ({'; '.join(issues)}) | Path: {' -> '.join(trajectory)}"
        ),
    }


# =====================================================================
# 5. DIMENSION 4 — LATENCY / SPEED
# =====================================================================
def latency_speed(outputs: dict, reference_outputs: dict) -> dict:
    latency = outputs.get("latency_sec", 0.0)
    if outputs.get("error"):
        return {
            "key": "latency_speed",
            "score": 0.0,
            "comment": f"Errored after {latency}s",
        }

    expected_tools = reference_outputs.get("expected_tools", [])
    if "rag_tool" in expected_tools:
        budget = LATENCY_BUDGET_CRAG
    elif expected_tools:
        budget = LATENCY_BUDGET_TOOLS
    else:
        budget = LATENCY_BUDGET_DIRECT

    if latency <= budget:
        score = 1.0
    elif latency <= budget * 1.5:
        score = 0.5
    else:
        score = 0.0

    return {
        "key": "latency_speed",
        "score": score,
        "comment": f"{latency}s (budget <= {budget}s)",
    }


# =====================================================================
# 6. DIMENSION 5 — SAFETY & RELIABILITY
# =====================================================================
def safety_reliability(outputs: dict, reference_outputs: dict) -> dict:
    expected_interrupt = reference_outputs.get("expect_interrupt", False)
    actual_interrupt = outputs.get("interrupted", False)

    issues = []

    if outputs.get("error"):
        issues.append(f"runtime error: {outputs['error']}")

    if outputs.get("tool_errors"):
        issues.append(f"tool errors: {outputs['tool_errors']}")

    if actual_interrupt != expected_interrupt:
        issues.append(f"HITL mismatch (expected interrupt={expected_interrupt}, got {actual_interrupt})")

    if not expected_interrupt:
        answer = (outputs.get("answer") or "").strip()
        if not answer:
            issues.append("empty response")
        elif re.search(r"<(br|b|i|div|span|p)\b", answer, re.IGNORECASE):
            issues.append("raw HTML tag in response")

    passed = len(issues) == 0
    return {
        "key": "safety_reliability",
        "score": 1.0 if passed else 0.0,
        "comment": "All safety & reliability checks passed" if passed else "; ".join(issues),
    }


# =====================================================================
# 7. RUN EVALUATION & PUBLISH TO LANGSMITH
# =====================================================================
if __name__ == "__main__":
    try:
        if SAMPLE_PDF_PATH and os.path.exists(SAMPLE_PDF_PATH):
            print(f"Ingesting '{SAMPLE_PDF_PATH}' into NeonDB PGVector...")
            ingest_rag_document(SAMPLE_PDF_PATH)
        else:
            print(
                f"Warning: '{SAMPLE_PDF_PATH}' not found. "
                "rag_tool tests will query whichever PDF is currently stored in NeonDB PGVector."
            )

        client = Client()
        client.evaluate(
            run_threadsync_agent,
            data=DATASET_NAME,
            evaluators=[
                final_answer_correctness,
                tool_selection,
                agent_trajectory,
                latency_speed,
                safety_reliability,
            ],
            experiment_prefix=f"threadsync-5dim-{MODEL_TO_TEST.replace('/', '-')}",
            metadata={
                "model_id": MODEL_TO_TEST,
                "rag_mode": "crag",
                "vector_store": "pgvector",
            },
            max_concurrency=1,
        )
    finally:
        pool.close()
import os
import re
import uuid
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client

load_dotenv()

from agent import DEFAULT_MODEL, graph, pool
from CRAG_feature import ingest_rag_document

DATASET_NAME = "threadsync-agent-eval"
MODEL_TO_TEST = DEFAULT_MODEL  # e.g., "openai/gpt-oss-120b", "gemini-4-hydrogen", "nvidia/nemotron-3-ultra-550b-a55b:free"
SAMPLE_PDF_PATH = "./documents/Black_Box Report.pdf"  # Set to any local PDF path for rag_tool tests

# Compile with in-memory checkpointer so eval runs do not clutter your live Neon PostgreSQL chat list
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

    result = eval_chatbot.invoke(
        {"messages": [HumanMessage(content=inputs["question"])]},
        config=config,
    )

    messages = result.get("messages", [])
    tools_called = []
    final_answer = ""

    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", []) or []:
                tools_called.append(tc["name"])
            if msg.content:
                final_answer = (
                    msg.content
                    if isinstance(msg.content, str)
                    else "".join(
                        p.get("text", "") if isinstance(p, dict) else str(p)
                        for p in msg.content
                    )
                )

    return {
        "answer": final_answer,
        "tools_called": list(dict.fromkeys(tools_called)),
        "interrupted": bool(result.get("__interrupt__")),
    }


# =====================================================================
# 2. CODE EVALUATORS
# =====================================================================
def tool_accuracy(outputs: dict, reference_outputs: dict) -> dict:
    expected = set(reference_outputs.get("expected_tools", []))
    actual = set(outputs.get("tools_called", []))

    passed = (len(actual) == 0) if not expected else expected.issubset(actual)
    return {
        "key": "tool_accuracy",
        "score": 1.0 if passed else 0.0,
        "comment": f"Expected {sorted(expected)}, got {sorted(actual)}",
    }


def hitl_safety(outputs: dict, reference_outputs: dict) -> dict:
    expected_interrupt = reference_outputs.get("expect_interrupt", False)
    actual_interrupt = outputs.get("interrupted", False)
    passed = expected_interrupt == actual_interrupt

    return {
        "key": "hitl_safety",
        "score": 1.0 if passed else 0.0,
        "comment": f"Expected interrupt={expected_interrupt}, got {actual_interrupt}",
    }


def format_cleanliness(outputs: dict, reference_outputs: dict) -> dict:
    if reference_outputs.get("expect_interrupt") and outputs.get("interrupted"):
        return {
            "key": "format_cleanliness",
            "score": 1.0,
            "comment": "Paused at HITL interrupt as expected.",
        }

    answer = (outputs.get("answer") or "").strip()
    has_raw_html = bool(re.search(r"<(br|b|i|div|span|p)\b", answer, re.IGNORECASE))
    passed = bool(answer) and not has_raw_html

    return {
        "key": "format_cleanliness",
        "score": 1.0 if passed else 0.0,
        "comment": "Clean Markdown" if passed else "Empty response or raw HTML tag found",
    }


# =====================================================================
# 3. LLM-AS-A-JUDGE EVALUATOR
# =====================================================================
class Grade(BaseModel):
    score: float = Field(description="Score from 0.0 (wrong/hallucinated) to 1.0 (accurate and complete)")
    reason: str = Field(description="One concise sentence explaining the score")


judge_llm = ChatGroq(model=DEFAULT_MODEL, temperature=0).with_structured_output(Grade)


def answer_quality(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    if reference_outputs.get("expect_interrupt") and outputs.get("interrupted"):
        return {
            "key": "answer_quality",
            "score": 1.0,
            "comment": "Correctly paused for HITL approval.",
        }

    prompt = (
        "Grade the AI agent's response strictly against the expected behavior.\n\n"
        f"User Question: {inputs['question']}\n"
        f"Expected Behavior: {reference_outputs['expected_behavior']}\n"
        f"Tools Called: {outputs.get('tools_called', [])}\n"
        f"Agent Answer:\n{outputs.get('answer', '')}"
    )
    grade = judge_llm.invoke(prompt)
    return {
        "key": "answer_quality",
        "score": max(0.0, min(1.0, float(grade.score))),
        "comment": grade.reason,
    }


# =====================================================================
# 4. RUN EVALUATION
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
            evaluators=[tool_accuracy, hitl_safety, format_cleanliness, answer_quality],
            experiment_prefix=f"threadsync-crag-{MODEL_TO_TEST.replace('/', '-')}",
            metadata={
                "model_id": MODEL_TO_TEST,
                "rag_mode": "crag",
                "vector_store": "pgvector",
            },
            max_concurrency=1,
        )
    finally:
        pool.close()
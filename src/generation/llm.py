
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


def generate_answer(
    question,
    context,
    num_predict=150,
    num_ctx=2048
):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context.strip():
        raise ValueError("Retrieved context cannot be empty.")

    prompt = f"""
You are an intelligent assistant using a RAG system.

Answer using ONLY the information in the context.
Be clear, direct, and concise.
Do not invent facts.

If the answer is unavailable, say:
"I cannot find the answer in the provided documents."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    start_time = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.2,
                "num_predict": num_predict,
                "num_ctx": num_ctx
            }
        },
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    generation_time = time.perf_counter() - start_time

    return {
        "answer": result.get("response", "").strip(),
        "generation_time": generation_time,
        "model": MODEL_NAME,
        "generated_tokens": result.get("eval_count", 0),
        "tokens_per_second": (
            result.get("eval_count", 0) /
            (result.get("eval_duration", 1) / 1_000_000_000)
            if result.get("eval_duration", 0) > 0
            else 0
        )
    }

import os
from dotenv import load_dotenv

load_dotenv()


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("LLM_MODEL", "gemini-2.0-flash"), temperature=0.2
        )
    from langchain_groq import ChatGroq
    return ChatGroq(
        model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"), temperature=0.2
    )


import json


def _as_text(content) -> str:
    if isinstance(content, list):
        return "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return str(content)


def ask_structured(schema, prompt: str, retries: int = 3):
    """Model-agnostic structured output: ask for JSON, parse, validate, retry."""
    llm = get_llm()
    full = (
        f"{prompt}\n\nRespond with ONLY one valid JSON object that follows this "
        f"JSON schema. No markdown fences, no commentary.\n"
        f"{json.dumps(schema.model_json_schema())}"
    )
    last_err = None
    for _ in range(retries):
        raw = _as_text(llm.invoke(full).content)
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            return schema.model_validate_json(raw[start:end])
        except Exception as e:  # bad JSON -> retry
            last_err = e
            full += f"\n\nYour previous reply was invalid ({e}). Return ONLY the JSON object."
    raise RuntimeError(f"Model failed to return valid JSON: {last_err}")

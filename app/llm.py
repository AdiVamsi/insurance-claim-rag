import json
from typing import Any

from openai import OpenAI

from .config import get_settings


_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        s = get_settings()
        kwargs: dict[str, Any] = {"api_key": s.openai_api_key or "missing"}
        if s.openai_base_url:
            kwargs["base_url"] = s.openai_base_url
        _client = OpenAI(**kwargs)
    return _client


def chat_json(system: str, user: str, *, temperature: float = 0.0) -> dict:
    """Call the chat model and parse a JSON object response.

    Uses response_format=json_object so providers that honor it (OpenAI, vLLM,
    recent Ollama) return strict JSON. We still wrap json.loads in a try because
    a misbehaving local model can drift; in that case we surface a parse error
    upstream so guardrails can refuse rather than fabricate.
    """
    s = get_settings()
    client = _get_client()
    resp = client.chat.completions.create(
        model=s.openai_model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned non-JSON: {content[:200]}") from exc


def chat_text(system: str, user: str, *, temperature: float = 0.0) -> str:
    s = get_settings()
    client = _get_client()
    resp = client.chat.completions.create(
        model=s.openai_model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content or ""

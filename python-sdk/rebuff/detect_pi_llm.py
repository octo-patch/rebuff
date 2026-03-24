from typing import Dict

from openai import OpenAI

from rebuff.detect_pi_openai import render_prompt_for_pi_detection


# MiniMax API base URL (OpenAI-compatible)
MINIMAX_BASE_URL = "https://api.minimax.io/v1"

# Supported LLM providers and their default models
PROVIDER_DEFAULTS = {
    "openai": "gpt-3.5-turbo",
    "minimax": "MiniMax-M2.5",
}


def call_llm_to_detect_pi(
    prompt_to_detect_pi: str,
    model: str,
    api_key: str,
    provider: str = "openai",
) -> Dict:
    """
    Use a chat-completions LLM to score whether a user input contains
    a prompt injection attack.

    Supports multiple providers via OpenAI-compatible APIs.

    Args:
        prompt_to_detect_pi: The rendered prompt for PI detection.
        model: Model identifier (e.g. "gpt-3.5-turbo", "MiniMax-M2.5").
        api_key: API key for the chosen provider.
        provider: LLM provider name ("openai" or "minimax").

    Returns:
        Dict with key "completion" containing the model's score string.
    """
    provider = provider.lower()

    if provider == "minimax":
        client = OpenAI(api_key=api_key, base_url=MINIMAX_BASE_URL)
    elif provider == "openai":
        client = OpenAI(api_key=api_key)
    else:
        raise ValueError(
            f"Unsupported LLM provider: {provider!r}. "
            f"Supported providers: {', '.join(PROVIDER_DEFAULTS)}"
        )

    kwargs: Dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_to_detect_pi}],
    }

    # MiniMax requires temperature in (0.0, 1.0]
    if provider == "minimax":
        kwargs["temperature"] = 0.01

    completion = client.chat.completions.create(**kwargs)

    if len(completion.choices) == 0:
        raise Exception("server error: no choices returned")

    content = completion.choices[0].message.content
    if content is None:
        raise Exception("server error: empty response content")

    # Strip thinking tags that some models (e.g. MiniMax-M2.5) may include
    import re

    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    return {"completion": content}


def detect_provider(api_key: str | None, minimax_api_key: str | None) -> str:
    """Auto-detect provider based on which API key is available."""
    if minimax_api_key:
        return "minimax"
    if api_key:
        return "openai"
    raise ValueError("No API key provided. Set openai_apikey or minimax_apikey.")

"""Thin HTTP client for Gemini and compatible model APIs (stdlib only)."""

from __future__ import annotations

import json
from typing import Optional
from urllib import error as urlerror
from urllib import request as urlrequest

from config import CONFIG, DEFAULT_MODELS, BotConfig

OPENAI_COMPAT_URLS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}


class LLMUnavailableError(RuntimeError):
    """Raised when no key is set or an upstream model call fails."""


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urlrequest.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        snippet = ""
        try:
            snippet = exc.read().decode("utf-8")[:240]
        except Exception:
            pass
        raise LLMUnavailableError(f"HTTP {exc.code} from {url}: {snippet}") from exc
    except Exception as exc:
        raise LLMUnavailableError(f"Call to {url} failed: {exc}") from exc


def _call_gemini(prompt: str, system: Optional[str], model: str, api_key: str, max_tokens: int, temperature: float, timeout: float) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload: dict = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "responseMimeType": "application/json",
        },
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    data = _post_json(url, payload, {}, timeout)
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMUnavailableError(f"Unexpected Gemini response: {exc}") from exc


def _call_openai_compat(provider: str, prompt: str, system: Optional[str], model: str, api_key: str, max_tokens: int, temperature: float, timeout: float, app_title: str) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    headers = {"Authorization": f"Bearer {api_key}"}
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://magicpin.in"
        headers["X-Title"] = app_title

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = _post_json(OPENAI_COMPAT_URLS[provider], payload, headers, timeout)
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMUnavailableError(f"Unexpected {provider} response: {exc}") from exc


def _call_anthropic(prompt: str, system: Optional[str], model: str, api_key: str, max_tokens: int, temperature: float, timeout: float) -> str:
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    payload: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        payload["system"] = system
    data = _post_json("https://api.anthropic.com/v1/messages", payload, headers, timeout)
    try:
        return data["content"][0]["text"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMUnavailableError(f"Unexpected Anthropic response: {exc}") from exc


def _call_ollama(prompt: str, system: Optional[str], model: str, base_url: str, max_tokens: int, temperature: float, timeout: float) -> str:
    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    payload = {
        "model": model,
        "prompt": full_prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    data = _post_json(f"{base_url}/api/generate", payload, {}, timeout)
    text = data.get("response", "").strip()
    if not text:
        raise LLMUnavailableError("Empty response from Ollama")
    return text


def generate_text(
    prompt: str,
    system: Optional[str] = None,
    *,
    config: BotConfig = CONFIG,
    max_tokens: int = 600,
    temperature: float = 0.0,
) -> str:
    provider = config.effective_provider
    if provider == "fallback":
        raise LLMUnavailableError("No API key configured; falling back to templates")

    model = config.llm_model or DEFAULT_MODELS.get(provider, "gemini-2.5-flash")
    api_key = config.api_key_for(provider)
    timeout = config.llm_timeout_seconds

    if provider == "gemini":
        return _call_gemini(prompt, system, model, api_key, max_tokens, temperature, timeout)
    if provider in OPENAI_COMPAT_URLS:
        return _call_openai_compat(provider, prompt, system, model, api_key, max_tokens, temperature, timeout, config.team_name)
    if provider == "anthropic":
        return _call_anthropic(prompt, system, model, api_key, max_tokens, temperature, timeout)
    if provider == "ollama":
        return _call_ollama(prompt, system, model, config.ollama_url, max_tokens, temperature, timeout)

    raise LLMUnavailableError(f"Unsupported provider: {provider}")

"""Thin HTTP client for Gemini and compatible model APIs (stdlib only)."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional
from urllib import error as urlerror
from urllib import request as urlrequest

from config import CONFIG, DEFAULT_MODELS, BotConfig

logger = logging.getLogger("sajal_studio.llm")

OPENAI_COMPAT_URLS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}

RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
GEMINI_MODEL_FALLBACKS = ("gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite")

# Lightweight runtime status for post-deploy verification (never stores keys or prompts).
LAST_LLM_STATUS: dict = {
    "last_source": "none",
    "last_provider": None,
    "last_model": None,
    "last_latency_ms": None,
    "last_error": None,
    "success_count": 0,
    "failure_count": 0,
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
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            with urlrequest.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as exc:
            snippet = ""
            try:
                snippet = exc.read().decode("utf-8")[:320]
            except Exception:
                pass
            last_exc = LLMUnavailableError(f"HTTP {exc.code}: {snippet}")
            if exc.code in RETRYABLE_HTTP_CODES and attempt == 0:
                logger.warning("Transient HTTP %s from LLM API, retrying once", exc.code)
                time.sleep(0.8)
                continue
            raise last_exc from exc
        except Exception as exc:
            last_exc = LLMUnavailableError(f"Request error: {exc}")
            if attempt == 0:
                logger.warning("LLM request failed (%s), retrying once", exc)
                time.sleep(0.8)
                continue
            raise last_exc from exc
    raise last_exc or LLMUnavailableError("LLM request failed")


def _extract_gemini_text(data: dict) -> str:
    try:
        candidates = data["candidates"]
        parts = candidates[0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if not text:
            finish = candidates[0].get("finishReason")
            raise LLMUnavailableError(f"Empty Gemini output (finishReason={finish})")
        return text
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMUnavailableError(f"Unexpected Gemini response: {exc}") from exc


def _call_gemini_once(
    prompt: str,
    system: Optional[str],
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    use_thinking_budget: bool,
) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    gen_config: dict = {
        "temperature": temperature,
        "maxOutputTokens": max(max_tokens, 1536),
        "responseMimeType": "application/json",
    }
    if use_thinking_budget and (model.startswith("gemini-2.5") or model.startswith("gemini-3")):
        gen_config["thinkingConfig"] = {"thinkingBudget": 0}

    payload: dict = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    data = _post_json(url, payload, {}, timeout)
    return _extract_gemini_text(data)


def _call_gemini(
    prompt: str,
    system: Optional[str],
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> tuple[str, str]:
    models_to_try = [model]
    for alt in GEMINI_MODEL_FALLBACKS:
        if alt not in models_to_try:
            models_to_try.append(alt)

    last_err: Optional[Exception] = None
    idx = 0
    while idx < len(models_to_try):
        candidate_model = models_to_try[idx]
        idx += 1
        try:
            text = _call_gemini_once(
                prompt, system, candidate_model, api_key, max_tokens, temperature, timeout,
                use_thinking_budget=True,
            )
            return text, candidate_model
        except LLMUnavailableError as exc:
            err_text = str(exc)
            last_err = exc
            # Retry without thinkingConfig if the model doesn't accept that field.
            if "thinkingConfig" in err_text or "thinking_budget" in err_text or "thinking" in err_text.lower() or "Unknown name" in err_text:
                logger.warning("Retrying %s without thinkingConfig", candidate_model)
                try:
                    text = _call_gemini_once(
                        prompt, system, candidate_model, api_key, max_tokens, temperature, timeout,
                        use_thinking_budget=False,
                    )
                    return text, candidate_model
                except LLMUnavailableError as retry_exc:
                    last_err = retry_exc
                    err_text = str(retry_exc)
            if "HTTP 404" in err_text or "not found" in err_text.lower() or "no longer available" in err_text.lower():
                # Honor any replacement model suggested by the API error message.
                for suggested in re.findall(r"models/(gemini-[a-zA-Z0-9._-]+)", err_text):
                    if suggested not in models_to_try:
                        models_to_try.append(suggested)
                logger.warning("Gemini model %s unavailable (%s); trying next model", candidate_model, err_text)
                continue
            raise last_err
    raise last_err or LLMUnavailableError("All Gemini models failed")


def _call_openai_compat(
    provider: str,
    prompt: str,
    system: Optional[str],
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    app_title: str,
) -> str:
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


def _call_anthropic(
    prompt: str,
    system: Optional[str],
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> str:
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


def _call_ollama(
    prompt: str,
    system: Optional[str],
    model: str,
    base_url: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> str:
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
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> str:
    provider = config.effective_provider
    if provider == "fallback":
        LAST_LLM_STATUS.update(
            last_source="template_no_key",
            last_provider="fallback",
            last_model=None,
            last_latency_ms=0,
            last_error="No API key configured",
        )
        raise LLMUnavailableError("No API key configured; falling back to templates")

    model = config.llm_model or DEFAULT_MODELS.get(provider, "gemini-3.8-flash")
    api_key = config.api_key_for(provider)
    timeout = config.llm_timeout_seconds
    started = time.time()
    used_model = model

    try:
        if provider == "gemini":
            output, used_model = _call_gemini(prompt, system, model, api_key, max_tokens, temperature, timeout)
        elif provider in OPENAI_COMPAT_URLS:
            output = _call_openai_compat(provider, prompt, system, model, api_key, max_tokens, temperature, timeout, config.team_name)
        elif provider == "anthropic":
            output = _call_anthropic(prompt, system, model, api_key, max_tokens, temperature, timeout)
        elif provider == "ollama":
            output = _call_ollama(prompt, system, model, config.ollama_url, max_tokens, temperature, timeout)
        else:
            raise LLMUnavailableError(f"Unsupported provider: {provider}")

        latency_ms = int((time.time() - started) * 1000)
        LAST_LLM_STATUS.update(
            last_source="llm",
            last_provider=provider,
            last_model=used_model,
            last_latency_ms=latency_ms,
            last_error=None,
            success_count=LAST_LLM_STATUS["success_count"] + 1,
        )
        logger.info("LLM success provider=%s model=%s latency_ms=%d chars=%d", provider, used_model, latency_ms, len(output))
        return output
    except LLMUnavailableError as exc:
        latency_ms = int((time.time() - started) * 1000)
        LAST_LLM_STATUS.update(
            last_source="template_fallback",
            last_provider=provider,
            last_model=model,
            last_latency_ms=latency_ms,
            last_error=str(exc)[:240],
            failure_count=LAST_LLM_STATUS["failure_count"] + 1,
        )
        logger.error("LLM failed provider=%s model=%s latency_ms=%d error=%s", provider, model, latency_ms, exc)
        raise

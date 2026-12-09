"""Optional, import-safe text generation for CogniOS.

Provider SDKs are deliberately imported only while handling a request.  This
keeps telemetry, rule diagnosis, and other offline paths usable when none of
the optional LLM dependencies are installed.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import os
import time
from typing import Callable, Iterable, Optional, Union
from urllib import request as urllib_request


DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GEMINI_MODEL = "gemma-4-26b-a4b-it"
DEFAULT_OLLAMA_MODEL = "gemma2:2b"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
SUPPORTED_PROVIDERS = ("groq", "gemini", "ollama")

Fallback = Union[str, Callable[[str], Optional[str]], None]


def _setting(config_module, *names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value is None and config_module is not None:
            value = getattr(config_module, name, None)
        if value is not None and str(value).strip():
            return str(value).strip()
    return default


def _valid_key(value: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned or cleaned.lower() in {
        "your_groq_api_key_here",
        "your_gemini_api_key_here",
        "your_api_key_here",
    }:
        return ""
    return cleaned


def _provider_order(values: Optional[Iterable[str]]) -> tuple[str, ...]:
    selected = values or SUPPORTED_PROVIDERS
    ordered: list[str] = []
    for value in selected:
        name = str(value).strip().lower()
        if name in SUPPORTED_PROVIDERS and name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def _ollama_url(value: str) -> str:
    cleaned = str(value or "").strip() or DEFAULT_OLLAMA_URL
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    return cleaned.rstrip("/") if cleaned.endswith("/api/generate") else f"{cleaned.rstrip('/')}/api/generate"


@dataclass(frozen=True)
class LLMConfig:
    """Resolved provider credentials, models, order, and request timeout."""

    groq_api_key: str = ""
    groq_model: str = DEFAULT_GROQ_MODEL
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_enabled: bool = False
    provider_order: tuple[str, ...] = SUPPORTED_PROVIDERS
    timeout_seconds: float = 15.0

    @classmethod
    def from_environment(
        cls,
        config_module=None,
        provider_order: Optional[Iterable[str]] = None,
        timeout_seconds: Optional[float] = None,
    ) -> "LLMConfig":
        """Resolve settings at call time so dashboard config changes take effect."""
        if config_module is not None and hasattr(config_module, "reload_config_overrides_if_changed"):
            config_module.reload_config_overrides_if_changed()

        raw_groq_model = _setting(
            config_module, "GROQ_MODEL", default=DEFAULT_GROQ_MODEL
        )
        normalize = getattr(config_module, "_normalize_groq_model", None)
        groq_model = normalize(raw_groq_model) if callable(normalize) else raw_groq_model

        timeout = timeout_seconds
        if timeout is None:
            raw_timeout = _setting(config_module, "LLM_TIMEOUT_SECONDS", default="15")
            try:
                timeout = float(raw_timeout)
            except (TypeError, ValueError):
                timeout = 15.0
        timeout = max(0.1, float(timeout))

        raw_ollama_url = _setting(
            config_module,
            "OLLAMA_URL",
            "OLLAMA_HOST",
            default=DEFAULT_OLLAMA_URL,
        )
        ollama_enabled = any(
            os.environ.get(name)
            or (config_module is not None and getattr(config_module, name, None))
            for name in ("OLLAMA_URL", "OLLAMA_HOST", "OLLAMA_MODEL")
        )
        return cls(
            groq_api_key=_valid_key(_setting(config_module, "GROQ_API_KEY")),
            groq_model=str(groq_model or DEFAULT_GROQ_MODEL).strip(),
            gemini_api_key=_valid_key(
                _setting(config_module, "GEMMA_API_KEY", "GEMINI_API_KEY", "gem_api_key")
            ),
            gemini_model=_setting(
                config_module,
                "GEMMA_MODEL",
                "GEMINI_MODEL",
                default=DEFAULT_GEMINI_MODEL,
            ),
            ollama_url=_ollama_url(raw_ollama_url),
            ollama_model=_setting(
                config_module, "OLLAMA_MODEL", default=DEFAULT_OLLAMA_MODEL
            ),
            ollama_enabled=bool(ollama_enabled),
            provider_order=_provider_order(provider_order),
            timeout_seconds=timeout,
        )


def _groq_models(configured: str) -> tuple[str, ...]:
    models: list[str] = []
    for model in (configured, DEFAULT_GROQ_MODEL, "llama-3.1-8b-instant"):
        if model and model not in models:
            models.append(model)
    return tuple(models)


def _generate_groq(
    prompt: str,
    system_prompt: str,
    config: LLMConfig,
    response_json: bool,
    temperature: float,
    max_tokens: int,
) -> Optional[str]:
    if not config.groq_api_key:
        return None
    groq_module = importlib.import_module("groq")
    client = groq_module.Groq(
        api_key=config.groq_api_key,
        timeout=config.timeout_seconds,
    )
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    last_error: Optional[Exception] = None
    for model in _groq_models(config.groq_model):
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_json:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            completion = client.chat.completions.create(**kwargs)
        except Exception as exc:
            last_error = exc
            if response_json and any(
                marker in str(exc).lower() for marker in ("response_format", "json_object")
            ):
                kwargs.pop("response_format", None)
                try:
                    completion = client.chat.completions.create(**kwargs)
                except Exception as retry_exc:
                    last_error = retry_exc
                    continue
            else:
                continue
        text = completion.choices[0].message.content
        if text and str(text).strip():
            return str(text).strip()
    if last_error:
        raise last_error
    return None


def _generate_gemini(
    prompt: str,
    system_prompt: str,
    config: LLMConfig,
    response_json: bool,
    temperature: float,
    max_tokens: int,
) -> Optional[str]:
    if not config.gemini_api_key:
        return None
    genai = importlib.import_module("google.genai")
    types = importlib.import_module("google.genai.types")
    client = genai.Client(
        api_key=config.gemini_api_key,
        http_options=types.HttpOptions(timeout=int(config.timeout_seconds * 1000)),
    )
    options = {
        "system_instruction": system_prompt or None,
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    if response_json:
        options["response_mime_type"] = "application/json"
    response = client.models.generate_content(
        model=config.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(**options),
    )
    text = getattr(response, "text", None)
    return str(text).strip() if text and str(text).strip() else None


def _generate_ollama(
    prompt: str,
    system_prompt: str,
    config: LLMConfig,
    response_json: bool,
    temperature: float,
    max_tokens: int,
) -> Optional[str]:
    if not config.ollama_enabled:
        return None
    payload = {
        "model": config.ollama_model,
        "system": system_prompt,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    if response_json:
        payload["format"] = "json"
    req = urllib_request.Request(
        config.ollama_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib_request.urlopen(req, timeout=config.timeout_seconds) as response:
        body = json.loads(response.read().decode("utf-8"))
    text = body.get("response")
    return str(text).strip() if text and str(text).strip() else None


_PROVIDER_HANDLERS = {
    "groq": _generate_groq,
    "gemini": _generate_gemini,
    "ollama": _generate_ollama,
}


def _fallback_value(fallback: Fallback, prompt: str) -> Optional[str]:
    value = fallback(prompt) if callable(fallback) else fallback
    return str(value) if value is not None else None


def generate_text(
    prompt: str,
    *,
    system_prompt: str = "",
    config: Optional[LLMConfig] = None,
    response_json: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 300,
    retries: int = 0,
    offline_fallback: Fallback = None,
) -> Optional[str]:
    """Generate text with configured providers, or return a deterministic fallback.

    Provider errors are intentionally contained: optional AI must never take down
    a telemetry or diagnosis loop.  ``offline_fallback`` may be a value or a
    callable receiving the original prompt.
    """
    request_prompt = str(prompt or "").strip()
    if not request_prompt:
        return _fallback_value(offline_fallback, request_prompt)
    resolved = config or LLMConfig.from_environment()
    attempts = max(1, int(retries) + 1)

    for provider in resolved.provider_order:
        handler = _PROVIDER_HANDLERS.get(provider)
        if handler is None:
            continue
        for attempt in range(attempts):
            try:
                text = handler(
                    request_prompt,
                    system_prompt,
                    resolved,
                    response_json,
                    float(temperature),
                    max(1, int(max_tokens)),
                )
                if text:
                    return text
                break
            except Exception:
                if attempt + 1 < attempts:
                    time.sleep(min(0.25 * (attempt + 1), 1.0))
    return _fallback_value(offline_fallback, request_prompt)


def polish_text(
    text: str,
    *,
    instruction: str = "Improve clarity and concision without changing the meaning.",
    config: Optional[LLMConfig] = None,
    offline_fallback: Fallback = None,
) -> str:
    """Polish text when an LLM is available; otherwise return the input cleanly."""
    original = str(text or "").strip()
    if not original:
        return ""
    prompt = f"{instruction.strip()}\n\nText:\n{original}" if instruction.strip() else original
    fallback: Fallback = original if offline_fallback is None else offline_fallback
    result = generate_text(prompt, config=config, offline_fallback=fallback)
    return str(result) if result is not None else original


__all__ = ["LLMConfig", "generate_text", "polish_text"]

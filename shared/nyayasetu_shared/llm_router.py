"""N-provider, N-model fallback router with strict Pydantic JSON validation."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Generic, Optional, Type, TypeVar

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel

logger = logging.getLogger("nyayasetu.llm_router")

T = TypeVar("T", bound=BaseModel)


@dataclass
class ProviderResult(Generic[T]):
    data: T
    provider: str
    model: str
    latency_ms: int


@dataclass
class MediaBlob:
    data: bytes
    mime_type: str


def _parse_csv_env(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _extract_json_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _schema_instruction(schema_cls: Type[BaseModel]) -> str:
    schema_json = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
    return (
        "Return ONLY valid JSON matching this exact JSON Schema (no markdown, no extra keys):\n"
        f"{schema_json}"
    )


class LLMFallbackRouter:
    """Cascades across Gemini models -> Groq -> OpenRouter -> local Ollama with Pydantic enforcement."""

    def __init__(self) -> None:
        self.gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "").rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:4b")
        self.strict_local_privacy = os.getenv("STRICT_LOCAL_PRIVACY", "false").lower() == "true"

        self.text_models = _parse_csv_env(
            "GEMINI_TEXT_MODELS",
            "gemini-3.5-flash-lite,gemini-flash-lite-latest,gemini-3.5-flash,gemini-3.8-flash",
        )
        self.multimodal_models = _parse_csv_env(
            "GEMINI_MULTIMODAL_MODELS",
            "gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.8-flash",
        )
        self.audio_models = _parse_csv_env(
            "GEMINI_AUDIO_MODELS",
            "gemini-3.5-transcribe,gemini-3.5-flash-lite,gemini-3.5-flash",
        )
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", "google/gemma-3-27b-it:free")

    async def generate_structured(
        self,
        *,
        prompt: str,
        system_instruction: str,
        schema_cls: Type[T],
        modality: str = "text",
        media: Optional[list[MediaBlob]] = None,
        allow_external: bool = True,
        temperature: float = 0.2,
    ) -> ProviderResult[T]:
        errors: list[str] = []
        external_allowed = allow_external and not self.strict_local_privacy

        # 1. Core Provider: Gemini (multi-model cascade)
        if external_allowed and self.gemini_api_key:
            model_list = (
                self.audio_models
                if modality == "audio"
                else self.multimodal_models
                if media
                else self.text_models
            )
            client = genai.Client(
                api_key=self.gemini_api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
            contents: list[Any] = [prompt]
            if media:
                for blob in media:
                    contents.append(types.Part.from_bytes(data=blob.data, mime_type=blob.mime_type))

            for model_name in model_list:
                t0 = time.perf_counter()
                try:
                    response = await client.aio.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=temperature,
                            response_mime_type="application/json",
                            response_schema=schema_cls,
                        ),
                    )
                    raw_text = response.text or ""
                    parsed = schema_cls.model_validate_json(_extract_json_text(raw_text))
                    latency = int((time.perf_counter() - t0) * 1000)
                    return ProviderResult(
                        data=parsed,
                        provider="gemini",
                        model=model_name,
                        latency_ms=latency,
                    )
                except Exception as exc:  # noqa: BLE001
                    msg = f"gemini/{model_name}: {exc}"
                    logger.warning("Provider fallback triggered: %s", msg)
                    errors.append(msg)

        # 2. Text-capable OpenAI-compatible Fallbacks (Groq -> OpenRouter)
        if external_allowed and not media:
            for provider_name, url, api_key, model_name in [
                (
                    "groq",
                    "https://api.groq.com/openai/v1/chat/completions",
                    self.groq_api_key,
                    self.groq_model,
                ),
                (
                    "openrouter",
                    "https://openrouter.ai/api/v1/chat/completions",
                    self.openrouter_api_key,
                    self.openrouter_model,
                ),
            ]:
                if not api_key:
                    continue
                t0 = time.perf_counter()
                try:
                    parsed = await self._call_openai_compat(
                        url=url,
                        api_key=api_key,
                        model_name=model_name,
                        system_instruction=system_instruction,
                        prompt=prompt,
                        schema_cls=schema_cls,
                        temperature=temperature,
                    )
                    latency = int((time.perf_counter() - t0) * 1000)
                    return ProviderResult(
                        data=parsed,
                        provider=provider_name,
                        model=model_name,
                        latency_ms=latency,
                    )
                except Exception as exc:  # noqa: BLE001
                    msg = f"{provider_name}/{model_name}: {exc}"
                    logger.warning("Provider fallback triggered: %s", msg)
                    errors.append(msg)

        # 3. Local Ollama Offline Fallback (supports text + optional base64 images)
        if self.ollama_base_url and (not media or all(m.mime_type.startswith("image/") for m in media)):
            t0 = time.perf_counter()
            try:
                parsed = await self._call_ollama(
                    system_instruction=system_instruction,
                    prompt=prompt,
                    schema_cls=schema_cls,
                    media=media,
                    temperature=temperature,
                )
                latency = int((time.perf_counter() - t0) * 1000)
                return ProviderResult(
                    data=parsed,
                    provider="ollama",
                    model=self.ollama_model,
                    latency_ms=latency,
                )
            except Exception as exc:  # noqa: BLE001
                msg = f"ollama/{self.ollama_model}: {exc}"
                logger.warning("Local fallback failed: %s", msg)
                errors.append(msg)

        raise RuntimeError(
            "All configured LLM providers failed or were skipped. Details: " + " | ".join(errors)
        )

    async def _call_openai_compat(
        self,
        *,
        url: str,
        api_key: str,
        model_name: str,
        system_instruction: str,
        prompt: str,
        schema_cls: Type[T],
        temperature: float,
    ) -> T:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model_name,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": f"{system_instruction}\n\n{_schema_instruction(schema_cls)}",
                },
                {"role": "user", "content": prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        return schema_cls.model_validate_json(_extract_json_text(raw_text))

    async def _call_ollama(
        self,
        *,
        system_instruction: str,
        prompt: str,
        schema_cls: Type[T],
        media: Optional[list[MediaBlob]],
        temperature: float,
    ) -> T:
        import base64

        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if media:
            user_msg["images"] = [base64.b64encode(m.data).decode("ascii") for m in media]

        payload = {
            "model": self.ollama_model,
            "stream": False,
            "format": schema_cls.model_json_schema(),
            "options": {"temperature": temperature},
            "messages": [
                {
                    "role": "system",
                    "content": f"{system_instruction}\n\n{_schema_instruction(schema_cls)}",
                },
                user_msg,
            ],
        }
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(f"{self.ollama_base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        raw_text = data["message"]["content"]
        return schema_cls.model_validate_json(_extract_json_text(raw_text))

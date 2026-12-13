"""Gemini Developer API adapter for a single bounded text generation request."""

from __future__ import annotations

import json
from dataclasses import dataclass
from http.client import HTTPException
from urllib.request import Request, urlopen

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}"
RESPONSE_LIMIT = 64_000


class GeminiOverviewUnavailable(RuntimeError):
    """Gemini did not return a usable technical overview."""


@dataclass(frozen=True)
class GeminiReply:
    content: str


class GeminiTextModel:
    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be configured")
        self._api_key = api_key

    def invoke(self, messages: str | list[tuple[str, str]]) -> GeminiReply:
        system_parts, contents = [], []
        messages = [("user", messages)] if isinstance(messages, str) else messages
        for role, text in messages:
            part = {"text": text}
            if role == "system":
                system_parts.append(part)
            else:
                contents.append({"role": "model" if role == "assistant" else role, "parts": [part]})
        payload = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": 192,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        data = json.dumps(payload)
        if self._api_key in data:
            raise GeminiOverviewUnavailable("Gemini request contained its API key")
        request = Request(
            f"{GEMINI_ENDPOINT}:generateContent",
            data=data.encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        request.add_unredirected_header("X-Goog-Api-Key", self._api_key)
        try:
            with urlopen(request, timeout=10) as response:
                response_data = response.read(RESPONSE_LIMIT + 1)
        except (OSError, HTTPException, ValueError):
            raise GeminiOverviewUnavailable("Gemini request failed") from None
        if len(response_data) > RESPONSE_LIMIT:
            raise GeminiOverviewUnavailable("Gemini response exceeded the size limit")
        try:
            candidate = json.loads(response_data)["candidates"][0]
            if candidate["finishReason"] != "STOP":
                raise GeminiOverviewUnavailable("Gemini generation did not complete")
            parts = candidate["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        except (ValueError, AttributeError, KeyError, IndexError, TypeError):
            raise GeminiOverviewUnavailable("Gemini did not return usable text") from None
        if not text.strip():
            raise GeminiOverviewUnavailable("Gemini returned an empty overview")
        if self._api_key in text:
            raise GeminiOverviewUnavailable("Gemini response contained its API key")
        return GeminiReply(text)

"""OneRouter (Infron) client: OpenAI-compatible chat + Fish Audio text-to-speech."""

import json
import logging
import re
import time

import httpx

from . import config

log = logging.getLogger(__name__)
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    """The model provider failed after retries; the message is shown in the UI."""


def _friendly(status: int, body: str) -> str:
    if "daily limit" in body:
        return "The free models hit their daily limit (1000 requests). Try again after 01:00 Danish time."
    if "balance" in body or "credits" in body:
        return "The OneRouter account is out of credit. Ask Tech & Product to top it up."
    if status == 401:
        return "The OneRouter API key is missing or wrong."
    if status == 429:
        return "The AI provider is rate-limiting us right now. Try again in a few minutes."
    return f"The AI provider failed (HTTP {status})."


def _post(path: str, payload: dict, timeout: float, attempts: int = 4) -> httpx.Response:
    if not config.API_KEY:
        raise ProviderError("The OneRouter API key is not configured on the server.")
    last = None
    for i in range(attempts):
        try:
            r = httpx.post(
                f"{config.BASE_URL}{path}",
                json=payload,
                headers={"Authorization": f"Bearer {config.API_KEY}"},
                timeout=timeout,
            )
        except httpx.TransportError as e:
            last = ProviderError(f"Couldn't reach the AI provider ({type(e).__name__}).")
        else:
            if r.status_code < 400:
                return r
            body = r.text[:500]
            log.warning("%s %s -> %s %s", path, payload.get("model"), r.status_code, body)
            last = ProviderError(_friendly(r.status_code, body))
            if r.status_code not in RETRY_STATUS or "daily limit" in body:
                raise last
        time.sleep(min(30, 3 * 2**i))
    raise last


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def chat_json(system: str, user: str, models: list[str], max_tokens: int = 12000) -> dict:
    """Ask for a JSON object; try each model in turn. Both models always reason, so keep max_tokens high."""
    err: Exception | None = None
    for model in models:
        for _ in range(2):  # one retry on unparseable output
            try:
                r = _post(
                    "/chat/completions",
                    {
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.7,
                        "response_format": {"type": "json_object"},
                    },
                    timeout=300,
                )
                choice = r.json()["choices"][0]
                return parse_json(choice["message"].get("content") or "")
            except (ValueError, KeyError, IndexError, TypeError) as e:
                log.warning("bad JSON from %s: %s", model, e)
                err = ProviderError("The AI returned something unreadable. Try again.")
            except ProviderError as e:
                err = e
                break  # provider-level failure: move on to the next model
    raise err or ProviderError("No model available.")


def speech(text: str, voice: str) -> bytes:
    r = _post(
        "/audio/speech",
        {"model": config.TTS_MODEL, "input": text, "voice": voice, "response_format": "mp3"},
        timeout=180,
    )
    if not r.headers.get("content-type", "").startswith("audio") or len(r.content) < 500:
        raise ProviderError("The voice service returned no audio.")
    return r.content

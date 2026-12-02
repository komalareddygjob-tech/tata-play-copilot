"""llm_client.py: reliable client for the chat-completion API.

By default requests go to the offline mock_llm.post. Setting the environment
variable LLM_MODE=live sends the same payload with requests.post to the real
endpoint, reading the key from OPENROUTER_API_KEY. No key is stored in this file.
"""
import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
BASE_DELAY = 0.05
MAX_RETRIES = 3
FATAL = {
    400: "Bad request: the payload is malformed",
    401: "Unauthorized: missing or invalid Authorization header",
    404: "Not found: check the endpoint URL",
}

log = logging.getLogger(__name__)
_stats = {"rate_limited_recovered": 0}


class LLMError(RuntimeError):
    """Raised for a non-retryable HTTP status (400, 401, 404) or an unexpected status."""


def reset_stats():
    """Reset the count of rate-limited responses that were recovered from."""
    _stats["rate_limited_recovered"] = 0


def recovered_rate_limits():
    """Return how many HTTP 429 responses were recovered by retrying."""
    return _stats["rate_limited_recovered"]


def _headers():
    """Build the request headers. The Bearer token comes from the environment, or a placeholder in mock mode."""
    key = os.environ.get("OPENROUTER_API_KEY") or "offline-mock"
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _send(headers, payload):
    """Send one request: live endpoint when LLM_MODE=live, otherwise the offline mock."""
    if os.environ.get("LLM_MODE") == "live":
        import requests  # imported only when the live switch is on
        return requests.post(LIVE_URL, headers=headers, json=payload, timeout=60)
    return mock_llm.post(mock_llm.URL, headers=headers, json=payload)


def call_llm_full(messages, temperature=0.0, max_tokens=300):
    """Send messages to the chat API and return (text, finish_reason).

    Retries only on HTTP 429, at most 3 times, waiting BASE_DELAY * 2**n before
    retry n. Raises LLMError at once for 400, 401 and 404 and for any other error status.
    A finish_reason of "length" is logged as a warning, because the reply was cut off.
    """
    payload = {"model": MODEL, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    headers = _headers()
    pending_429 = 0
    for attempt in range(MAX_RETRIES + 1):
        resp = _send(headers, payload)
        if resp.status_code == 200:
            _stats["rate_limited_recovered"] += pending_429
            choice = resp.json()["choices"][0]
            if choice["finish_reason"] == "length":
                log.warning("Reply was cut off at max_tokens=%s (finish_reason=length)", max_tokens)
            return choice["message"]["content"], choice["finish_reason"]
        if resp.status_code == 429:
            pending_429 += 1
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY * 2 ** attempt)
                continue
            break
        if resp.status_code in FATAL:
            raise LLMError(f"{FATAL[resp.status_code]} (HTTP {resp.status_code})")
        raise LLMError(f"Unexpected HTTP {resp.status_code}: {resp.text}")
    raise LLMError("Rate limited (HTTP 429) after 3 retries")


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send messages to the chat API and return only the reply text."""
    text, _ = call_llm_full(messages, temperature, max_tokens)
    return text

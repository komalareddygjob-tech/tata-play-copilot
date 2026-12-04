import logging
import llm_client
from llm_client import call_llm, LLMError, recovered_rate_limits, reset_stats

logging.basicConfig(level=logging.WARNING)
llm_client.BASE_DELAY = 0  # skip the waits so the test runs fast


class FakeResp:
    """Stands in for a real HTTP response."""
    def __init__(self, status, body=None, text=""):
        self.status_code = status
        self._body = body
        self.text = text

    def json(self):
        return self._body


def ok(text, finish="stop"):
    return FakeResp(200, {"choices": [{"message": {"content": text},
                                       "finish_reason": finish}]})


def use(responses):
    """Make the client return these responses in order and count the calls."""
    calls = []
    def fake_send(headers, payload):
        calls.append(1)
        return responses[min(len(calls) - 1, len(responses) - 1)]
    llm_client._send = fake_send
    return calls


MSG = [{"role": "user", "content": "hi"}]

# 401: should fail straight away, one call only
calls = use([FakeResp(401, text="no key")])
try:
    call_llm(MSG)
    print("FAIL 401: no error raised")
except LLMError as e:
    print("PASS 401" if "Unauthorized" in str(e) and len(calls) == 1 else f"FAIL 401: {e} calls={len(calls)}")

# 404: should fail straight away, one call only
calls = use([FakeResp(404, text="no endpoint")])
try:
    call_llm(MSG)
    print("FAIL 404: no error raised")
except LLMError as e:
    print("PASS 404" if "Not found" in str(e) and len(calls) == 1 else f"FAIL 404: {e} calls={len(calls)}")

# 429 every time: 1 try + 3 retries = 4 calls, then error
calls = use([FakeResp(429, text="slow down")])
try:
    call_llm(MSG)
    print("FAIL 429 always: no error raised")
except LLMError as e:
    print("PASS 429 always" if "Rate limited" in str(e) and len(calls) == 4 else f"FAIL 429 always: calls={len(calls)}")

# 429 twice then OK: should succeed and count 2 recovered
reset_stats()
calls = use([FakeResp(429), FakeResp(429), ok("hello")])
reply = call_llm(MSG)
print("PASS 429 recovery" if reply == "hello" and recovered_rate_limits() == 2 else f"FAIL 429 recovery: {reply!r}")

# "length": should return the text and log a warning
calls = use([ok("cut off half way", finish="length")])
reply = call_llm(MSG)
print("PASS length (check the WARNING line above)" if reply == "cut off half way" else f"FAIL length: {reply!r}")

"""llm_demo.py: demonstrations (a) to (d) for llm_client.py. Run: python llm_demo.py"""
import mock_llm
from llm_client import call_llm, call_llm_full, reset_stats, recovered_rate_limits

GOOD = {"Authorization": "Bearer offline-mock", "Content-Type": "application/json"}


def msg(role, content):
    """Return one chat message dictionary."""
    return {"role": role, "content": content}


def payload(messages, max_tokens=300):
    """Return a request payload in the same shape call_llm builds."""
    return {"model": "openai/gpt-4o-mini", "messages": messages,
            "temperature": 0.0, "max_tokens": max_tokens}


def main():
    """Run the four demonstrations, resetting the mock counter before each one."""
    print("(a) Authorization and URL")
    mock_llm.reset()
    r = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"},
                      json=payload([msg("user", "Hi")]))
    print("  no Authorization header -> HTTP", r.status_code)
    mock_llm.reset()
    r = mock_llm.post("https://example.com/wrong", headers=GOOD, json=payload([msg("user", "Hi")]))
    print("  wrong URL -> HTTP", r.status_code)

    print("\n(b) max_tokens=3")
    mock_llm.reset()
    text, finish = call_llm_full([msg("user", "Describe the full refund policy in detail.")], max_tokens=3)
    print("  finish_reason:", finish, "| text:", repr(text))

    print("\n(c) memory")
    mock_llm.reset()
    print("  alone        ->", call_llm([msg("user", "What is my name?")]))
    mock_llm.reset()
    print("  with history ->", call_llm([
        msg("user", "My name is Asha."),
        msg("assistant", "Nice to meet you, Asha."),
        msg("user", "What is my name?"),
    ]))

    print("\n(d) 30 calls with retry")
    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([msg("user", f"Say hello number {i}.")])
    print("  calls to post:", mock_llm._state["calls"])
    print("  rate-limited responses recovered:", recovered_rate_limits())


if __name__ == "__main__":
    main()

"""ticket_classifier.py: Part D, Task 2. Prompt design and few-shot ticket classification."""
import csv
import os

import mock_llm
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llm_client import call_llm, recovered_rate_limits, reset_stats

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = (
    "TICKET CLASSIFIER. You are a support assistant for a satellite TV and broadband provider. "
    "Classify the customer ticket into exactly one of these labels: billing, signal, plan_change, cancellation. "
    "Respond with only the label. Do not create new labels."
)


def load_tickets():
    """Return the readable tickets from data/raw/tickets.csv (the '...' tickets are dropped)."""
    with open(os.path.join("data", "raw", "tickets.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["text"].strip() != "..."]


def load_examples():
    """Return the labelled rows from data/raw/few_shot_examples.csv."""
    with open(os.path.join("data", "raw", "few_shot_examples.csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def few_shot_system(examples):
    """Return the strong prompt followed by the examples in a 'Ticket / Label' format.

    This format is a guess until we check mock_llm.py.
    """
    keys = list(examples[0].keys())
    text_key = next(k for k in keys if k in ("text", "ticket", "ticket_text"))
    label_key = next(k for k in keys if k in ("true_category", "label", "category"))
    blocks = [f"Ticket: {ex[text_key].strip()}\nLabel: {ex[label_key].strip()}" for ex in examples]
    return STRONG + "\n\nExamples:\n" + "\n".join(blocks)


def llm_step(prompt_value):
    """Convert the prompt value to chat messages, call the client and return the reply text."""
    msgs = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(msgs)


def run(system_text, tickets):
    """Classify every ticket with one system prompt. Return (outputs, recovered rate limits)."""
    prompt = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{ticket}")])
    chain = prompt | llm_step | StrOutputParser()
    mock_llm.reset()
    reset_stats()
    outputs = [chain.invoke({"system": system_text, "ticket": t["text"]}).strip() for t in tickets]
    return outputs, recovered_rate_limits()


def score(outputs, tickets):
    """Return (valid label count, correct count, accuracy percentage)."""
    valid = sum(o in LABELS for o in outputs)
    correct = sum(o == t["true_category"] for o, t in zip(outputs, tickets))
    return valid, correct, 100 * correct / len(tickets)


def main():
    """Run the three prompts, print the scores, write outputs/ticket_classification.csv and list the misses."""
    tickets = load_tickets()
    print("readable tickets:", len(tickets))

    weak, weak_rl = run(WEAK, tickets)
    zero, zero_rl = run(STRONG, tickets)
    few, few_rl = run(few_shot_system(load_examples()), tickets)

    for name, outs, rl in [("weak", weak, weak_rl), ("zero-shot", zero, zero_rl), ("few-shot", few, few_rl)]:
        valid, correct, acc = score(outs, tickets)
        print(f"{name}: {valid} of {len(tickets)} valid, {correct} correct ({acc:.2f}%), recovered rate limits: {rl}")

    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "ticket_classification.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ticket_id", "true_category", "zero_shot", "few_shot"])
        for t, z, fs in zip(tickets, zero, few):
            w.writerow([t["ticket_id"], t["true_category"], z, fs])

    print("\nTickets few-shot gets wrong:")
    for t, fs in zip(tickets, few):
        if fs != t["true_category"]:
            print(f"  {t['ticket_id']} | true={t['true_category']} | few_shot={fs} | {t['text']}")


if __name__ == "__main__":
    main()

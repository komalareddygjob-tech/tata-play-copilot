"""Task 3: validated ticket extraction with retry and graceful failure."""
import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm

MAX_RETRIES = 2


class TicketRecord(BaseModel):
    """Structured record extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# ---- count 429 responses (every one is recovered by call_llm's retry) ----
rate_limited = 0
_real_post = mock_llm.post


def _counting_post(*args, **kwargs):
    """Call the real mock post and count HTTP 429 responses."""
    global rate_limited
    resp = _real_post(*args, **kwargs)
    if resp.status_code == 429:
        rate_limited += 1
    return resp


mock_llm.post = _counting_post

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def to_api(messages):
    """Convert LangChain messages to the dicts call_llm expects."""
    return [{"role": ROLE[m.type], "content": m.content} for m in messages]


def llm_fn(prompt_value):
    """Plain function in the chain: prompt value in, reply text out."""
    return call_llm(to_api(prompt_value.to_messages()))


def demo_pydantic():
    """Show what Pydantic does with three hand-made inputs."""
    ok = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
    print("urgency '3' converted to:", repr(ok.urgency))
    bad_inputs = [
        {"category": "billing", "urgency": 9, "wants_refund": False},
        {"category": "refund", "urgency": 3, "wants_refund": False},
    ]
    for data in bad_inputs:
        try:
            TicketRecord(**data)
        except ValidationError as e:
            for err in e.errors():
                print(f"field={err['loc'][0]} error_type={err['type']}")


def main():
    demo_pydantic()

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract the ticket fields. Reply with one JSON object only.\n{format_instructions}"),
        ("human", "{ticket}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    text_chain = prompt | llm_fn | StrOutputParser()

    df = pd.read_csv("data/raw/tickets.csv")
    text_col = next(c for c in ["text", "ticket_text", "message", "description"] if c in df.columns)

    mock_llm.reset()
    results, first_fail_json, first_fail_schema = [], 0, 0

    for _, row in df.iterrows():
        ticket = str(row[text_col])
        reply = text_chain.invoke({"ticket": ticket})
        messages = prompt.invoke({"ticket": ticket}).to_messages()
        record, attempts = None, 0
        for attempt in range(1, MAX_RETRIES + 2):
            attempts = attempt
            try:
                record = parser.parse(reply)
                break
            except OutputParserException as exc:
                if attempt == 1:
                    try:
                        json.loads(reply)
                        first_fail_schema += 1
                    except ValueError:
                        first_fail_json += 1
                if attempt == MAX_RETRIES + 1:
                    break
                messages = messages + [
                    AIMessage(content=reply),
                    HumanMessage(content=f"VALIDATION ERROR: {exc}"),
                ]
                reply = call_llm(to_api(messages))
        if record is not None:
            status = "valid"
        else:
            status = "manual_review"
        results.append({
            "ticket_id": row["ticket_id"],
            "status": status,
            "attempts": attempts,
            "record": record.model_dump_json() if record else None,
        })

    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/ticket_extractions.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    valid = [r for r in results if r["status"] == "valid"]
    recs = [json.loads(r["record"]) for r in valid]
    print("\nTickets:", len(results))
    print("valid on first attempt:", sum(r["attempts"] == 1 for r in valid))
    print("valid after one retry:", sum(r["attempts"] == 2 for r in valid))
    print("valid after two retries:", sum(r["attempts"] == 3 for r in valid))
    print("manual_review:", sum(r["status"] == "manual_review" for r in results))
    print("first-attempt failures:", first_fail_json + first_fail_schema,
          f"(invalid JSON: {first_fail_json}, schema breaks: {first_fail_schema})")
    print("rate limits recovered:", rate_limited)
    print("valid with wants_refund true:", sum(r["wants_refund"] for r in recs))
    print("valid with null subscriber_id:", sum(r["subscriber_id"] is None for r in recs))


if __name__ == "__main__":
    main()

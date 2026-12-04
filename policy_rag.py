"""policy_rag.py: Part D, Task 4. Retrieval-augmented policy assistant."""
import csv
import os
import re

import chromadb
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
EVAL_CSV = os.path.join("data", "raw", "policy_eval.csv")
FALLBACK = "I don't have enough information to answer that."
THRESHOLD = 0.32

_state = {"collection": None}


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks.

    Starts are 0, size-overlap, ...; a start is used only while start + overlap < len(text).
    """
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_policies():
    """Return {file name: text} for the policy files, in alphabetical order."""
    out = {}
    for name in sorted(os.listdir(POLICY_DIR)):
        if name.endswith(".txt"):
            with open(os.path.join(POLICY_DIR, name), encoding="utf-8") as f:
                out[name] = f.read()
    return out


def make_embedder():
    """Return (embedding function, label). Falls back to ONNX if PyTorch is unavailable."""
    try:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        return ef, "SentenceTransformerEmbeddingFunction"
    except Exception:
        return embedding_functions.ONNXMiniLM_L6_V2(), "ONNXMiniLM_L6_V2"


def build_collection(size=400, overlap=60):
    """Chunk the policies, embed them into a fresh in-memory cosine collection, return the chunk count."""
    client = chromadb.Client()
    try:
        client.delete_collection("policies")
    except Exception:
        pass
    ef, label = make_embedder()
    col = client.create_collection("policies", embedding_function=ef,
                                   metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for name, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{name}-{i}")
            docs.append(ch)
            metas.append({"source": name, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    _state["collection"] = col
    _state["embedder"] = label
    return len(ids)


def retrieve(query, k=3):
    """Return the top k chunks as dicts with source, similarity (1 - distance) and text."""
    res = _state["collection"].query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def answer(question, threshold=THRESHOLD):
    """Return (answer, sources). Below the threshold, return the fallback without calling the model."""
    hits = retrieve(question)
    if hits[0]["similarity"] < threshold:
        return FALLBACK, []
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    messages = [
        {"role": "system", "content": "POLICY ASSISTANT. Answer using only the context below. "
                                      "If the context does not contain the answer, say you do not have enough information."},
        {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"},
    ]
    return call_llm(messages), [h["source"] for h in hits]


def answer_ungrounded(question):
    """Ask the model with no context and no threshold."""
    return call_llm([{"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
                     {"role": "user", "content": question}])


def load_eval():
    """Return the rows of policy_eval.csv."""
    with open(EVAL_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm(s):
    """Lower-case and collapse whitespace so fragments with stray line breaks still match."""
    return " ".join(s.lower().split())


def keyword_baseline(rows):
    """Return the number of answerable questions whose most-shared-words file is correct."""
    words = lambda t: set(re.findall(r"[a-z]+", t.lower())) - set(mock_llm.STOP)
    file_words = {n: words(t) for n, t in load_policies().items()}
    ok = 0
    for r in rows:
        if not r["expected_file"]:
            continue
        q = words(r["question"])
        best = max(sorted(file_words), key=lambda n: len(q & file_words[n]))  # ties: first alphabetically
        ok += best == r["expected_file"]
    return ok


def main():
    """Run parts (a) to (e) and write outputs/rag_eval.csv."""
    rows = load_eval()
    ans = [r for r in rows if r["expected_file"]]
    una = [r for r in rows if not r["expected_file"]]

    # (a) chunks
    counts = {n: len(chunk_text(t)) for n, t in load_policies().items()}
    print("(a) chunks:", sum(counts.values()), counts)

    # (b), (c)
    n = build_collection(400, 60)
    print("(b) embedder:", _state["embedder"], "| chunks stored:", n)
    top3 = top1 = 0
    sims_a, sims_u = [], []
    for r in ans:
        h = retrieve(r["question"])
        top3 += any(x["source"] == r["expected_file"] for x in h)
        top1 += h[0]["source"] == r["expected_file"]
        sims_a.append(h[0]["similarity"])
    for r in una:
        sims_u.append(retrieve(r["question"])[0]["similarity"])
    print(f"(c) top-3 file hits {top3} of {len(ans)}; top-1 file {top1} of {len(ans)}")
    print(f"    answerable top-1 similarity {min(sims_a):.3f} to {max(sims_a):.3f} (mean {sum(sims_a)/len(sims_a):.3f})")
    print("    unanswerable top-1 similarities:", [round(s, 3) for s in sims_u])
    print("    keyword baseline top-1 correct:", keyword_baseline(rows), "of", len(ans))
    print(f"(d) threshold {THRESHOLD}; margin: lowest answerable {min(sims_a):.3f}, highest unanswerable {max(sims_u):.3f}")

    # (d) grounded vs ungrounded
    mock_llm.reset()
    out_rows, fact_ok, fallback_ok = [], 0, 0
    for r in rows:
        h = retrieve(r["question"])
        g, _ = answer(r["question"])
        u = answer_ungrounded(r["question"])
        if r["expected_file"]:
            fact_ok += norm(r["expected_fact"]) in norm(g)
        else:
            fallback_ok += g == FALLBACK
        out_rows.append([r["question"], r["expected_file"], h[0]["source"],
                         round(h[0]["similarity"], 4),
                         any(x["source"] == r["expected_file"] for x in h) if r["expected_file"] else "",
                         g, u])
    print(f"(d) grounded answers with expected fact: {fact_ok} of {len(ans)}; fallback: {fallback_ok} of {len(una)}")
    print("    distinct ungrounded answers:", len({o[6] for o in out_rows}))
    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "rag_eval.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "expected_file", "top1_source", "top1_similarity",
                    "hit_at_3", "grounded_answer", "ungrounded_answer"])
        w.writerows(out_rows)

    # (e) smaller chunks
    n2 = build_collection(200, 30)
    in_top3 = 0
    mock_llm.reset()
    grounded = 0
    for r in ans:
        in_top3 += any(norm(r["expected_fact"]) in norm(x["text"]) for x in retrieve(r["question"]))
        g, _ = answer(r["question"])
        grounded += norm(r["expected_fact"]) in norm(g)
    print(f"(e) size=200 overlap=30: {n2} chunks; fact in top-3 chunks {in_top3} of {len(ans)}; "
          f"grounded answers with fact {grounded} of {len(ans)}")


if __name__ == "__main__":
    main()

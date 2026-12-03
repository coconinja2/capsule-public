from __future__ import annotations

import json
import math
import re
import statistics
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .events import EventStore


STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what", "when",
    "where", "which", "who", "why", "how", "are", "was", "were", "have",
    "has", "had", "you", "your", "into", "about", "according", "based",
}


class OllamaClient:
    def __init__(self, model: str = "qwen3.5:9b", base_url: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str, *, max_tokens: int = 128, context_tokens: int = 16384) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": context_tokens, "seed": 42},
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=900) as response:
            result = json.load(response)
        return {
            "text": result.get("message", {}).get("content", ""),
            "latency_seconds": time.perf_counter() - started,
            "prompt_tokens": result.get("prompt_eval_count"),
            "completion_tokens": result.get("eval_count"),
            "thinking": result.get("message", {}).get("thinking", ""),
            "done_reason": result.get("done_reason"),
            "output_truncated": result.get("done_reason") == "length",
        }


def stream_json_array(path: str | Path) -> Iterable[dict[str, Any]]:
    import ijson
    with Path(path).open("rb") as stream:
        yield from ijson.items(stream, "item")


def query_terms(text: str, limit: int = 16) -> str:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]+", text.lower())
    counts = Counter(word for word in words if len(word) > 2 and word not in STOPWORDS)
    return " ".join(word for word, _ in counts.most_common(limit))


def chunks(text: str, size: int = 1400, overlap: int = 180) -> Iterable[str]:
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        yield text[start:end]
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)


def retrieve_chunks(context: str, query: str, top_k: int = 8) -> tuple[list[str], int]:
    store = EventStore()
    count = 0
    for index, chunk in enumerate(chunks(context)):
        store.append(
            agent_id="benchmark", session_id="document", event_type="environment_observation",
            payload={"text": chunk, "chunk_index": index}, source="official-dataset",
        )
        count += 1
    found = store.search(query_terms(query), agent_id="benchmark", session_id="document", limit=top_k)
    result = [str(event.payload["text"]) for event in found]
    store.close()
    return result, count


def normalize(text: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def token_f1(prediction: Any, answer: Any) -> float:
    pred, gold = normalize(prediction), normalize(answer)
    if not pred or not gold:
        return float(pred == gold)
    common = Counter(pred) & Counter(gold)
    overlap = sum(common.values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def extract_choice(text: str) -> str | None:
    patterns = [r"correct answer is\s*\(?([A-D])\)?", r"answer\s*[:=]\s*\(?([A-D])\)?", r"^\s*\(?([A-D])\)?(?:[.\s]|$)"]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


class TraceWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def run_ruler(
    data_root: str | Path, output: str | Path, client: OllamaClient, max_per_task: int | None = None,
) -> dict[str, Any]:
    root, writer = Path(data_root), TraceWriter(output)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/validation.jsonl")):
        task = path.parent.name
        lines = path.read_text(encoding="utf-8").splitlines()
        if max_per_task is not None:
            lines = lines[:max_per_task]
        for line in lines:
            item = json.loads(line)
            generated = client.generate(item["input"], max_tokens=128, context_tokens=8192)
            refs = [str(value) for value in item["outputs"]]
            score = sum(float(ref.lower() in generated["text"].lower()) for ref in refs) / len(refs)
            row = {
                "suite": "ruler-v1", "protocol": "official standalone generator/metric, 4K subset",
                "task": task, "index": item["index"], "references": refs,
                "prediction": generated["text"], "score": score, **{k: v for k, v in generated.items() if k != "text"},
            }
            rows.append(row); writer.append(row)
    by_task = {task: statistics.fmean(r["score"] for r in rows if r["task"] == task) for task in sorted({r["task"] for r in rows})}
    return {"suite": "ruler-v1", "samples": len(rows), "mean_score": statistics.fmean(r["score"] for r in rows), "by_task": by_task}


def select_longbench(path: str | Path, limit: int) -> list[dict[str, Any]]:
    selected, seen = [], set()
    fallback = []
    for item in stream_json_array(path):
        key = (item["domain"], item["length"])
        if key not in seen:
            seen.add(key); selected.append(item)
            if len(selected) >= limit:
                return selected
        elif len(fallback) < limit:
            fallback.append(item)
    return (selected + fallback)[:limit]


def run_longbench_v2(
    dataset: str | Path, output: str | Path, client: OllamaClient, limit: int = 12, top_k: int = 8,
) -> dict[str, Any]:
    writer, rows = TraceWriter(output), []
    template = (
        "Read the retrieved chunks and answer the multiple-choice question. Reply exactly: "
        "The correct answer is (A), (B), (C), or (D).\n\nRetrieved context:\n$DOC$\n\n"
        "Question: $Q$\n(A) $A$\n(B) $B$\n(C) $C$\n(D) $D$"
    )
    for item in select_longbench(dataset, limit):
        query = " ".join([item["question"], item["choice_A"], item["choice_B"], item["choice_C"], item["choice_D"]])
        retrieved, chunk_count = retrieve_chunks(item["context"], query, top_k)
        prompt = template.replace("$DOC$", "\n\n".join(retrieved)).replace("$Q$", item["question"])
        for label in "ABCD":
            prompt = prompt.replace(f"${label}$", item[f"choice_{label}"])
        generated = client.generate(prompt, max_tokens=64, context_tokens=16384)
        prediction = extract_choice(generated["text"])
        row = {
            "suite": "longbench-v2", "protocol": f"Capsule FTS5 RAG@{top_k}, deterministic stratified subset",
            "id": item["_id"], "domain": item["domain"], "difficulty": item["difficulty"],
            "length": item["length"], "answer": item["answer"], "prediction": prediction,
            "response": generated["text"], "correct": prediction == item["answer"],
            "source_chunks": chunk_count, "retrieved_chunks": len(retrieved),
            **{k: v for k, v in generated.items() if k != "text"},
        }
        rows.append(row); writer.append(row)
    return {
        "suite": "longbench-v2", "samples": len(rows),
        "accuracy": statistics.fmean(float(r["correct"]) for r in rows),
        "by_length": {length: statistics.fmean(float(r["correct"]) for r in rows if r["length"] == length) for length in sorted({r["length"] for r in rows})},
    }


def select_longmemeval(path: str | Path, per_type: int = 2) -> list[dict[str, Any]]:
    selected, counts = [], defaultdict(int)
    for item in stream_json_array(path):
        kind = item["question_type"]
        if counts[kind] < per_type:
            selected.append(item); counts[kind] += 1
    return selected


def run_longmemeval(
    dataset: str | Path, output: str | Path, client: OllamaClient, per_type: int = 2, top_k: int = 5,
) -> dict[str, Any]:
    writer, rows = TraceWriter(output), []
    for item in select_longmemeval(dataset, per_type):
        store = EventStore()
        for session_id, date, turns in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
            text = "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)
            store.append(
                agent_id="assistant", session_id="memory", event_type="conversation_session",
                payload={"text": text, "source_session_id": session_id, "date": date}, source="longmemeval-cleaned",
            )
        found = store.search(query_terms(item["question"]), agent_id="assistant", session_id="memory", limit=top_k)
        retrieved_ids = [e.payload["source_session_id"] for e in found]
        evidence = "\n\n".join(f"[{e.payload['date']}] {e.payload['text']}" for e in found)
        prompt = (
            "Answer the question using only the retrieved conversation memories. Be concise. "
            "If the memories do not establish an answer, say you do not know.\n\n"
            f"Memories:\n{evidence}\n\nQuestion date: {item['question_date']}\nQuestion: {item['question']}"
        )
        generated = client.generate(prompt, max_tokens=96, context_tokens=16384)
        gold_ids = set(item["answer_session_ids"])
        got = set(retrieved_ids)
        row = {
            "suite": "longmemeval-s-cleaned", "protocol": f"Capsule FTS5 session retrieval@{top_k}; local answer diagnostics",
            "question_id": item["question_id"], "question_type": item["question_type"],
            "gold_answer": item["answer"], "prediction": generated["text"],
            "gold_session_ids": sorted(gold_ids), "retrieved_session_ids": retrieved_ids,
            "recall_any": bool(gold_ids & got), "recall_all": gold_ids <= got,
            "token_f1_diagnostic": token_f1(generated["text"], item["answer"]),
            **{k: v for k, v in generated.items() if k != "text"},
        }
        rows.append(row); writer.append(row); store.close()
    return {
        "suite": "longmemeval-s-cleaned", "samples": len(rows),
        "session_recall_any_at_k": statistics.fmean(float(r["recall_any"]) for r in rows),
        "session_recall_all_at_k": statistics.fmean(float(r["recall_all"]) for r in rows),
        "mean_token_f1_diagnostic": statistics.fmean(r["token_f1_diagnostic"] for r in rows),
        "official_qa_accuracy": None,
    }


def write_report(path: str | Path, metadata: dict[str, Any], results: list[dict[str, Any]]) -> None:
    report = {"metadata": metadata, "results": results}
    Path(path).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


"""Development-only enumeration diagnostic over an existing packed evidence view."""
import argparse
import json
import re
import uuid
from pathlib import Path

from scripts.local_match import request
from capsule.working_memory import MemorySpan


def normalize(text):
    return " ".join(text.casefold().replace("’", "'").replace("“", '"').replace("”", '"').split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("packed", type=Path)
    parser.add_argument("--per-source", action="store_true")
    args = parser.parse_args()
    previous = json.loads((args.packed / "result.json").read_text())
    packed = json.loads((args.packed / "evidence.json").read_text())
    sources = {}
    for span in packed["spans"]:
        sources.setdefault(span["source_id"], []).append(span["text"])
    properties = {name: {"type": "string"} for name in ["item", "origin", "quote"]}
    properties["source_id"] = {"type": "string", "enum": list(sources)}
    schema = {"type": "object", "properties": {"items": {"type": "array", "items": {
        "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}},
        "required": ["items"], "additionalProperties": False}
    prompt = (
        "Extract the distinct countable entities that satisfy the question from the evidence. "
        "Do not predict a total. Include coordinated lists and relevant synonymous descriptions. "
        "Exclude hypothetical suggestions. Repeated references to the same entity are one item. "
        "For each item give its name, origin or identifying qualifier (empty if unspecified), source_id, "
        "and an exact contiguous supporting quote containing the item and origin. Use verbatim names "
        "and qualifiers. Do not fabricate quotes. Return JSON with an items array.\n\n"
        f"Evidence:\n{packed['text']}\n\nQuestion: {previous['question']}\n"
        "Return the item records, without a total count.")
    tasks = [(None, packed["text"])]
    if args.per_source:
        tasks = [(source_id, "\n\n".join(MemorySpan(**s).render() for s in packed["spans"] if s["source_id"] == source_id))
                 for source_id in sources]
    raws, prompts = [], []
    extraction = {"items": []}
    for source_id, evidence in tasks:
        scoped_prompt = prompt.replace(packed["text"], evidence)
        scoped_schema = json.loads(json.dumps(schema))
        if source_id:
            scoped_schema["properties"]["items"]["items"]["properties"]["source_id"]["enum"] = [source_id]
        raw = request("http://127.0.0.1:11434/api/chat", {"model": previous["model"],
            "messages": [{"role": "user", "content": scoped_prompt}], "stream": False, "think": False,
            "format": scoped_schema, "options": {"temperature": 0, "seed": 42,
                "num_predict": 2048 // len(tasks), "num_ctx": 32768}}, timeout=900)
        raws.append(raw); prompts.append(scoped_prompt)
        extraction["items"].extend(json.loads(raw["message"]["content"])["items"])
    failures = []
    identities = set()
    for index, item in enumerate(extraction["items"]):
        quote = normalize(item["quote"])
        if not quote or not any(quote in normalize(text) for text in sources.get(item["source_id"], [])):
            failures.append({"index": index, "reason": "quote not found in attributed source span"})
        if not normalize(item["item"]) or normalize(item["item"]) not in quote:
            failures.append({"index": index, "reason": "item not in supporting quote"})
        if item["origin"] and normalize(item["origin"]) not in quote:
            failures.append({"index": index, "reason": "qualifier not in supporting quote"})
        identities.add((normalize(item["item"]), normalize(item["origin"])))
    count = len(identities) if not failures and not any(r.get("done_reason") == "length" for r in raws) else None
    result = {"status": "post_hoc_development_diagnostic", "model": previous["model"],
        "extraction": extraction, "validation_failures": failures, "supported_record_count": count,
        "reference_answer": previous["gold"], "raw": raws, "prompt": prompts, "per_source": args.per_source,
        "model_calls": len(raws), "completion_tokens": sum(r.get("eval_count", 0) for r in raws),
        "limitations": "Quote checks establish provenance, not completeness, semantic entailment, or perfect alias resolution."}
    output = args.packed / ("grounded-count-" + uuid.uuid4().hex[:10] + ".json")
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in {"raw", "prompt"}}), flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()

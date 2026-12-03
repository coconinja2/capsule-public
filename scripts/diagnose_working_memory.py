"""Ablate context packing with the original parent retrieval and reader unchanged."""
import argparse
import json
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path

from tokenizers import Tokenizer

from capsule.cognitive import CognitiveMemoryEngine
from capsule.events import EventStore
from capsule.research_benchmarks import OllamaClient
from scripts.local_match import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    baseline = next(json.loads(line) for line in (args.run / "results.jsonl").read_text().splitlines()
                    if json.loads(line).get("system") == "capsule")
    output = args.run / ("working-memory-" + uuid.uuid4().hex[:10])
    output.mkdir()
    shutil.copy2(args.run / "capsule.sqlite", output / "episodes.sqlite")
    tokenizer = Tokenizer.from_file("external/qwen2.5-tokenizer.json")
    with EventStore(output / "episodes.sqlite") as store:
        memory = CognitiveMemoryEngine(store)
        trace = memory.recall(baseline["question"], agent_id=manifest["run"], session_id=manifest["run"], limit=5)
        original = tokenizer.decode(tokenizer.encode("\n".join(e.content for e in trace.episodes),
            add_special_tokens=False).ids[:8192], skip_special_tokens=False)
        if original != baseline["evidence"]:
            raise RuntimeError("Parent retrieval differs from baseline; this is not a packing-only ablation")
        packed = memory.working_memory(trace, max_tokens=8192,
            count_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids))
    (output / "evidence.json").write_text(json.dumps(asdict(packed), indent=2))
    prompt = ("Use the evidence below. Preserve exact identifiers and use the latest explicit update. "
              f"Answer concisely.\n{packed.text}\nQuestion: {baseline['question']}")
    result = OllamaClient(manifest["model"]).generate(prompt, max_tokens=2048, context_tokens=32768)
    row = {"variant": "working_memory_packing", "status": "post_hoc_development_diagnostic",
           "model": manifest["model"], "question": baseline["question"], "gold": baseline["gold"],
           "baseline_prediction": baseline["prediction"], "prediction": result["text"],
           "metrics": score(manifest["suite"], result["text"], baseline["gold"]),
           "evidence_tokens": packed.token_count, "evidence_spans": len(packed.spans),
           "parent_episode_ids": [e.episode_id for e in trace.episodes], "raw": result, "prompt": prompt,
           "representative_benchmark": False}
    (output / "result.json").write_text(json.dumps(row, indent=2))
    print(json.dumps({k: v for k, v in row.items() if k not in {"raw", "prompt", "parent_episode_ids"}}), flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()

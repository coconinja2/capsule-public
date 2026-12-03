"""Post-hoc development diagnostics; never substitute these for baseline scores."""
import argparse
import json
import uuid
from pathlib import Path

from tokenizers import Tokenizer

from capsule.research_benchmarks import OllamaClient
from scripts.local_match import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--variants", nargs="+", choices=["full_source_same_reader", "same_evidence_option_verification"],
                        default=["full_source_same_reader", "same_evidence_option_verification"])
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    rows = [json.loads(line) for line in (args.run / "results.jsonl").read_text().splitlines()]
    baseline = next(row for row in rows if row["system"] == "capsule" and "prediction" in row)
    tokenizer = Tokenizer.from_file("external/qwen2.5-tokenizer.json")
    output = args.run / ("reader-diagnostic-" + uuid.uuid4().hex[:10] + ".jsonl")
    question = baseline["question"]
    variants = {
        "full_source_same_reader": (
            "Use the evidence below. Preserve exact identifiers and use the latest explicit update. "
            "Answer concisely.\n" + "\n".join(manifest["sessions"]) + "\nQuestion: " + question),
        "same_evidence_option_verification": (
            "Answer using only the evidence. Evaluate each answer option against every case or source "
            "the question asks you to compare. An option must hold for all of them. Do not substitute "
            "a related concept for the precise claim made by an option. Distinguish direct support, "
            "contradiction, and missing evidence. Give a brief evidence-based evaluation of each option, "
            "quoting relevant source wording where possible. Finish with: The correct answer is (LETTER).\n\n"
            "Evidence:\n" + baseline["evidence"] + "\n\nQuestion: "
            + question.removesuffix("\nReply with the answer letter.")
            + "\n\nProvide the evidence assessment for all four options, then the final answer line."),
    }
    for name, prompt in variants.items():
        if name not in args.variants:
            continue
        tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
        if tokens + 2048 + 256 > 32768:
            row = {"variant": name, "status": "does_not_fit_shared_context", "input_tokens": tokens}
        else:
            result = OllamaClient(manifest["model"]).generate(prompt, max_tokens=2048, context_tokens=32768)
            row = {"variant": name, "model": manifest["model"], "input_tokens": tokens,
                   "status": "post_hoc_development_diagnostic", "prediction": result["text"],
                   "metrics": score(manifest["suite"], result["text"], baseline["gold"]), "raw": result,
                   "prompt": prompt, "baseline_prediction": baseline["prediction"],
                   "baseline_metrics": baseline["metrics"], "representative_benchmark": False}
        with output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k not in {"raw", "prompt"}}), flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()

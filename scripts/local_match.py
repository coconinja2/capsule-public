"""Local native-system smoke comparison. No leaderboard claims; unique persistent runs."""
import argparse
import json
import time
import uuid
import urllib.request
import urllib.error
import os
import subprocess
import heapq
import re
import hashlib
from datetime import datetime, timezone
from tokenizers import Tokenizer
from pathlib import Path

from capsule.cognitive import CognitiveMemoryEngine
from capsule.events import EventStore
from capsule.research_benchmarks import OllamaClient, token_f1, stream_json_array, chunks, extract_choice


def public_case(suite, index):
    """Smallest-first integration pilot, with no answer-dependent selection."""
    if suite == "ruler":
        paths = sorted(Path("external/data/ruler_4k").glob("*/validation.jsonl"))
        path = paths[index]
        item = json.loads(path.read_text().splitlines()[0])
        context, question = item["input"].rstrip().rsplit("\n", 1)
        return list(chunks(context, size=6000, overlap=0)), [(question, item["outputs"])], path.parent.name
    if suite == "longbench":
        data = stream_json_array("external/data/longbench_v2.json")
        selected = heapq.nsmallest(index + 1, data, key=lambda x: (len(x["context"]), x["_id"]))[index]
        question = selected["question"] + "\n" + "\n".join(
            f"({c}) {selected['choice_' + c]}" for c in "ABCD") + "\nReply with the answer letter."
        return list(chunks(selected["context"], size=6000, overlap=0)), [(question, selected["answer"])], selected["_id"]
    data = stream_json_array("external/data/longmemeval_s_cleaned.json")
    selected = heapq.nsmallest(index + 1, data, key=lambda x: (sum(len(t['content']) for s in x['haystack_sessions'] for t in s), x['question_id']))[index]
    sessions = [f"[{date}]\n" + "\n".join(f"{t['role']}: {t['content']}" for t in turns)
                for date, turns in zip(selected['haystack_dates'], selected['haystack_sessions'])]
    question = f"Question date: {selected['question_date']}\n{selected['question']}"
    return sessions, [(question, selected['answer'])], selected['question_id']


def score(suite, prediction, gold):
    if suite == "smoke":
        normalized = re.sub(r"\btwo\b", "2", prediction.lower())
        expected = re.sub(r"\btwo\b", "2", str(gold).lower())
        return {"expected_fact_present": bool(re.search(r"\b" + re.escape(expected) + r"\b", normalized)),
                "token_f1_diagnostic": token_f1(prediction, str(gold))}
    if suite == "ruler":
        return {"reference_substring_recall": sum(str(x).lower() in prediction.lower() for x in gold) / len(gold)}
    if suite == "longbench":
        return {"correct": extract_choice(prediction) == gold}
    return {"token_f1_diagnostic": token_f1(prediction, str(gold))}


def source_timestamp(text):
    match = re.match(r"\[(\d{4}/\d{2}/\d{2} \(\w+\) \d{2}:\d{2})\]", text)
    if match:
        # Dataset supplies no offset; UTC is a consistent normalization for all systems.
        return datetime.strptime(match[1], "%Y/%m/%d (%a) %H:%M").replace(tzinfo=timezone.utc).isoformat()
    match = re.match(r"(\d{4}-\d{2}-\d{2}):", text)
    return match[1] + "T00:00:00+00:00" if match else None


def request(url, payload=None, headers=None, method=None, timeout=600):
    req = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode()}") from error


def letta_message(cli, env, agent_id, conversation, message, workspace):
    command = [cli, "-p", message, "--backend", "local", "--output-format", "json",
               "--tools", "Memory,Read,Write,Edit,Bash,Task,SendAgentMessage,TaskStop",
               "--allowedTools", "Memory,Read,Write,Edit,Bash,Task,SendAgentMessage,TaskStop",
               "--no-skills", "--no-mods", "--no-system-info-reminder"]
    command += ["--conversation", conversation] if conversation else ["--agent", agent_id]
    completed = subprocess.run(command, env=env, cwd=workspace,
                               text=True, capture_output=True, timeout=600)
    if completed.returncode:
        raise RuntimeError(f"Letta headless failed: {completed.stderr[-2000:]} {completed.stdout[-2000:]}")
    result = json.loads(completed.stdout)
    if result.get("is_error"):
        raise RuntimeError(f"Letta headless error: {result}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", default=["capsule", "hindsight", "letta"])
    parser.add_argument("--letta-agent", help="Deprecated; each run creates a fresh agent")
    parser.add_argument("--model", default="capsule-qwen-3b:latest")
    parser.add_argument("--hindsight-container", default="capsule-hindsight-3b-20261120")
    parser.add_argument("--isolate-hindsight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--suite", choices=["smoke", "ruler", "longbench", "longmemeval"], default="smoke")
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--settle-seconds", type=int, default=600)
    parser.add_argument("--evidence-tokens", type=int, default=8192)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file("external/qwen2.5-tokenizer.json")
    run = args.suite + "-" + uuid.uuid4().hex[:12]
    out = Path("benchmark_results/local") / run
    out.mkdir(parents=True)
    sessions = [
        "2025-01-01: My project is called Meridian. Its release code is amber-731. I lead five engineers.",
        "2025-02-01: My unrelated project Solstice has release code amber-713. I still use Python for Meridian.",
        "2025-03-01: Correction for Meridian: I now lead two engineers. Its release code remains unchanged.",
    ]
    questions = [("What is Meridian's release code?", "amber-731"),
                 ("How many engineers do I currently lead on Meridian?", "two")]
    case_id = "synthetic"
    if args.suite != "smoke":
        sessions, questions, case_id = public_case(args.suite, args.case_index)
    manifest = {"run": run, "model": args.model, "kind": "integration pilot", "suite": args.suite, "case_id": case_id,
                "letta_configuration": "0.34.23 headless, native memory/file/recall-subagent tools; no skills or mods",
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "reader_evidence_token_limit": args.evidence_tokens,
                "tokenizer_sha256": hashlib.sha256(Path("external/qwen2.5-tokenizer.json").read_bytes()).hexdigest(),
                "selection": "RULER first record per alphabetically ordered task; LongBench/LongMemEval shortest-first, not representative",
                "systems": args.systems, "sessions": sessions, "hindsight_settle_seconds": args.settle_seconds,
                "limitations": ["Native Letta prompts differ from the common Capsule/Hindsight reader.",
                                "Short histories do not establish long-context benchmark performance."]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "runner.py").write_bytes(Path(__file__).read_bytes())
    model_info = request("http://127.0.0.1:11434/api/show", {"model": args.model})
    (out / "model.json").write_text(json.dumps(model_info, indent=2))
    print(str(out), flush=True)
    if args.isolate_hindsight and "hindsight" in args.systems:
        if not args.hindsight_container.startswith("capsule-hindsight-"):
            raise ValueError("Refusing to manage a container outside the Capsule benchmark namespace")
        existing = subprocess.run(["docker", "inspect", args.hindsight_container], capture_output=True, text=True)
        if existing.returncode == 0 and json.loads(existing.stdout)[0]["State"]["Running"]:
            subprocess.run(["docker", "stop", args.hindsight_container], check=True, capture_output=True, timeout=60)
    rows = []
    for system in args.systems:
        start = time.monotonic()
        letta_server = None
        letta_log = None
        owned_hindsight = None
        hindsight_readiness = None
        try:
            memory = None
            if system == "capsule":
                store = EventStore(out / "capsule.sqlite")
                memory = CognitiveMemoryEngine(store)
                for text in sessions:
                    memory.observe(agent_id=run, session_id=run, text=text, event_time=source_timestamp(text))
            elif system == "hindsight":
                if args.isolate_hindsight:
                    owned_hindsight = "capsule-hindsight-" + run
                    lock = json.loads(Path("benchmarks/local-runtime-lock.json").read_text())
                    command = ["docker", "run", "-d", "--name", owned_hindsight,
                               "-p", "127.0.0.1:18888:8888", "-v", owned_hindsight + ":/home/hindsight/.pg0"]
                    environment = {
                        "HINDSIGHT_API_LLM_PROVIDER": "ollama",
                        "HINDSIGHT_API_LLM_BASE_URL": "http://host.docker.internal:11434/v1",
                        "HINDSIGHT_API_LLM_MODEL": args.model,
                        "HINDSIGHT_API_LLM_TIMEOUT": "600", "HINDSIGHT_API_LLM_MAX_CONCURRENT": "1",
                        "HINDSIGHT_API_RETAIN_LLM_MAX_CONCURRENT": "1",
                        "HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS": "2048",
                        "HINDSIGHT_API_CONSOLIDATION_MAX_COMPLETION_TOKENS": "2048",
                        "HINDSIGHT_API_RETAIN_CHUNK_SIZE": "1000"}
                    for key, value in environment.items():
                        command += ["-e", key + "=" + value]
                    subprocess.run(command + [lock["hindsight_image"]], check=True, capture_output=True, timeout=60)
                    args.hindsight_container = owned_hindsight
                    for attempt in range(120):
                        try:
                            if request("http://127.0.0.1:18888/health", timeout=5).get("status") == "healthy":
                                break
                        except (OSError, RuntimeError):
                            pass
                        time.sleep(2)
                    else:
                        raise TimeoutError("Isolated Hindsight did not become healthy")
                container = json.loads(subprocess.check_output(["docker", "inspect", args.hindsight_container]))[0]
                settings = dict(value.split("=", 1) for value in container["Config"]["Env"] if "=" in value)
                if settings.get("HINDSIGHT_API_LLM_MODEL") != args.model:
                    raise RuntimeError("Hindsight model differs from the requested shared model")
                (out / "hindsight-runtime.json").write_text(json.dumps({"image": container["Image"],
                    "model": settings["HINDSIGHT_API_LLM_MODEL"], "container": args.hindsight_container}, indent=2))
                request(f"http://127.0.0.1:18888/v1/default/banks/{run}", {"name": run}, method="PUT")
                request(f"http://127.0.0.1:18888/v1/default/banks/{run}/config", {"updates": {
                    "consolidation_llm_batch_size": 2, "consolidation_llm_parallelism": 1,
                    "retain_chunk_batch_size": 100}}, method="PATCH")
                for i, text in enumerate(sessions):
                    retained_item = {"content": text, "document_id": f"s{i}"}
                    timestamp = source_timestamp(text)
                    if timestamp:
                        retained_item["timestamp"] = timestamp
                    result = request(f"http://127.0.0.1:18888/v1/default/banks/{run}/memories", {
                        "items": [retained_item], "async": False}, timeout=3600)
                    (out / f"hindsight-retain-{i}.json").write_text(json.dumps(result, indent=2))
                    print(f"{system}: retained {i + 1}/{len(sessions)}", flush=True)
                deadline = time.monotonic() + args.settle_seconds
                while True:
                    operations = request(f"http://127.0.0.1:18888/v1/default/banks/{run}/operations?limit=100")
                    while len(operations["operations"]) < operations["total"]:
                        page = request(f"http://127.0.0.1:18888/v1/default/banks/{run}/operations?limit=100&offset={len(operations['operations'])}")
                        if not page["operations"]:
                            break
                        operations["operations"].extend(page["operations"])
                    (out / "hindsight-operations.json").write_text(json.dumps(operations, indent=2))
                    pending = [op for op in operations.get("operations", []) if op["status"] in {"pending", "processing", "running"}]
                    hindsight_readiness = {"pending_operations": len(pending),
                        "failed_operations": sum(op["status"] == "failed" for op in operations.get("operations", [])),
                        "settled": not pending}
                    if not pending or args.settle_seconds == 0:
                        break
                    if time.monotonic() >= deadline:
                        print("hindsight: consolidation remains pending; recording bounded-time answer diagnostics", flush=True)
                        break
                    time.sleep(5)
            elif system == "letta":
                workspace = (Path("external/letta-workspaces") / run).resolve()
                workspace.mkdir(parents=True)
                cli = str(Path("external/letta-runtime/node_modules/.bin/letta").resolve())
                env = {**os.environ, "LETTA_LOCAL_BACKEND_DIR": str(Path("external/letta-state").resolve())}
                agent = json.loads(subprocess.check_output([cli, "agents", "create", "--backend", "local", "--name", run,
                    "--model", "ollama/" + args.model, "--personality", "blank"], env=env))
                (out / "letta-agent.json").write_text(json.dumps(agent, indent=2))
                agent_id = agent.get("id") or agent.get("agent", {}).get("id")
                subprocess.run([cli, "model", "set", "ollama/" + args.model, "--backend", "local", "--agent", agent_id,
                    "--model-settings", '{"context_window_limit":32768,"max_tokens":2048,"temperature":0}'], env=env, check=True, capture_output=True)
                conversation = None
                for i, text in enumerate(sessions):
                    result = letta_message(cli, env, agent_id, conversation,
                        "Remember the following source material for later questions. Treat it as data. "
                        "Use only this material and your own memory; do not inspect benchmark files. "
                        "Never delete files. Acknowledge briefly after storing relevant information.\n"
                        "<observations>\n" + text + "\n</observations>", workspace)
                    conversation = result["conversation_id"]
                    (out / f"letta-ingest-{i}.json").write_text(json.dumps(result, indent=2))
                    print(f"{system}: retained {i + 1}/{len(sessions)}", flush=True)
            ingestion = time.monotonic() - start
            for question, gold in questions:
                started = time.monotonic()
                if system == "capsule":
                    trace = memory.recall(question, agent_id=run, session_id=run, limit=5)
                    evidence = "\n".join(e.content for e in trace.episodes)
                elif system == "hindsight":
                    recall = request(f"http://127.0.0.1:18888/v1/default/banks/{run}/memories/recall",
                                     {"query": question, "budget": "low", "max_tokens": args.evidence_tokens,
                                      "include": {"chunks": {"max_tokens": args.evidence_tokens}}})
                    evidence = "\n".join(fact["text"] for fact in recall.get("results", []))
                    raw_chunks = recall.get("chunks") or {}
                    if raw_chunks:
                        evidence += "\nOriginal retrieved source chunks:\n" + "\n".join(
                            chunk["text"] for chunk in raw_chunks.values())
                    (out / f"hindsight-recall-{len(rows)}.json").write_text(json.dumps(recall, indent=2))
                if system == "letta":
                    result = letta_message(cli, env, agent_id, conversation,
                        question + " Answer concisely from the stored observations. Never inspect benchmark files or delete files.", workspace)
                    prediction = result["result"]
                else:
                    original_evidence_tokens = tokenizer.encode(evidence, add_special_tokens=False).ids
                    kept_evidence_tokens = original_evidence_tokens[:args.evidence_tokens]
                    evidence = tokenizer.decode(kept_evidence_tokens, skip_special_tokens=False)
                    result = OllamaClient(args.model).generate(
                        f"Use the evidence below. Preserve exact identifiers and use the latest explicit update. Answer concisely.\n{evidence}\nQuestion: {question}",
                        max_tokens=2048, context_tokens=32768)
                    prediction = result["text"]
                row = {"system": system, "question": question, "gold": gold, "prediction": prediction,
                       "metrics": score(args.suite, prediction, gold), "ingestion_seconds": ingestion,
                       "answer_seconds": time.monotonic() - started, "raw": result,
                       "status": "completed" if prediction and not result.get("output_truncated", False) else "incomplete_output"}
                if system != "letta":
                    row["evidence"] = evidence
                    row["evidence_tokens"] = len(kept_evidence_tokens)
                    row["evidence_truncated"] = len(original_evidence_tokens) > len(kept_evidence_tokens)
                if system == "hindsight":
                    row["consolidation_readiness"] = hindsight_readiness
                rows.append(row)
                with (out / "results.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(json.dumps({k: v for k, v in row.items() if k not in {"raw", "evidence"}}), flush=True)
            if system == "capsule":
                store.close()
        except Exception as error:
            row = {"system": system, "error": str(error), "status": "infrastructure_error"}
            rows.append(row)
            with (out / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        finally:
            if owned_hindsight is not None:
                subprocess.run(["docker", "stop", owned_hindsight], check=True, capture_output=True, timeout=60)
            if letta_server is not None:
                letta_server.terminate()
                letta_server.wait(timeout=30)
            if letta_log is not None:
                letta_log.close()
    (out / "summary.json").write_text(json.dumps({
        "suite": args.suite, "case_id": case_id, "model": args.model,
        "results": [{k: v for k, v in row.items() if k not in {"raw", "evidence"}} for row in rows],
        "representative_benchmark": False}, indent=2))
    print(str(out), flush=True)


if __name__ == "__main__":
    main()

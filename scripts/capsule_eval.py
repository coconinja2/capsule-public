"""Frozen, Capsule-only development/evaluation runs on public benchmark data."""
import argparse
import hashlib
import json
import re
import statistics
import time
from dataclasses import asdict
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer
from capsule.aggregates import frequency_request, word_frequency_evidence
from capsule.cognitive import CognitiveMemoryEngine
from capsule.events import EventStore
from capsule.research_benchmarks import OllamaClient, chunks, stream_json_array, token_f1
from capsule.working_memory import MemorySource, pack_working_memory

DATA = {'longbench': 'external/data/longbench_v2.json', 'longmemeval': 'external/data/longmemeval_s_cleaned.json'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def prior_ids():
    ids = {'66ec356a821e116aacb1c22b', '4f54b7c9'}
    for path in Path('benchmark_results').rglob('*.jsonl'):
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            for key in ('question_id', '_id', 'case_id'):
                if row.get(key):
                    ids.add(str(row[key]))
    return ids


def freeze(path, per_group=2):
    excluded = prior_ids()
    manifest = {'seed': 'capsule-eval-v1', 'selection': 'SHA256 order within strata; prior evaluated question IDs excluded',
                'split_unit': 'question, not guaranteed history-disjoint', 'excluded_ids': sorted(excluded),
                'dataset_sha256': {s: digest(p) for s, p in DATA.items()}, 'dev': [], 'eval': []}
    for suite, source in DATA.items():
        groups = defaultdict(list)
        for item in stream_json_array(source):
            ident = str(item.get('_id') or item['question_id'])
            if ident in excluded:
                continue
            group = item['domain'] if suite == 'longbench' else item['question_type']
            groups[group].append(ident)
        for group, ids in sorted(groups.items()):
            ids.sort(key=lambda x: hashlib.sha256(('capsule-eval-v1:' + x).encode()).hexdigest())
            for split, selected in [('dev', ids[:per_group]), ('eval', ids[per_group:2 * per_group])]:
                manifest[split].extend({'suite': suite, 'id': ident, 'stratum': group} for ident in selected)
    # Existing RULER records have already been used for development. Never call them held out.
    manifest['ruler_files_sha256'] = {}
    for source in sorted(Path('external/data/ruler_4k').glob('*/validation.jsonl')):
        manifest['ruler_files_sha256'][str(source)] = digest(source)
        for line in source.read_text().splitlines():
            item = json.loads(line)
            manifest['dev'].append({'suite': 'ruler', 'id': f"{source.parent.name}:{item['index']}", 'stratum': source.parent.name})
    with path.open('x') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def cases(manifest, split):
    wanted = {(r['suite'], r['id']): r for r in manifest[split]}
    for filename in sorted(manifest['ruler_files_sha256']):
        source = Path(filename)
        for line in source.read_text().splitlines():
            item = json.loads(line)
            ident = manifest.get('ruler_case_prefix', '') + f"{source.parent.name}:{item['index']}"
            if ('ruler', ident) in wanted:
                yield 'ruler', ident, item, source.parent.name
    for suite, path in DATA.items():
        for item in stream_json_array(path):
            ident = str(item.get('_id') or item['question_id'])
            if (suite, ident) in wanted:
                yield suite, ident, item, wanted[suite, ident]['stratum']


def official_choice(text):
    text = text.replace('*', '')
    match = re.search(r'The correct answer is \(([A-D])\)', text) or re.search(r'The correct answer is ([A-D])', text)
    return match[1] if match else None


def ruler_score(task, prediction, refs):
    hits = [float(str(ref).lower() in prediction.lower()) for ref in refs]
    return max(hits) if task.startswith('qa_') else statistics.fmean(hits)


def prepare(suite, item):
    if suite == 'longmemeval':
        sources = [MemorySource(f'source-{index:04d}', '\n'.join(f"{t['role']}: {t['content']}" for t in turns), date)
                   for index, (date, turns) in enumerate(zip(item['haystack_dates'], item['haystack_sessions']))]
        return sources, item['question'], item['answer']
    if suite == 'longbench':
        context, query, gold = item['context'], item['question'], item['answer']
    else:
        context, query = item['input'].rstrip().rsplit('\n', 1)
        gold = item['outputs']
    return [MemorySource(str(i), text) for i, text in enumerate(chunks(context, size=6000, overlap=0))], query, gold


def prompt_for(suite, item, evidence, query, policy="direct"):
    if suite == 'longbench':
        template = Path('external/LongBench/prompts/0shot_rag.txt').read_text()
        # Substitute in one pass so source text cannot create template substitutions.
        values = {'DOC': evidence, 'Q': query, **{'C_' + c: item['choice_' + c] for c in 'ABCD'}}
        return re.sub(r'\$(DOC|Q|C_[ABCD])\$', lambda m: values[m[1]], template)
    if policy == 'synthesize':
        return ('Answer from the recorded evidence. The answer need not appear verbatim: combine relevant facts and derive the result. '
                'For quantities and elapsed time, identify the quantities or dated events and perform the calculation. '
                'Resolve relative event dates using the attached source date when supported. '
                'For recommendations, apply the user recorded experiences, interests and preferences to the decision; prior advice on the identical question is not required. '
                'Distinguish user assertions and explicit corrections from assistant suggestions. Explicit user corrections take precedence over generic assistant claims. '
                'Respect whether the question asks about the initial, previous or current state. Do not import outside facts or invent missing details. '
                'Give a concise answer with a short supporting calculation or explanation. Abstain only when required evidence is missing.\n'
                + evidence + '\nQuestion date: ' + str(item.get('question_date','unspecified')) + '\nQuestion: ' + query)
    return ('Use only the following evidence. Combine relevant facts across sources; preserve exact identifiers. '

            'Prefer the latest explicit update. Answer concisely. If evidence is insufficient, say I do not know.\n'
            + evidence + '\nQuestion date: ' + str(item.get('question_date', 'unspecified')) + '\nQuestion: ' + query)


def summarize(rows):
    summary = {}
    for suite in ('ruler', 'longbench', 'longmemeval'):
        for variant in sorted({r['variant'] for r in rows}):
            group = [r for r in rows if r['suite'] == suite and r['variant'] == variant]
            if not group:
                continue
            answered = [r for r in group if r['status'] == 'completed']
            metric = 'token_f1_diagnostic' if suite == 'longmemeval' else 'score'
            by_type = {}
            for kind in sorted({r['stratum'] for r in answered}):
                by_type[kind] = statistics.fmean(r[metric] for r in answered if r['stratum'] == kind)
            summary[f'{suite}/{variant}'] = {'attempted': len(group), 'completed': len(answered),
                'errors': len(group) - len(answered), 'metric': metric,
                'mean_on_completed': statistics.fmean(r[metric] for r in answered) if answered else None,
                'by_stratum': by_type}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, default=Path('benchmarks/capsule-eval-v1.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'eval'], default='dev')
    parser.add_argument('--variants', nargs='+', choices=['raw', 'spans', 'aggregate', 'verified_aggregate', 'global_spans', 'balanced_spans', 'semantic_spans', 'planned_semantic', 'role_semantic', 'sentence_semantic'], default=['raw', 'spans'])
    parser.add_argument('--strata', nargs='+', default=None)
    parser.add_argument('--evidence-tokens', type=int, default=8192)
    parser.add_argument('--context-tokens', type=int, default=32768)
    parser.add_argument('--reader-policy', choices=['direct','synthesize'], default='direct')
    parser.add_argument('--provider', choices=['openai','ollama'], default='openai')
    parser.add_argument('--model', default='gpt-4.1-2025-04-14')
    parser.add_argument('--suites', nargs='+', default=['ruler', 'longbench', 'longmemeval'])
    args = parser.parse_args()
    if not args.manifest.exists():
        freeze(args.manifest)
    manifest = json.loads(args.manifest.read_text())
    for suite, path in DATA.items():
        assert digest(path) == manifest['dataset_sha256'][suite], 'Dataset changed'
    for path, expected in manifest['ruler_files_sha256'].items():
        assert digest(path) == expected, 'RULER data changed'
    args.output.mkdir(parents=True, exist_ok=True)
    config = {'reader_policy':args.reader_policy, 'provider':args.provider, 'tokenizer':'o200k_base' if args.provider == 'openai' else 'Qwen2.5', 'model': args.model, 'split': args.split, 'variants': args.variants, 'suites': args.suites, 'strata': args.strata,
        'manifest_sha256': digest(args.manifest), 'context_tokens': args.context_tokens, 'evidence_tokens': args.evidence_tokens,
        'output_tokens': 2048, 'runner_sha256': digest(__file__),
        'module_sha256': {str(p): digest(p) for p in Path('src/capsule').glob('*.py')},
        'limitations': ['Subset, not leaderboard score.', 'RULER length and split are specified by the manifest.',
                       'LongMemEval official QA accuracy requires an external prescribed judge; F1 is diagnostic.',
                       'Published competitor model/protocol differences prevent controlled architecture claims.']}
    config_path = args.output / 'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, 'Resume configuration/code changed; use a new output directory'
    else:
        config_path.write_text(json.dumps(config, indent=2))
    if args.provider == 'openai':
        from capsule.openai_reader import OpenAIReader
        client = OpenAIReader(args.model)
        encode = lambda text:client.encoding.encode(text, disallowed_special=())
        decode = client.encoding.decode
    else:
        tokenizer = Tokenizer.from_file('external/qwen2.5-tokenizer.json')
        encode = lambda text:tokenizer.encode(text, add_special_tokens=False).ids
        decode = lambda tokens:tokenizer.decode(tokens, skip_special_tokens=False)
        client = OllamaClient(args.model)
    count = lambda text:len(encode(text))
    results = args.output / 'results.jsonl'
    rows = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
    done = {(r['suite'], r['id'], r['variant']) for r in rows}
    for suite, ident, item, stratum in cases(manifest, args.split):
        if (args.strata and stratum not in args.strata) or suite not in args.suites or all((suite, ident, v) in done for v in args.variants):
            continue
        sources, query, gold = prepare(suite, item)
        store = EventStore()
        memory = CognitiveMemoryEngine(store)
        original = {}
        for source in sources:
            episode = memory.observe(agent_id='eval', session_id='case', text=source.text, event_time=source.timestamp)
            original[episode.episode_id] = source
        trace = memory.recall(query, agent_id='eval', session_id='case', limit=5)
        selected = [original[e.episode_id] for e in trace.episodes]
        for variant in args.variants:
            if (suite, ident, variant) in done:
                continue
            evidence = '\n\n'.join(f'[source={s.source_id}; date={s.timestamp}]\n{s.text}' for s in selected)
            aggregate = None
            requested = frequency_request(query)
            if variant in {'aggregate', 'verified_aggregate'} and requested is not None:
                aggregate = word_frequency_evidence(sources, requested)
                evidence = aggregate.render()
            packed = None
            embedding_usage = None
            planning = None
            searches = None
            speaker = 'both'
            if variant == 'role_semantic':
                planning_prompt = ('Plan retrieval from a conversation history. Return only JSON with keys speaker and queries. '
                    'speaker must be user for facts about the user, their actions, corrections, preferences or personal history; '
                    'assistant for prior assistant-authored explanations, scripts or recommendations; both if uncertain. '
                    'queries must be up to four short factual search queries for the separate attributes needed. '
                    'For personalized advice, seek recorded personal experiences, interests and preferences, not generic advice about the proposed decision. '
                    'For duration comparisons, seek total durations as well as dates and current tenure. For event questions, seek actual participation and dates. '
                    'Do not answer or invent specific names, dates or values. Question: '+query)
                planning = client.generate(planning_prompt,max_tokens=384,context_tokens=4096)
                plan_text=planning['text'].strip().removeprefix('```json').removesuffix('```').strip()
                plan=json.loads(plan_text);speaker=plan['speaker'];searches=plan['queries']
                if speaker not in {'user','assistant','both'} or not isinstance(searches,list) or len(searches)>4 or not all(isinstance(q,str) and len(q)<=500 for q in searches):
                    raise ValueError('Invalid role search plan')
            if variant == 'planned_semantic':
                planning_prompt = ('Plan searches over a conversation history to answer the question. Return only a JSON array of at most four short search queries. '
                    'Decompose comparisons, counts, and time calculations into the separate facts needed. For advice, search for user experiences and preferences relevant to it. '
                    'Use alternative descriptive wording. Do not answer the question or invent names, dates, or numbers. Question: ' + query)
                planning = client.generate(planning_prompt,max_tokens=384,context_tokens=4096)
                plan_text = planning['text'].strip().removeprefix('```json').removesuffix('```').strip()
                searches = json.loads(plan_text)
                if not isinstance(searches,list) or not all(isinstance(s,str) and len(s)<=500 for s in searches) or len(searches)>4:
                    raise ValueError('Invalid search plan')
            if variant in {'semantic_spans', 'planned_semantic', 'role_semantic', 'sentence_semantic'}:
                if args.provider != 'openai':
                    raise ValueError('Semantic retrieval requires the OpenAI provider')
                from capsule.semantic_memory import SemanticMemory
                semantic = SemanticMemory()
                try:
                    packed = semantic.recall(query,sources,max_tokens=args.evidence_tokens,count_tokens=count,queries=searches,speaker=speaker,max_spans=max(24,24*args.evidence_tokens//8192),granularity='fact' if variant == 'sentence_semantic' else 'turn')
                    embedding_usage = {'model':semantic.model,'calls':semantic.api_calls,'input_tokens':semantic.input_tokens}
                    evidence = packed.text
                finally:
                    semantic.close()
            if variant in {'spans', 'global_spans', 'balanced_spans'}:
                packed = pack_working_memory(query, selected if variant == 'spans' else sources, max_tokens=args.evidence_tokens, count_tokens=count, role_policy='balanced' if variant == 'balanced_spans' else 'legacy_personal')
                evidence = packed.text
            evidence = decode(encode(evidence)[:args.evidence_tokens])
            prompt = prompt_for(suite, item, evidence, query, args.reader_policy)
            row = {'suite': suite, 'id': ident, 'stratum': stratum, 'variant': variant,
                   'gold': gold, 'question': query, 'selected_source_ids': [s.source_id for s in selected],
                   'evidence': evidence, 'evidence_tokens': count(evidence), 'prompt': prompt}
            if packed is not None:
                row['span_provenance'] = [{'source_id':s.source_id, 'start':s.start, 'end':s.end, 'role':s.role} for s in packed.spans]
                if variant in {'global_spans', 'balanced_spans', 'semantic_spans', 'planned_semantic', 'role_semantic', 'sentence_semantic'}:
                    row['selected_source_ids'] = list(dict.fromkeys(s.source_id for s in packed.spans))
            if planning is not None:
                row['planning'] = planning
                row['planning_prompt'] = planning_prompt
                row['search_queries'] = searches
                row['speaker_scope'] = speaker
            if embedding_usage is not None:
                row['embedding_usage'] = embedding_usage
            if aggregate is not None:
                row['aggregate'] = asdict(aggregate)
            try:
                exact = aggregate.exact_answer() if variant == 'verified_aggregate' and aggregate is not None else None
                if exact is not None:
                    answer = {'text':exact,'latency_seconds':0.0,'prompt_tokens':0,'completion_tokens':0,
                              'output_truncated':False,'done_reason':'deterministic_operator',
                              'model_calls':0,'note':'Complete-source lexical frequency result; no reader call. Zero latency denotes no generation call, not total processing time.'}
                else:
                    answer = client.generate(prompt, max_tokens=2048, context_tokens=args.context_tokens)
                row.update(answer)
                row['status'] = 'incomplete_output' if answer['output_truncated'] else 'completed'
                if suite == 'ruler':
                    row['score'] = ruler_score(stratum, answer['text'], gold)
                elif suite == 'longbench':
                    row['score'] = float(official_choice(answer['text']) == gold)
                else:
                    row['token_f1_diagnostic'] = token_f1(answer['text'], gold)
                    source_map = {f'source-{i:04d}': sid for i, sid in enumerate(item['haystack_session_ids'])}
                    row['selected_dataset_source_ids'] = [source_map[sid] for sid in row['selected_source_ids']]
                    row['retrieval_recall_all'] = set(item['answer_session_ids']) <= set(row['selected_dataset_source_ids'])
                    with (args.output / f'longmemeval-{variant}-hypotheses.jsonl').open('a') as f:
                        f.write(json.dumps({'question_id': ident, 'hypothesis': answer['text']}) + '\n')
            except Exception as error:
                row.update(status='infrastructure_error', error=str(error))
            rows.append(row)
            with results.open('a') as f:
                f.write(json.dumps(row) + '\n')
            (args.output / 'summary.json').write_text(json.dumps(summarize(rows), indent=2))
            print(json.dumps({k: v for k, v in row.items() if k not in {'evidence', 'prompt', 'gold'}}), flush=True)
        store.close()
    (args.output / 'finished.json').write_text(json.dumps({'finished_at': time.time(), 'attempts': len(rows)}))


if __name__ == '__main__':
    main()

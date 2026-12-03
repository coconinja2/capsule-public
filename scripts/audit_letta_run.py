"""Read-only native Letta trace audit; acknowledgments do not prove memory writes."""
import argparse
import base64
import collections
import json
from pathlib import Path


def audit(run):
    responses = list(run.glob('letta-ingest-*.json'))
    conversations = {json.loads(p.read_text())['conversation_id'] for p in responses}
    models, tools, roles = collections.Counter(), collections.Counter(), collections.Counter()
    failures, compactions = [], 0
    for conversation in sorted(conversations):
        key = base64.urlsafe_b64encode(('conversation:' + conversation).encode()).decode().rstrip('=')
        path = Path('external/letta-state/conversations') / key / 'messages.jsonl'
        for line in path.read_text().splitlines():
            row = json.loads(line)
            compactions += row.get('type') == 'compaction'
            message = row.get('message', {})
            roles[message.get('role', 'other')] += 1
            if message.get('model'):
                models[message['model']] += 1
            for block in message.get('content', []):
                if not isinstance(block, dict):
                    continue
                if block.get('type') == 'toolCall':
                    tools[block.get('name', 'unknown')] += 1
                if message.get('role') == 'toolResult' and (message.get('isError') or
                        'does not exist' in block.get('text', '').lower()):
                    failures.append({'tool': message.get('toolName'), 'text': block.get('text')})
    expected = json.loads((run / 'manifest.json').read_text())['model']
    return {'ingested_sources': len(responses), 'conversations': sorted(conversations),
            'observed_assistant_models': dict(models), 'expected_model': expected,
            'model_mismatches': sorted(set(models) - {expected}),
            'tool_calls': dict(tools), 'tool_failures': failures, 'compactions': compactions,
            'limitations': 'Audit of saved conversation traces only; compaction/subagent model calls may not expose model metadata. Tool invocation is not proof of a successful durable memory write.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run), indent=2))

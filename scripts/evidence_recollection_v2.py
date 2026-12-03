"""Select source-validated recollections before synthesis; never access gold labels."""
import json
import re
from capsule.working_memory import _spans


def validate_recollections(payload,sources):
    by_id={s.source_id:s for s in sources}
    entries=payload.get('excerpts') if isinstance(payload,dict) else None
    if not isinstance(entries,list) or len(entries)>32:raise ValueError('Invalid recollection schema')
    selected=[];invalid=0;seen=set()
    for entry in entries:
        if not isinstance(entry,dict):invalid+=1;continue
        sid=entry.get('source_id');quote=entry.get('quote')
        if sid not in by_id or not isinstance(quote,str) or not quote or len(quote)>1000:
            invalid+=1;continue
        source=by_id[sid];start=source.text.find(quote)
        if start<0:invalid+=1;continue
        end=start+len(quote)
        # Restore local speaker/context while keeping each excerpt bounded.
        turns=list(re.finditer(r'(?m)^(user|assistant|system):',source.text))
        preceding=[m for m in turns if m.start()<=start]
        following=[m for m in turns if m.start()>=end]
        left=preceding[-1].start() if preceding else 0
        right=following[0].start() if following else len(source.text)
        if right-left>2400:left=max(left,start-200);right=min(right,end+200)
        key=(sid,left,right)
        if key in seen:continue
        seen.add(key)
        selected.append({'source_id':sid,'start':left,'end':right,'date':source.timestamp,
                         'text':source.text[left:right]})
    # Reinstating a quote's episode restores attributes stated in other turns,
    # such as the store named before a purchase or a previously given duration.
    selected_ids={s['source_id'] for s in selected}
    for source in sources:
        if source.source_id not in selected_ids:continue
        for span in _spans(source,max_characters=10_000_000):
            if not span.role.startswith('user'):continue
            key=(span.source_id,span.start,span.end)
            if key in seen:continue
            seen.add(key)
            selected.append({'source_id':span.source_id,'start':span.start,'end':span.end,
                             'date':span.timestamp,'text':span.text})
    selected.sort(key=lambda s:(s['date'] or '',s['source_id'],s['start']))
    text='\n\n'.join(f"[source={s['source_id']}; date={s['date']}; offsets={s['start']}:{s['end']}]\n{s['text']}" for s in selected)
    return text,selected,invalid


def recollect(query,sources,evidence,client,question_date):
    prompt=('Find the recorded evidence needed to answer the question. Do not answer it. '
            'Scan both retrieved dialogue and the full user episode history. Select specific recorded facts, not generic advice. '
            'For personal advice, look for the user actual experiences, preferences, possessions and constraints related to the question. '
            'For counts or totals, collect all distinct contributing events and quantities, including repeated mentions needed to identify duplicates. '
            'For time questions, collect event descriptions with relative dates, and distinguish event dates from conversation dates. '
            'For changes, collect conflicting old and new statements. For named people, locations or objects, verify that the requested entity appears in evidence; do not accept a question premise as fact. '
            'Include relevant assistant-authored material when the question asks about prior recommendations or assistant content. '
            'Return only JSON {"excerpts":[{"source_id":"source-0000","quote":"exact verbatim excerpt"}]}. '
            'Use at most 32 excerpts, each ideally under 450 characters. Copy quotes exactly, without ellipses or paraphrases. '
            'If no relevant evidence exists return an empty excerpts array.\nQuestion date: '+str(question_date)+'\nQuestion: '+query+'\nEVIDENCE:\n'+evidence)
    selection=client.generate(prompt,max_tokens=6144,context_tokens=65536)
    try:
        if selection.get('output_truncated'):raise ValueError('Truncated recollection')
        content=selection['text'].strip().removeprefix('```json').removesuffix('```').strip()
        payload=json.loads(content)
        text,spans,invalid=validate_recollections(payload,sources)
        if invalid:raise ValueError('At least one proposed excerpt was not a valid exact source quote')
        return text or 'No source excerpts supporting the requested facts were found.',{
            'selection':selection,'validated_spans':spans,'fallback':False,
            'selected_source_ids':list(dict.fromkeys(s['source_id'] for s in spans))}
    except (ValueError,TypeError,KeyError) as exc:
        return evidence,{'selection':selection,'fallback':True,'reason':str(exc)}

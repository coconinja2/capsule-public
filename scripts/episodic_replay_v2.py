"""Compact, chronologically ordered replay with exact excerpt provenance."""
import re
from capsule.working_memory import _spans


def replay_evidence(query,sources,retrieved,*,encoding,max_tokens):
    if max_tokens<512:raise ValueError('Replay needs at least 512 evidence tokens')
    count=lambda text:len(encoding.encode(text,disallowed_special=()))
    sources=list(sources)
    order={s.source_id:i for i,s in enumerate(sources)}
    dialogue='\n\n'.join(f'[source={s.source_id}; date={s.timestamp}]\n{s.text}' for s in retrieved)
    dialogue=encoding.decode(encoding.encode(dialogue,disallowed_special=())[:min(8192,max_tokens//3)])
    prefix=('RETRIEVED DIALOGUE:\n'+dialogue+'\n\nCHRONOLOGICAL USER EPISODES:\n'
            'Dates below are conversation dates, not necessarily the dates of events mentioned within them. '
            'Repeated mentions can describe one event. Excerpts marked CONTEXT include text preceding a user statement.\n')
    spans=[span for source in sources for span in _spans(source,max_characters=10_000_000) if span.role.startswith('user')]
    def chronology(i):
        s=spans[i]
        return (s.timestamp or '',order[s.source_id],s.start)
    def render(indices):
        parts=[];last=None
        for i in sorted(indices,key=chronology):
            s=spans[i]
            if s.source_id!=last:
                parts.append(f'[source={s.source_id}; date={s.timestamp}]');last=s.source_id
            parts.append(('CONTEXT: ' if s.role=='user_context' else '')+s.text.rstrip())
        return '\n'.join(parts)
    chosen=list(range(len(spans)))
    full=prefix+render(chosen)
    if count(full)>max_tokens:
        terms=set(re.findall(r'\w+',query.lower()))-set('i my me the a an how many much what is did do have of in on to and'.split())
        ranked=sorted(chosen,key=lambda i:-len(terms & set(re.findall(r'\w+',spans[i].text.lower()))))
        chosen=[];used=count(prefix)
        for i in ranked:
            # Conservative per-excerpt cost; repeated headers overestimate overhead.
            charge=count(spans[i].render())+8
            if used+charge<=max_tokens:chosen.append(i);used+=charge
        full=prefix+render(chosen)
    while count(full)>max_tokens and chosen:
        chosen.pop();full=prefix+render(chosen)
    return full,{'user_episodes_total':len(spans),'user_episodes_retained':len(chosen),
        'complete_user_replay':len(chosen)==len(spans),
        'selected_source_ids':list(dict.fromkeys([s.source_id for s in retrieved]+[spans[i].source_id for i in chosen])),
        'span_provenance':[{'source_id':spans[i].source_id,'start':spans[i].start,'end':spans[i].end,'role':spans[i].role} for i in chosen]}

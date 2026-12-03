"""Evidence-preserving replay of user episodes alongside retrieved dialogue.

This experimental view exposes the broader user history without removing the
assistant context needed for assistant-authored answers. No reference labels or
benchmark categories are inputs.
"""
import re
from capsule.working_memory import _spans


def replay_evidence(query, sources, retrieved, *, encoding, max_tokens):
    encode=lambda text:encoding.encode(text,disallowed_special=())
    count=lambda text:len(encode(text))
    sources=list(sources)
    dialogue='\n\n'.join(f'[source={s.source_id}; date={s.timestamp}]\n{s.text}' for s in retrieved)
    dialogue=encoding.decode(encode(dialogue)[:min(8192,max_tokens//3)])
    heading='RETRIEVED DIALOGUE (user statements and assistant responses):\n'
    ledger_heading='\n\nUSER EPISODE REPLAY (exact source excerpts; repeated mentions may describe the same event):\n'
    available=max_tokens-count(heading+dialogue+ledger_heading)-32
    spans=[span for source in sources for span in _spans(source,max_characters=10_000_000) if span.role.startswith('user')]
    sizes=[count(span.render())+2 for span in spans]
    # Use full user episodes when they fit. Overflow prioritizes lexical cues,
    # with stable source order for tied candidates and final chronology.
    terms=set(re.findall(r'\w+',query.lower()))-set('i my me the a an how many much what is did do have of in on to and'.split())
    order=list(range(len(spans)))
    if sum(sizes)>available:
        order.sort(key=lambda i:-len(terms & set(re.findall(r'\w+',spans[i].text.lower()))))
    chosen=[];used=0
    for i in order:
        if used+sizes[i]<=available:chosen.append(i);used+=sizes[i]
    chosen.sort()
    evidence=heading+dialogue+ledger_heading+'\n\n'.join(spans[i].render() for i in chosen)
    while count(evidence)>max_tokens and chosen:
        chosen.pop()
        evidence=heading+dialogue+ledger_heading+'\n\n'.join(spans[i].render() for i in chosen)
    return evidence,{'user_episodes_total':len(spans),'user_episodes_retained':len(chosen),
        'complete_user_replay':len(chosen)==len(spans),'selected_source_ids':list(dict.fromkeys([s.source_id for s in retrieved]+[spans[i].source_id for i in chosen]))}

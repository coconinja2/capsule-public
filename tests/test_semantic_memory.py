import numpy as np
from capsule.semantic_memory import SemanticMemory
from capsule.working_memory import MemorySource


def test_semantic_window_retains_exact_source_and_respects_budget():
    memory=SemanticMemory.__new__(SemanticMemory)
    memory.vectors=lambda texts:np.asarray([[1,0] if ('employment' in t or t=='career history') else [0,1] for t in texts],dtype=np.float32)
    sources=[MemorySource('neutral-0','user: The weather is sunny.'),
             MemorySource('neutral-1','user: My employment started nine years ago.\nassistant: Congratulations.')]
    result=memory.recall('career history',sources,max_tokens=30,count_tokens=lambda s:len(s.split()))
    assert 'employment started nine years ago' in result.text
    assert result.token_count<=30
    original={s.source_id:s.text for s in sources}
    for span in result.spans:assert original[span.source_id][span.start:span.end]==span.text


def test_empty_sources_make_no_embedding_call():
    memory=SemanticMemory.__new__(SemanticMemory)
    memory.vectors=lambda _:(_ for _ in ()).throw(AssertionError('Unexpected API call'))
    result=memory.recall('question',[],max_tokens=100,count_tokens=len)
    assert result.text==''


def test_planned_query_can_retrieve_fact_missing_from_original_cue():
    memory=SemanticMemory.__new__(SemanticMemory)
    mapping={'user: weather information':[0.8,0.6], 'user: nine years total employment':[0,1],
             'current job':[1,0], 'total career duration':[0,1]}
    memory.vectors=lambda texts:np.asarray([mapping[t] for t in texts],dtype=np.float32)
    sources=[MemorySource('weather','user: weather information'),MemorySource('career','user: nine years total employment')]
    result=memory.recall('current job',sources,max_tokens=10,count_tokens=lambda s:len(s.split()),queries=['total career duration'])
    assert result.spans[0].source_id=='career'


def test_atomic_user_spans_separate_facts_from_unrelated_requests():
    from capsule.semantic_memory import fact_spans
    text="user: I've worked professionally for nine years and I'm using a notebook. Can you suggest task apps?\nassistant: Try a planner."
    spans=list(fact_spans([MemorySource('source-1',text)]))
    assert any('nine years' in s.text and 'notebook' not in s.text for s in spans)
    assert any(s.role=='assistant' for s in spans)
    for s in spans:assert text[s.start:s.end]==s.text

import pytest
from capsule.aggregates import frequency_request, word_frequency_evidence
from capsule.working_memory import MemorySource


def test_global_frequency_preserves_multiplicity_and_provenance():
    result = word_frequency_evidence([MemorySource('a', 'Red red blue.'), MemorySource('b', 'BLUE green blue 123.')], 2)
    assert [(x.word,x.count) for x in result.frequencies] == [('blue',3),('red',2)]
    assert result.frequencies[0].source_counts == (('a',1),('b',2))
    assert not result.cutoff_tied


def test_cutoff_ties_are_not_arbitrarily_hidden():
    result = word_frequency_evidence([MemorySource('a','oak ash elm')], 2)
    assert result.cutoff_tied and len(result.frequencies) == 3
    assert word_frequency_evidence([],2).frequencies == ()


def test_duplicate_sources_cannot_silently_inflate_counts():
    with pytest.raises(ValueError):
        word_frequency_evidence([MemorySource('a','red'),MemorySource('a','red')],1)


def test_intent_does_not_confuse_semantic_counts_with_word_counts():
    assert frequency_request('What are the 10 most common words in the list?') == 10
    assert frequency_request('What are the three most frequently appeared words?') == 3
    assert frequency_request('How many antique items did I inherit?') is None
    assert frequency_request('What are the top 1000 frequent words?') is None


def test_exact_answer_preserves_words_and_abstains_on_ambiguous_cutoff():
    evidence = word_frequency_evidence([MemorySource('x','bloomer bloomer denominator denominator other')],2)
    assert evidence.exact_answer() == 'bloomer, denominator'
    tied = word_frequency_evidence([MemorySource('x','oak ash elm')],2)
    assert tied.exact_answer() is None

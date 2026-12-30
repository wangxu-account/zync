'''Tests for the approximate tokenizer.'''

from zync.tokens import count_tokens, token_spans


def test_counts_words_punctuation_and_cjk():
    assert count_tokens('Hello world!') == 3
    assert count_tokens('你好，世界！') == 6
    assert count_tokens('') == 0
    assert count_tokens('   \n\t') == 0
    assert count_tokens('supercalifragilistic') == 1


def test_token_spans_match_count_and_cover_text():
    text = 'RAG (retrieval-augmented generation) 检索增强生成!\n`code` 123'
    spans = token_spans(text)
    assert len(spans) == count_tokens(text)
    assert all(text[start:end].strip() for start, end in spans)
    pieces = [text[start:end] for start, end in spans]
    assert pieces[:6] == ['RAG', '(', 'retrieval', '-', 'augmented', 'generation']
    assert '检索' == ''.join(pieces[7:9])


def test_cjk_is_counted_per_character_and_latin_per_word():
    assert count_tokens('hello world') == 2
    assert count_tokens('hello, world') == 3
    assert count_tokens('hello world hello world') == 4
    assert count_tokens('中') == 1
    assert count_tokens('中文测试') == 4

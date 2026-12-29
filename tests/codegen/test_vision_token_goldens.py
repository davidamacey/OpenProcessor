"""vision_token_goldens.py: the token numbers the engine's tokenizer is held to.

The generator reads the tokenizer files the image build downloads, from the Hugging Face cache
(fetched once, as ``tests/curation/test_pe_text_tokenizer.py`` does).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import ftfy
import pytest
import vision_token_goldens as gen


if TYPE_CHECKING:
    from pathlib import Path


COMMITTED: dict[str, Any] = json.loads(gen.OUT.read_text(encoding='utf-8'))
CASES: list[dict[str, Any]] = COMMITTED['cases']
TOWERS: dict[str, dict[str, Any]] = COMMITTED['towers']
START, END = 49406, 49407
#: ftfy's fixes of characters, as its explanation names them. Surrogates are not among them: a
#: text that holds one is not text the engine can be sent.
CHARACTER_FIXES = {
    'unescape_html', 'fix_c1_controls', 'fix_latin_ligatures', 'fix_character_width',
    'uncurl_quotes', 'fix_line_breaks', 'remove_terminal_escapes', 'remove_control_chars', 'NFC',
}  # fmt: skip


def test_the_committed_file_is_what_the_generator_renders() -> None:
    assert gen.main(['--check']) == 0


def test_one_changed_number_fails_the_check(tmp_path: Path) -> None:
    text = gen.OUT.read_text(encoding='utf-8')
    changed = text.replace(f'"ids": [{START}, ', f'"ids": [{START + 1}, ', 1)
    assert changed != text
    stale = tmp_path / 'token_ids.json'
    stale.write_text(changed, encoding='utf-8')
    assert gen.main(['--check', '--out', str(stale)]) == 1


def test_the_tokenizer_is_built_from_the_vocabulary_and_merges_only() -> None:
    _repo, _revision, files = gen.pinned_download()
    assert {'vocab.json', 'merges.txt'} <= set(files)
    assert 'tokenizer.json' not in files
    assert COMMITTED['tokenizer']['files'] == files


def test_the_corpus_is_large_and_holds_each_kind_of_text_once() -> None:
    texts = [c['text'] for c in CASES]
    assert len(texts) >= 300
    assert len(set(texts)) == len(texts)
    assert {c['kind'] for c in CASES} >= {
        'recorded', 'class_name', 'caption', 'empty', 'accents', 'emoji', 'arabic', 'japanese',
        'html', 'control', 'end_mark', 'long', 'mojibake', 'typography',
    }  # fmt: skip
    assert '' in texts
    assert '<|endoftext|>' in texts


@pytest.mark.parametrize('tower', ['pe', 'mobileclip'])
def test_each_row_fills_the_context_and_a_cut_text_keeps_its_end_mark(tower: str) -> None:
    context = TOWERS[tower]['context_length']
    cut = 0
    for case in CASES:
        row, count = case[tower]['ids'], case[tower]['token_count']
        assert len(row) == context
        assert row[0] == START
        if count > context:
            cut += 1
            assert row[-1] == END
        else:
            assert row[count - 1] == END
            assert not any(row[count:])
    assert cut >= 3


def test_the_pe_numbers_agree_with_the_ones_recorded_from_pe_itself() -> None:
    """A second witness: ``pe_text_ids.json`` was recorded from PE's own tokenizer."""
    recorded = json.loads(gen.RECORDED.read_text(encoding='utf-8'))['cases']
    by_text = {c['text']: c['pe']['ids'] for c in CASES}
    assert [r['text'] for r in recorded if by_text[r['text']] != r['ids']] == []


def test_the_mark_is_on_exactly_the_lines_whose_cleaning_needs_the_repair() -> None:
    wrong = [
        c['text']
        for c in CASES
        if c['pe'].get('known_difference', False)
        != (gen.clean_without_repair(c['text']) != c['pe']['cleaned'])
    ]
    assert wrong == []


def test_the_marked_lines_are_broken_encodings_only() -> None:
    marked = [c for c in CASES if c['pe'].get('known_difference')]
    assert marked
    assert {c['kind'] for c in marked} <= {'mojibake', 'recorded'}
    # Each names a step that is not one of the character fixes: a part of the repair.
    assert all(set(c['pe']['ftfy_steps']) - CHARACTER_FIXES for c in marked)
    assert not any('known_difference' in c['mobileclip'] for c in CASES)


def test_the_corpus_holds_a_line_for_every_character_fix_the_engine_makes() -> None:
    made = {
        step.parameter
        for c in CASES
        for step in ftfy.fix_and_explain(c['text'], fix_encoding=False).explanation or []
    }
    assert made == CHARACTER_FIXES

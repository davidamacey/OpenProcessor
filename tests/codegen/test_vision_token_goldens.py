"""vision_token_goldens.py: the token numbers the engine's tokenizer is held to.

The generator reads the tokenizer files the image build downloads, from the Hugging Face cache
(fetched once, as ``tests/curation/test_pe_text_tokenizer.py`` does).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
import vision_token_goldens as gen


if TYPE_CHECKING:
    from pathlib import Path


COMMITTED: dict[str, Any] = json.loads(gen.OUT.read_text(encoding='utf-8'))
CASES: list[dict[str, Any]] = COMMITTED['cases']
TOWERS: dict[str, dict[str, Any]] = COMMITTED['towers']
START, END = 49406, 49407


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


def test_a_known_difference_names_the_fix_the_engine_does_not_make() -> None:
    marked = [c for c in CASES if c['pe'].get('known_difference')]
    assert 0 < len(marked) < len(CASES) // 5
    assert all(c['pe']['ftfy_steps'] for c in marked)
    assert {c['kind'] for c in marked} >= {'mojibake', 'typography', 'control'}
    assert not any('known_difference' in c['mobileclip'] for c in CASES)
    assert not any(c['pe'].get('known_difference') for c in CASES if c['kind'] == 'class_name')

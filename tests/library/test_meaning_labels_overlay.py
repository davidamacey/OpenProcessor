"""The shipped labels of the meanings in the five languages (examples/meanings/labels.json): complete,
validated, read after a library's own label and never before an edited one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest

from src.domain.query_sentence_text import shipped_languages
from src.schemas.curation.library_create import MeaningKind
from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.library.meanings import document, shipped_labels


DEFAULT = Path(__file__).resolve().parents[2] / 'examples' / 'meanings' / 'default.json'


def _shipped() -> MeaningSetBody:
    return MeaningSetBody.model_validate(json.loads(DEFAULT.read_text(encoding='utf-8')))


def test_every_meaning_has_a_label_in_every_shipped_language() -> None:
    for entry in _shipped().meanings:
        for code in shipped_languages():
            assert shipped_labels.meaning_label(entry.name, code), (entry.name, code)


def test_every_meaning_kind_has_a_heading_in_every_shipped_language() -> None:
    for kind in get_args(MeaningKind):
        for code in shipped_languages():
            assert shipped_labels.overlay()['group_labels'][kind][code], (kind, code)


def test_english_and_unknown_names_have_no_shipped_label() -> None:
    assert shipped_labels.meaning_label('snow', 'en') is None
    assert shipped_labels.meaning_label('no_such_meaning', 'es') is None


def _raw(**over: object) -> dict[str, object]:
    base: dict[str, object] = {'meanings': {'snow': {'es': 'Nieve'}}, 'group_labels': {}}
    return {**base, **over}


def test_a_name_that_is_no_shipped_meaning_fails_validation() -> None:
    with pytest.raises(shipped_labels.ShippedLabelsError):
        shipped_labels.validated(_raw(meanings={'nope': {'es': 'x'}}), {'snow'}, {'es'})


def test_a_code_that_is_no_shipped_language_fails_validation() -> None:
    with pytest.raises(shipped_labels.ShippedLabelsError):
        shipped_labels.validated(_raw(meanings={'snow': {'it': 'Neve'}}), {'snow'}, {'es'})


def test_an_empty_label_and_an_unknown_kind_fail_validation() -> None:
    with pytest.raises(shipped_labels.ShippedLabelsError):
        shipped_labels.validated(_raw(meanings={'snow': {'es': ' '}}), {'snow'}, {'es'})
    with pytest.raises(shipped_labels.ShippedLabelsError):
        shipped_labels.validated(_raw(group_labels={'bogus': {'es': 'x'}}), {'snow'}, {'es'})


def _body(**stored: dict[str, str]) -> MeaningSetBody:
    shipped = _shipped()
    for entry in shipped.meanings:
        if entry.name in stored:
            entry.labels.update(stored[entry.name])
    return shipped


def test_named_by_reads_the_shipped_label_of_the_language() -> None:
    assert document.named_by(_body(), 'nieve', 'es') == 'snow'
    assert document.named_by(_body(), 'dia de playa', 'es') == 'beach_day'
    assert document.named_by(_body(), 'pique nique', 'fr') == 'picnic'
    assert document.named_by(_body(), '海滩日', 'zh') == 'beach_day'


def test_named_by_prefers_a_stored_label_of_the_language_over_the_shipped_one() -> None:
    body = _body(snow={'es': 'Blanco'})
    assert document.named_by(body, 'blanco', 'es') == 'snow'
    assert document.named_by(body, 'nieve', 'es') is None


def test_named_by_still_reads_the_stored_english_label_and_other_languages_stay_apart() -> None:
    assert document.named_by(_body(), 'snow', 'es') == 'snow'
    assert document.named_by(_body(), 'nieve', 'fr') is None
    assert document.named_by(_body(), 'neige', 'fr') == 'snow'


def test_a_meaning_with_no_shipped_label_is_named_by_its_english_label() -> None:
    body = _shipped()
    body.meanings[0].name = 'added_later'
    assert document.named_by(body, body.meanings[0].labels['en'].casefold(), 'es') == 'added_later'

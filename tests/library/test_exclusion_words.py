"""The words of the exclusion screens are served with the rules (ruling 20): every level, kind of
subject, kind of evidence and sweep result the wire names has its words, once, in the screens'
order, and ``GET {L}/exclusions`` carries them."""

from __future__ import annotations

import re
from typing import get_args

from src.schemas.curation.library_curate import (
    Evidence,
    ExclusionLevel,
    ExclusionRules,
    ExclusionSubjectKind,
    SweepState,
)
from src.services.library.exclusion_words import EXCLUSION_OPTIONS


def test_every_code_the_wire_names_has_its_words_once() -> None:
    options = EXCLUSION_OPTIONS
    assert [w.value for w in options.levels] == list(get_args(ExclusionLevel))
    assert [w.value for w in options.subject_kinds] == list(get_args(ExclusionSubjectKind))
    assert [w.value for w in options.evidence] == list(get_args(Evidence))
    assert [w.value for w in options.sweep_states] == list(get_args(SweepState))


def test_each_level_and_kind_has_a_sentence_case_label_and_says_what_it_does() -> None:
    words = [(w.label, w.help) for w in EXCLUSION_OPTIONS.levels]
    words += [(w.label, w.help) for w in EXCLUSION_OPTIONS.subject_kinds]
    for label, help_text in words:
        assert re.fullmatch(r'[A-Z][a-z]+( [a-z]+)*', label), label
        assert len(help_text) > 15, label
        assert help_text.endswith('.'), label


def test_the_rules_answer_requires_the_words() -> None:
    schema = ExclusionRules.model_json_schema()
    assert 'options' in schema['required']
    assert ExclusionRules(rules=[], options=EXCLUSION_OPTIONS).options.levels[2].label == 'Hide'

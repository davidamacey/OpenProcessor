"""``compare_facts``: the measured signals of a photo as served sentences, nothing guessed."""

from __future__ import annotations

from src.domain.blur_cause import ALL_SOFT_WORDS, Cause
from src.domain.compare_facts import compare_facts, quality_facts


def test_each_measured_signal_is_one_fact_in_a_fixed_order() -> None:
    facts = compare_facts(412.4, 0.034, 88.6)
    assert [(f.label, f.value) for f in facts] == [
        ('Sharpness', '412'),
        ('Face sharpness', '89'),
        ('Clipped pixels', '3%'),
    ]
    assert facts[0].text == 'Sharpness of the whole photo: 412'
    assert facts[2].text == 'Share of pixels that are pure black or white: 3%'


def test_a_signal_nobody_measured_is_absent() -> None:
    assert compare_facts(None, None, None) == []
    assert [f.label for f in compare_facts(10.0, None, None)] == ['Sharpness']
    assert [f.label for f in compare_facts(None, 0.5, None)] == ['Clipped pixels']


def test_a_sharpness_of_zero_is_a_measurement() -> None:
    assert [f.value for f in compare_facts(0.0, 0.0, 0.0)] == ['0', '0', '0%']


def test_the_cause_and_the_smile_count_join_the_facts_in_a_fixed_place() -> None:
    facts = compare_facts(10.0, 0.5, 9.0, (2, 3), Cause('all_soft', ALL_SOFT_WORDS))
    assert [f.label for f in facts] == [
        'Sharpness',
        'Why it is soft',
        'Face sharpness',
        'Smiles',
        'Clipped pixels',
    ]
    assert facts[1].text == ALL_SOFT_WORDS
    assert (facts[3].value, facts[3].text) == ('2 of 3', 'Smiling faces: 2 of 3')


def test_no_judged_face_and_no_cause_give_no_quality_fact_and_no_eyes_fact_exists() -> None:
    assert quality_facts(None, None) == []
    assert quality_facts((0, 0), None) == []
    assert [f.label for f in quality_facts((0, 2), None)] == ['Smiles']
    every = quality_facts((1, 2), Cause('all_soft', ALL_SOFT_WORDS))
    assert not any('eye' in f.label.lower() for f in every)

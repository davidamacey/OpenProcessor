"""``compare_facts``: the measured signals of a photo as served sentences, nothing guessed."""

from __future__ import annotations

from src.domain.compare_facts import compare_facts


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

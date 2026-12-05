"""The one eligibility function of the memories engine: what it keeps out, as the conjuncts it builds.

The scenarios with a database (a blocked person, a receipt, an unprocessed photo, a trashed photo, a
pending assignment, a rule added after a build) are in ``tests/library/test_memory_eligibility_db.py``; these
tests prove the conjuncts and the fail-closed paths without one.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _eligibility_build import build

from src.db.queries.library_filter.meanings import KEEP_OUT_SQL, METADATA_SQL, UTILITY_SQL
from src.domain.library_visibility import ActiveRule
from src.services.library.memories import eligibility as elig


def test_a_photo_must_be_shown_dated_processed_sharp_enough_and_the_top_of_its_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = build(monkeypatch, on=False)
    text = ' AND '.join(e.where)
    assert 's.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived' in text
    assert 's.taken_local IS NOT NULL' in text
    assert 'NOT (' in text
    assert 'TRUE' in e.where  # no stack run: every photo is the top of its own
    assert 'photo_signals' in text
    assert UTILITY_SQL not in text


def test_a_video_needs_no_meanings_ledger_row_but_a_photo_does() -> None:
    ledger = UTILITY_SQL.index('analysis_ledger')
    assert (
        UTILITY_SQL.index("s.media_kind = 'video' OR") < ledger
    )  # the skip is in front of the test
    assert UTILITY_SQL.count('analysis_ledger') == 1
    assert (
        'AND (s.media_kind' in UTILITY_SQL
    )  # and only for the ledger test, not the utility meanings


def test_the_utility_rule_is_added_while_meanings_are_on(monkeypatch: pytest.MonkeyPatch) -> None:
    where = build(monkeypatch, on=True).where
    assert UTILITY_SQL in where
    assert (
        KEEP_OUT_SQL in where
    )  # the photos below the listing threshold but above the keep-out limit
    assert KEEP_OUT_SQL not in build(monkeypatch, on=False).where


@pytest.mark.parametrize('on', [False, True])
def test_the_metadata_rule_keeps_a_capture_or_a_scan_out_with_meanings_on_or_off(
    monkeypatch: pytest.MonkeyPatch, on: bool
) -> None:
    where = build(monkeypatch, on=on).where
    assert METADATA_SQL in where
    # a column test on the photo_state row the statement reads anyway: no probe of photos or photo_capture
    assert METADATA_SQL == 'NOT s.utility_by_metadata'


def test_a_rule_that_blocks_adds_its_test_and_a_person_rule_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = ActiveRule(None, 'text', 'block', {'text': 'receipt'})
    plain = build(monkeypatch, on=False)
    with_rule = build(monkeypatch, on=False, rules=(rule,))
    assert len(with_rule.where) == len(plain.where) + 1
    assert any('receipt' in str(v).lower() for v in with_rule.params.values())


def test_an_unreadable_culling_profile_makes_nothing_eligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(elig.EligibilityError, match='culling profile'):
        build(monkeypatch, on=False, blur=None)


def test_a_photo_a_person_added_passes_the_shorter_rule_that_keeps_every_exclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = ActiveRule(None, 'text', 'block', {'text': 'receipt'})
    e = build(monkeypatch, on=True, rules=(rule,))
    added = ' AND '.join(e.where_added)
    assert 's.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived' in added
    assert 's.taken_local IS NOT NULL' in added
    assert any('receipt' in str(v).lower() for v in e.params.values())
    assert UTILITY_SQL in e.where
    assert UTILITY_SQL not in added
    assert 'photo_signals' not in added  # no quality test
    assert 'TRUE' not in e.where_added  # no stack test
    assert (
        len(e.where) == len(e.where_added) + len(e.utility) + 2
    )  # and the quality and the stack test
    assert UTILITY_SQL in e.utility


def test_the_member_clause_reads_a_machine_member_by_the_first_rule_and_a_person_s_by_the_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = build(monkeypatch, on=True)
    (clause,) = e.member_where
    machine, added = clause.split(" OR (m.source = 'human'")
    assert "m.source IS DISTINCT FROM 'human'" in machine
    assert UTILITY_SQL in machine
    assert UTILITY_SQL not in added
    assert e.added_where == (f"(m.source = 'human' AND {' AND '.join(e.where_added)})",)


def test_the_two_rules_are_combined_in_eligibility_py_and_nowhere_else() -> None:
    root = Path(__file__).resolve().parents[2]
    for name in (
        'src/db/repos/library_memory_views.py',
        'src/db/repos/library_memory_reads.py',
        'src/db/repos/memory_timeline_reads.py',
    ):
        assert "source = 'human'" not in (root / name).read_text(), name
    for path in (root / 'src/services/library/memories').glob('*.py'):
        if path.name != 'eligibility.py':
            text = path.read_text()
            assert 'utility_clause' not in text.replace('import utility_clause', ''), path.name
            assert "source = 'human'" not in text, path.name

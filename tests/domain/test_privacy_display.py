"""The privacy display decision core (plan 15 section 4.2): actions per subject and surface, and the text gate.

Every action starts at ``show``. ``effective_action`` is the one reader of a row; a row that does not parse, or an
action outside the list, raises: no reader guesses ``show`` (fail closed).
"""

from __future__ import annotations

import itertools
from typing import get_args

import pytest

from src.domain import privacy_display as pd


SUBJECTS = get_args(pd.Subject)
SURFACES = get_args(pd.Surface)
ACTIONS = get_args(pd.Action)
COLUMNS = {
    ('face', 'in_app'): 'face_in_app',
    ('face', 'shares'): 'face_shares',
    ('face', 'exports'): 'face_exports',
    ('plate', 'in_app'): 'plate_in_app',
    ('plate', 'shares'): 'plate_shares',
    ('plate', 'exports'): 'plate_exports',
}


def _row(**changed: str) -> dict[str, str]:
    return {**dict.fromkeys(COLUMNS.values(), 'show'), **changed}


def test_the_vocabulary_is_the_plans() -> None:
    assert ACTIONS == ('show', 'blur', 'hide')
    assert SUBJECTS == ('face', 'plate')
    assert SURFACES == ('in_app', 'shares', 'exports')
    assert pd.ACTION_COLUMNS == COLUMNS


def test_a_project_with_no_row_shows_everything() -> None:
    values = pd.PrivacyValues()
    assert all(
        pd.effective_action(values, s, f) == 'show'
        for s, f in itertools.product(SUBJECTS, SURFACES)
    )


@pytest.mark.parametrize(('subject', 'surface'), list(itertools.product(SUBJECTS, SURFACES)))
@pytest.mark.parametrize('action', ACTIONS)
def test_each_subject_and_surface_reads_its_own_column(
    subject: pd.Subject, surface: pd.Surface, action: pd.Action
) -> None:
    values = pd.parse_values(_row(**{COLUMNS[subject, surface]: action}))
    for other_subject, other_surface in itertools.product(SUBJECTS, SURFACES):
        got = pd.effective_action(values, other_subject, other_surface)
        want = action if (other_subject, other_surface) == (subject, surface) else 'show'
        assert got == want, (subject, surface, other_subject, other_surface)


@pytest.mark.parametrize('bad', ['', 'SHOW', 'cover', 'hidden', 'none', ' blur'])
def test_an_action_outside_the_list_raises(bad: str) -> None:
    with pytest.raises(pd.PrivacyRowError):
        pd.parse_values(_row(plate_shares=bad))


@pytest.mark.parametrize('column', sorted(COLUMNS.values()))
def test_a_row_missing_a_column_raises(column: str) -> None:
    row = _row()
    del row[column]
    with pytest.raises(pd.PrivacyRowError):
        pd.parse_values(row)


def test_a_null_action_raises() -> None:
    with pytest.raises(pd.PrivacyRowError):
        pd.parse_values({**_row(), 'face_in_app': None})


def test_a_value_that_is_not_text_raises() -> None:
    with pytest.raises(pd.PrivacyRowError):
        pd.parse_values({**_row(), 'face_exports': 1})


def test_an_action_outside_the_list_never_reaches_the_reader() -> None:
    with pytest.raises(pd.PrivacyRowError):
        pd.PrivacyValues(plate_in_app='cover')  # type: ignore[arg-type]
    with pytest.raises(pd.PrivacyRowError):
        pd.effective_action(pd.PrivacyValues(), 'plate', 'screen')  # type: ignore[arg-type]
    with pytest.raises(pd.PrivacyRowError):
        pd.effective_action(pd.PrivacyValues(), 'vehicle', 'in_app')  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ('first', 'second', 'stricter'),
    [
        ('show', 'show', 'show'),
        ('show', 'blur', 'blur'),
        ('blur', 'show', 'blur'),
        ('blur', 'hide', 'hide'),
        ('hide', 'blur', 'hide'),
        ('show', 'hide', 'hide'),
        ('hide', 'hide', 'hide'),
    ],
)
def test_the_stricter_action_wins(first: pd.Action, second: pd.Action, stricter: pd.Action) -> None:
    assert pd.stricter(first, second) == stricter


def test_a_file_through_a_share_takes_the_stricter_of_shares_and_exports() -> None:
    values = pd.parse_values(_row(face_shares='blur', face_exports='hide', plate_shares='hide'))
    assert pd.share_file_action(values, 'face') == 'hide'
    assert pd.share_file_action(values, 'plate') == 'hide'
    values = pd.parse_values(_row(face_shares='hide', face_exports='blur'))
    assert pd.share_file_action(values, 'face') == 'hide'
    assert pd.share_file_action(pd.PrivacyValues(), 'plate') == 'show'


def test_the_order_is_show_blur_hide() -> None:
    assert pd.ACTION_ORDER == ('show', 'blur', 'hide')


@pytest.mark.parametrize('action', ACTIONS)
@pytest.mark.parametrize('switch', [None, True, False])
def test_text_is_served_only_for_show_and_then_only_when_the_switch_is_not_false(
    action: pd.Action, switch: bool | None
) -> None:
    served = pd.text_served(action, switch)
    assert served == (action == 'show' and switch is not False)


def test_text_in_the_app_has_no_switch() -> None:
    assert pd.text_served('show', None) is True
    assert pd.text_served('blur', None) is False
    assert pd.text_served('hide', None) is False


def test_a_share_with_include_plate_text_true_still_hides_text_under_blur() -> None:
    assert pd.text_served('show', True) is True
    assert pd.text_served('blur', True) is False
    assert pd.text_served('hide', True) is False
    assert pd.text_served('show', False) is False


def test_a_switch_that_is_not_a_bool_raises() -> None:
    with pytest.raises(pd.PrivacyRowError):
        pd.text_served('show', 1)  # type: ignore[arg-type]

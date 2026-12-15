"""The switch that parks covering of what leaves the account (owner decision 13 Dec 2026): while
``OUTBOUND_COVERS_ENABLED`` is off, no send has a style, whatever the privacy row says."""

from __future__ import annotations

import itertools
from typing import Literal, get_args

import pytest

from src.domain import redaction as r
from src.domain.privacy_display import Action, PrivacyValues, Subject


ACTIONS = get_args(Action)
SENDS = get_args(r.Send)


def test_the_switch_is_off_in_this_release() -> None:
    assert r.OUTBOUND_COVERS_ENABLED is False


@pytest.mark.parametrize('sends', SENDS)
@pytest.mark.parametrize(('shares', 'exports'), list(itertools.product(ACTIONS, ACTIONS)))
def test_no_send_has_a_style_while_the_switch_is_off(
    sends: r.Send, shares: Action, exports: Action
) -> None:
    values = PrivacyValues(
        face_shares=shares, plate_shares=shares, face_exports=exports, plate_exports=exports
    )
    wanted = r.styles(values, sends)
    assert wanted.is_show
    assert wanted.by_kind() == {}


@pytest.mark.parametrize('sends', SENDS)
def test_the_styles_of_the_row_apply_again_with_the_switch_on(
    sends: r.Send, outbound_covers_on: None
) -> None:
    values = PrivacyValues(
        face_shares='blur', plate_shares='hide', face_exports='blur', plate_exports='hide'
    )
    assert not r.styles(values, sends).is_show


@pytest.mark.parametrize('subject', ['face', 'plate'])
@pytest.mark.parametrize('surface', ['shares', 'exports'])
@pytest.mark.parametrize('stored', ACTIONS)
def test_the_outbound_action_is_show_while_the_switch_is_off_whatever_the_row_says(
    subject: Subject, surface: Literal['shares', 'exports'], stored: Action
) -> None:
    values = PrivacyValues(**{f'{subject}_{surface}': stored})
    assert r.outbound_action(values, subject, surface) == 'show'


@pytest.mark.parametrize('subject', ['face', 'plate'])
@pytest.mark.parametrize('surface', ['shares', 'exports'])
@pytest.mark.parametrize('stored', ACTIONS)
def test_the_outbound_action_is_the_stored_one_with_the_switch_on(
    subject: Subject,
    surface: Literal['shares', 'exports'],
    stored: Action,
    outbound_covers_on: None,
) -> None:
    values = PrivacyValues(**{f'{subject}_{surface}': stored})
    assert r.outbound_action(values, subject, surface) == stored

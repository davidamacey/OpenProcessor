"""What a burned copy of a picture holds and when its key moves (plan 15 section 4.10): the styles of a send and the
box revision (digest)."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, cast, get_args

import pytest

from src.domain import redaction as r
from src.domain.privacy_display import Action, PrivacyRowError, PrivacyValues


if TYPE_CHECKING:
    from src.domain.redaction_track import Kind, Style


pytestmark = pytest.mark.usefixtures('outbound_covers_on')

ACTIONS = get_args(Action)
CONTENT = 'ab' * 32


def _values(**changed: Action) -> PrivacyValues:
    return PrivacyValues(**changed)


def _box(
    x1: float = 0.1,
    y1: float = 0.2,
    x2: float = 0.3,
    y2: float = 0.4,
    kind: Kind = 'face',
    style: Style = 'blur',
) -> r.Covered:
    return r.Covered(kind, style, (x1, y1, x2, y2))


def _digest(
    boxes: list[r.Covered],
    text: str = 'face=blur;plate=show',
    recipe: int = 1,
    content: str = CONTENT,
) -> str:
    return r.box_digest(content, text, recipe, boxes)


def test_a_share_takes_its_own_action_a_share_file_the_stricter_and_an_export_its_own() -> None:
    values = _values(
        face_shares='blur', face_exports='hide', plate_shares='hide', plate_exports='blur'
    )
    assert r.styles(values, 'share') == r.Styles('blur', 'hide')
    assert r.styles(values, 'share_file') == r.Styles('hide', 'hide')
    assert r.styles(values, 'export') == r.Styles('hide', 'blur')


@pytest.mark.parametrize(('shares', 'exports'), list(itertools.product(ACTIONS, ACTIONS)))
def test_a_share_file_is_never_less_covered_than_either_surface(
    shares: Action, exports: Action
) -> None:
    values = _values(face_shares=shares, face_exports=exports)
    order = {a: i for i, a in enumerate(ACTIONS)}
    file_action = r.styles(values, 'share_file').face
    assert order[file_action] == max(order[shares], order[exports])


def test_the_in_app_action_never_reaches_a_send() -> None:
    values = _values(face_in_app='hide', plate_in_app='hide')
    for sends in get_args(r.Send):
        assert r.styles(values, sends).is_show


def test_an_unknown_send_raises() -> None:
    with pytest.raises(PrivacyRowError):
        r.styles(PrivacyValues(), cast('r.Send', 'screen'))


@pytest.mark.parametrize(('face', 'plate'), list(itertools.product(ACTIONS, ACTIONS)))
def test_the_canonical_text_round_trips_and_is_one_of_the_nine(face: Action, plate: Action) -> None:
    styles = r.Styles(face, plate)
    assert styles.text == f'face={face};plate={plate}'
    assert r.parse_styles(styles.text) == styles


@pytest.mark.parametrize(
    'text',
    ['', 'face=blur', 'plate=show;face=show', 'face=cover;plate=show', 'face=show;plate=show;x=1'],
)
def test_a_text_that_is_not_canonical_is_refused(text: str) -> None:
    with pytest.raises(PrivacyRowError):
        r.parse_styles(text)


def test_hide_is_the_style_cover_and_show_is_left_out() -> None:
    assert r.Styles('blur', 'hide').by_kind() == {'face': 'blur', 'plate': 'cover'}
    assert r.Styles('show', 'hide').by_kind() == {'plate': 'cover'}


def test_a_switched_off_feature_stays_show() -> None:
    assert r.Styles('hide', 'blur').only(faces_on=False, plates_on=True) == r.Styles('show', 'blur')
    assert r.Styles('hide', 'blur').only(faces_on=True, plates_on=False) == r.Styles('hide', 'show')


def test_the_digest_is_a_sha256_and_the_same_for_the_same_input_in_any_box_order() -> None:
    boxes = [_box(), _box(0.5, 0.5, 0.7, 0.8, kind='plate', style='cover')]
    first = _digest(boxes)
    assert len(first) == 64
    assert first == _digest(list(reversed(boxes)))


@pytest.mark.parametrize(
    'changed',
    [
        {'boxes': [_box(0.11)]},
        {'boxes': [_box(), _box()]},
        {'boxes': [_box(style='cover')]},
        {'boxes': [_box(kind='plate')]},
        {'text': 'face=hide;plate=show'},
        {'content': 'cd' * 32},
        {'recipe': 2},
    ],
)
def test_the_digest_moves_with_a_box_a_style_the_content_or_the_recipe(
    changed: dict[str, Any],
) -> None:
    base: dict[str, Any] = {
        'boxes': [_box()],
        'text': 'face=blur;plate=show',
        'recipe': 1,
        'content': CONTENT,
    }
    assert _digest(**{**base, **changed}) != _digest(**base)


def test_a_box_moved_less_than_the_rounding_is_the_same_key() -> None:
    assert _digest([_box(0.10001)]) == _digest([_box(0.1)])


def test_the_retention_days_are_not_part_of_the_key() -> None:
    # the digest takes the content, the styles, the recipe and the boxes: nothing else can move it
    import inspect

    assert list(inspect.signature(r.box_digest).parameters) == [
        'content',
        'text',
        'recipe',
        'boxes',
    ]


def test_the_digest_fits_the_column_check() -> None:
    import re

    assert re.fullmatch('^[0-9a-f]{64}$', _digest([_box()]))


def test_a_box_is_rounded_outward_to_whole_pixels_and_clipped_to_the_frame() -> None:
    rects = r.pixel_rects([_box(0.1051, 0.2051, 0.3051, 0.4051)], 100, 200)
    assert [(p.x1, p.y1, p.x2, p.y2) for p in rects] == [(10, 41, 31, 82)]
    edge = r.pixel_rects([_box(-0.1, 0.9, 1.2, 1.3)], 50, 40)
    assert [(p.x1, p.y1, p.x2, p.y2) for p in edge] == [(0, 36, 50, 40)]


def test_a_box_with_no_pixel_is_left_out() -> None:
    assert r.pixel_rects([_box(1.0, 0.1, 1.2, 0.3), _box(0.5, 0.5, 0.5, 0.5)], 100, 100) == []


def test_the_blur_radius_is_a_share_of_the_shorter_side_and_never_below_the_floor() -> None:
    small = r.PixelRect('blur', 0, 0, 20, 30)
    big = r.PixelRect('blur', 0, 0, 400, 200)
    assert small.blur_radius == r.BLUR_MIN_RADIUS
    assert big.blur_radius == pytest.approx(30.0)

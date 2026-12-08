"""The palette of the colour filter, the ``lch3`` naming model's table and the rule that picks up to
three colours per photo."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from scripts.codegen import frame_engine_colour_goldens as twin
from src.domain import colours


SERVED_NAMES = 'black, white, grey, red'  # uk-ok: the served colour names


def _row(**by_name: int) -> list[int]:
    out = [0] * colours.CLASSES
    for name, n in by_name.items():
        out[colours.UNNAMED if name == 'unnamed' else colours.index_of(name)] = n
    return out


def _cell(r: int, g: int, b: int) -> int:
    return ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2)


def test_the_palette_is_the_eleven_basic_terms_in_a_fixed_order() -> None:
    assert colours.NAMES == (
        'black',
        'white',
        'grey',
        'red',
        'orange',
        'yellow',
        'green',
        'blue',
        'purple',
        'pink',
        'brown',
    )
    assert colours.COUNT == 11
    assert [c.name for c in colours.PALETTE if c.neutral] == ['black', 'white', 'grey']


def test_the_unnamed_class_follows_the_eleven_colours() -> None:
    assert colours.UNNAMED == colours.COUNT == 11
    assert colours.CLASSES == 12


def test_every_colour_has_a_label_and_a_swatch() -> None:
    for c in colours.PALETTE:
        assert c.label == c.name.capitalize().replace('Grey', 'Gray')  # uk-ok: the colour name
        assert len(c.swatch) == 7
        assert c.swatch.startswith('#')


# -- the table ------------------------------------------------------------------------------------


def test_the_table_has_a_cell_for_every_64_levels_triple_and_names_every_class() -> None:
    table = twin.class_table()
    assert table.shape == (1 << (3 * colours.TABLE_BITS),)
    assert table.dtype == np.uint8
    assert set(np.unique(table).tolist()) == set(range(colours.CLASSES))


@pytest.mark.parametrize(
    ('rgb', 'name'),
    [
        ((255, 0, 0), 'red'),
        ((0, 0, 0), 'black'),
        ((255, 255, 255), 'white'),
        ((240, 240, 245), 'white'),  # snow is white (owner decision, round 2)
        ((30, 144, 255), 'blue'),
        ((0, 0, 128), 'blue'),  # dark violet below hue 315 is blue, not purple
        ((34, 139, 34), 'green'),
        ((128, 128, 0), 'green'),  # olive
        ((255, 255, 0), 'yellow'),
        ((255, 105, 180), 'pink'),
        ((139, 69, 19), 'brown'),
        ((255, 102, 0), 'orange'),
        ((128, 0, 128), 'purple'),
        ((90, 90, 90), 'grey'),
        ((0xE0, 0xAC, 0x8C), 'unnamed'),  # skin
        ((0xF5, 0xF5, 0xDC), 'unnamed'),  # beige
    ],
)
def test_a_solid_picture_counts_all_its_pixels_in_one_class(
    rgb: tuple[int, int, int], name: str
) -> None:
    picture = np.tile(np.array(rgb, dtype=np.uint8), (5, 7, 1))
    whole, centre = twin.counts_of(picture, twin.class_table())
    x0, x1, y0, y1 = twin.centre_box(7, 5)
    assert whole == _row(**{name: 35})
    assert centre == _row(**{name: (x1 - x0) * (y1 - y0)})


def test_a_chroma_floor_decides_between_a_colour_and_unnamed() -> None:
    # pink needs chroma 25: a pale pink (255, 192, 203) is below it
    table = twin.class_table()
    assert table[_cell(255, 192, 203)] == colours.UNNAMED
    assert table[_cell(255, 105, 180)] == colours.index_of('pink')


def test_counts_of_sums_to_the_pixels_in_both_rows() -> None:
    rng = np.random.default_rng(7)
    picture = rng.integers(0, 256, size=(31, 17, 3), dtype=np.uint8)
    whole, centre = twin.counts_of(picture, twin.class_table())
    x0, x1, y0, y1 = twin.centre_box(17, 31)
    assert sum(whole) == 31 * 17
    assert sum(centre) == (x1 - x0) * (y1 - y0)


def test_the_centre_box_is_the_middle_sixty_percent_rounded_half_to_even() -> None:
    assert twin.centre_box(10, 5) == (2, 8, 1, 4)
    for side in range(1, 400):
        lo, hi = round(0.2 * side), round(0.8 * side)
        # the integer form the engine uses
        assert (lo, hi) == ((2 * side + 5) // 10, (8 * side + 5) // 10)
        assert twin.centre_box(side, side) == (lo, hi, lo, hi)


# -- the pick rule --------------------------------------------------------------------------------


def test_the_strongest_colour_comes_first_and_its_strength_is_the_mean_of_two_shares() -> None:
    whole = _row(red=30, blue=60, green=10)
    centre = _row(red=20, blue=70, green=10)
    hits = colours.pick_colours(whole, centre)
    assert [h.index for h in hits] == [colours.index_of(n) for n in ('blue', 'red', 'green')]
    assert hits[0].strength == pytest.approx(0.5 * 0.7 + 0.5 * 0.6)
    assert hits[1].strength == pytest.approx(0.5 * 0.2 + 0.5 * 0.3)


def test_the_centre_counts_as_much_as_the_whole_picture() -> None:
    # red fills the edge, blue the centre: the two are equally strong, so the lower index wins the tie
    whole = _row(red=60, blue=40)
    centre = _row(red=40, blue=60)
    assert [h.index for h in colours.pick_colours(whole, centre)] == [
        colours.index_of('red'),
        colours.index_of('blue'),
    ]
    # more in the centre ranks first
    centre = _row(red=20, blue=80)
    assert colours.pick_colours(whole, centre)[0].index == colours.index_of('blue')


def test_the_unnamed_pixels_stay_in_the_total() -> None:
    # half the picture is unnamed: red's share is 0.5, not 1.0
    hits = colours.pick_colours(_row(red=50, unnamed=50), _row(red=50, unnamed=50))
    assert [(h.index, h.strength) for h in hits] == [(colours.index_of('red'), 0.5)]


def test_at_most_three_colours_are_kept() -> None:
    row = _row(red=25, blue=25, green=25, yellow=25)
    assert len(colours.pick_colours(row, row)) == colours.MAX_COLOURS == 3


def test_a_tie_keeps_the_lower_index_first() -> None:
    row = _row(red=50, blue=50)
    assert [h.index for h in colours.pick_colours(row, row)] == [
        colours.index_of('red'),
        colours.index_of('blue'),
    ]


def test_a_colour_needs_a_strength_of_eight_in_a_hundred() -> None:
    row = _row(red=92, blue=8)
    assert [h.index for h in colours.pick_colours(row, row)] == [
        colours.index_of('red'),
        colours.index_of('blue'),
    ]
    row = _row(red=93, blue=7)
    assert [h.index for h in colours.pick_colours(row, row)] == [colours.index_of('red')]


@pytest.mark.parametrize('neutral', ['black', 'white', 'grey'])
def test_a_neutral_colour_needs_a_strength_of_thirty_five_in_a_hundred(neutral: str) -> None:
    red, neutral_index = colours.index_of('red'), colours.index_of(neutral)
    below = _row(red=66, **{neutral: 34})
    assert [h.index for h in colours.pick_colours(below, below)] == [red]
    at = _row(red=65, **{neutral: 35})
    assert [h.index for h in colours.pick_colours(at, at)] == [red, neutral_index]


def test_a_photo_with_no_prominent_colour_keeps_none() -> None:
    row = _row(black=33, white=33, grey=34)
    assert colours.pick_colours(row, row) == []


def test_a_centre_row_of_no_pixels_uses_the_whole_row_for_both_halves() -> None:
    whole = _row(red=70, blue=30)
    hits = colours.pick_colours(whole, [0] * colours.CLASSES)
    assert [h.index for h in hits] == [colours.index_of('red'), colours.index_of('blue')]
    assert [h.strength for h in hits] == pytest.approx([0.7, 0.3])


@pytest.mark.parametrize(
    'bad',
    [[0] * 12, [1] * 11, [1] * 13, [-1] + [5] * 11],
    ids=['no pixels', 'eleven', 'thirteen', 'negative'],
)
def test_a_row_that_is_not_a_picture_is_refused_in_either_position(bad: list[int]) -> None:
    good = _row(red=10)
    with pytest.raises(ValueError, match='colour_counts'):
        colours.pick_colours(bad, good)
    if sum(bad) > 0 or len(bad) != colours.CLASSES:
        with pytest.raises(ValueError, match='colour_counts'):
            colours.pick_colours(good, bad)


# -- identity -------------------------------------------------------------------------------------


def test_the_identity_names_the_model_and_changes_when_a_parameter_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = colours.identity()
    assert before['model'] == 'lch3'
    assert before['params'] == dataclasses.asdict(colours.LCH3)
    assert before['centre'] == colours.CENTRE
    monkeypatch.setattr(colours, 'LCH3', dataclasses.replace(colours.LCH3, pink_c=26.0))
    assert colours.identity() != before


def test_an_unknown_name_is_refused_with_the_served_list() -> None:
    assert colours.index_of('red') == 3
    with pytest.raises(ValueError, match=SERVED_NAMES):
        colours.index_of('teal')


# -- the blue/purple border ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ('rgb', 'name'),
    [
        ((0, 0, 255), 'blue'),  # sRGB blue and its dark steps sit at LCh hue 301, the border's edge
        ((0, 0, 205), 'blue'),  # mediumblue
        ((0, 0, 128), 'blue'),  # navy
        ((0, 0, 139), 'blue'),  # darkblue
        ((138, 43, 226), 'purple'),  # blueviolet
        ((75, 0, 130), 'purple'),  # indigo
        ((128, 0, 128), 'purple'),  # purple
        ((102, 51, 153), 'purple'),  # rebeccapurple
        ((147, 112, 219), 'purple'),  # mediumpurple, a light violet at the same hue as pure blue
    ],
)
def test_the_border_keeps_saturated_blues_blue_and_violets_purple(
    rgb: tuple[int, int, int], name: str
) -> None:
    table = twin.class_table()
    assert table[_cell(*rgb)] == colours.index_of(name), rgb

"""The palette of the colour filter and the rule that picks up to three colours per photo."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.codegen import frame_engine_colour_goldens as twin
from src.domain import colours


def _counts(**by_name: int) -> list[int]:
    out = [0] * colours.COUNT
    for name, n in by_name.items():
        out[colours.index_of(name)] = n
    return out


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


def test_every_colour_has_a_label_a_swatch_and_prototypes() -> None:
    for c in colours.PALETTE:
        assert c.label == c.name.capitalize()
        assert len(c.swatch) == 7
        assert c.swatch.startswith('#')
        assert c.prototypes


def test_a_prototype_is_in_exactly_one_colour() -> None:
    every = [p for c in colours.PALETTE for p in c.prototypes]
    assert len(every) == len(set(every))


def test_every_prototype_falls_in_its_own_cell_colour() -> None:
    table = twin.class_table()
    for index, colour in enumerate(colours.PALETTE):
        for r, g, b in colour.prototypes:
            cell = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2)
            assert table[cell] == index, f'{colour.name} {(r, g, b)}'


def test_the_table_has_a_cell_for_every_64_levels_triple() -> None:
    table = twin.class_table()
    assert table.shape == (1 << (3 * colours.TABLE_BITS),)
    assert table.dtype == np.uint8
    assert set(np.unique(table).tolist()) == set(range(colours.COUNT))


@pytest.mark.parametrize(
    ('rgb', 'name'),
    [
        ((255, 0, 0), 'red'),
        ((0, 0, 0), 'black'),
        ((255, 255, 255), 'white'),
        ((0, 0, 255), 'blue'),
        ((34, 139, 34), 'green'),
        ((255, 255, 0), 'yellow'),
        ((255, 192, 203), 'pink'),
        ((139, 69, 19), 'brown'),
    ],
)
def test_a_solid_picture_counts_all_its_pixels_in_one_colour(
    rgb: tuple[int, int, int], name: str
) -> None:
    picture = np.tile(np.array(rgb, dtype=np.uint8), (5, 7, 1))
    assert twin.counts_of(picture, twin.class_table()) == _counts(**{name: 35})


def test_counts_of_sums_to_the_pixels() -> None:
    rng = np.random.default_rng(7)
    picture = rng.integers(0, 256, size=(31, 17, 3), dtype=np.uint8)
    assert sum(twin.counts_of(picture, twin.class_table())) == 31 * 17


# -- the pick rule -------------------------------------------------------------------------------


def test_the_largest_share_comes_first() -> None:
    assert colours.pick_colours(_counts(red=30, blue=60, green=10)) == [
        colours.index_of('blue'),
        colours.index_of('red'),
        colours.index_of('green'),
    ]


def test_at_most_three_colours_are_kept() -> None:
    picked = colours.pick_colours(_counts(red=25, blue=25, green=25, yellow=25))
    assert len(picked) == colours.MAX_COLOURS == 3


def test_a_tie_keeps_the_lower_index_first() -> None:
    picked = colours.pick_colours(_counts(red=50, blue=50))
    assert picked == [colours.index_of('red'), colours.index_of('blue')]


def test_a_colour_needs_eight_in_a_hundred_pixels() -> None:
    assert colours.pick_colours(_counts(red=92, blue=8)) == [
        colours.index_of('red'),
        colours.index_of('blue'),
    ]
    assert colours.pick_colours(_counts(red=93, blue=7)) == [colours.index_of('red')]


@pytest.mark.parametrize('neutral', ['black', 'white', 'grey'])
def test_a_neutral_colour_needs_forty_in_a_hundred_pixels(neutral: str) -> None:
    red, neutral_index = colours.index_of('red'), colours.index_of(neutral)
    assert colours.pick_colours(_counts(red=61, **{neutral: 39})) == [red]
    assert colours.pick_colours(_counts(red=60, **{neutral: 40})) == [red, neutral_index]


def test_a_photo_with_no_prominent_colour_keeps_none() -> None:
    # twelve colours' worth of spread cannot happen with 11, but three neutrals at 33% each can
    assert colours.pick_colours(_counts(black=33, white=33, grey=34)) == []


@pytest.mark.parametrize(
    'counts',
    [[0] * 11, [1] * 10, [1] * 12, [-1] + [5] * 10],
    ids=['no pixels', 'ten', 'twelve', 'negative'],
)
def test_a_row_that_is_not_a_picture_is_refused(counts: list[int]) -> None:
    with pytest.raises(ValueError, match='colour_counts'):
        colours.pick_colours(counts)


def test_an_unknown_name_is_refused_with_the_served_list() -> None:
    assert colours.index_of('red') == 3
    with pytest.raises(ValueError, match='black, white, grey, red'):
        colours.index_of('teal')

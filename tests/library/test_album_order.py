"""The positions of an album's own order: between two neighbours, and the renumbering when a gap is used up
(offline; the database tier is in ``test_albums.py``)."""

from __future__ import annotations

from decimal import Decimal

from src.services.library.album_order import Placement, positions_between, renumbered


def _order(*positions: str) -> list[tuple[int, Decimal]]:
    return [(i + 1, Decimal(p)) for i, p in enumerate(positions)]


def _halved_until_used_up() -> float:
    """The position just above 1 after the gap between 1 and 2 was halved until a float cannot split it."""
    high = 2.0
    for _ in range(200):
        try:
            (high,) = positions_between(Placement(Decimal(1), Decimal(repr(high))), 1)
        except ValueError:
            return high
    msg = 'a float gap is not finite'
    raise AssertionError(msg)


def test_a_gap_halved_for_ever_is_used_up_and_a_renumbering_opens_it() -> None:
    squeezed = _halved_until_used_up()
    assert 1.0 < squeezed < 1.0 + 1e-9
    order = [(1, Decimal('1')), (2, Decimal(repr(squeezed))), (3, Decimal('2')), (4, Decimal('3'))]
    got = renumbered(order, moved=[4], anchor=1)
    assert got == {4: 2.0, 2: 3.0, 3: 4.0}, 'the moved photo after the anchor, whole gaps again'


def test_a_renumbering_keeps_the_order_of_the_moved_photos_and_leaves_unchanged_ones_out() -> None:
    order = _order('1', '2', '3', '4', '5')
    assert renumbered(order, moved=[5, 2], anchor=None) == {5: 1.0, 1: 3.0, 3: 4.0, 4: 5.0}
    assert renumbered(order, moved=[1], anchor=2) == {2: 1.0, 1: 2.0}


def test_an_anchor_without_a_position_puts_the_photos_at_the_end() -> None:
    assert renumbered(_order('1', '2', '3'), moved=[1], anchor=99) == {2: 1.0, 3: 2.0, 1: 3.0}

"""Every region row carries a non-empty ``row_key`` that is unique in a page,
including item-level rows (``region_box_id`` null) and items matched on
several boxes. ``crop_id`` alone repeats across the per-box rows of one item
by design; ``row_key`` is the list key."""

from __future__ import annotations

from curation.crops_route_fakes import record
from src.domain.list_totals import Total
from src.services.curation.region_box_page import RegionRowPage, region_page_to_wire
from src.services.curation.region_rows import as_row, row_key


def _page(rows: list[tuple[int, str | None]]) -> dict:
    records = {k: record(k) for k, _box in rows}
    page = RegionRowPage(records, rows, None, Total.exact(len(records)), Total.exact(len(rows)))
    return region_page_to_wire(page, 50, probe_floor=0.5)


def _crop(n: int) -> str:
    return record(n).crop_id.hex


def test_item_level_rows_get_a_synthetic_unique_key_and_keep_null_box_id() -> None:
    wire = _page([(1, None), (2, None)])

    assert [r['region_box_id'] for r in wire['items']] == [None, None]
    assert [r['row_key'] for r in wire['items']] == [f'{_crop(1)}#item', f'{_crop(2)}#item']


def test_per_box_rows_key_on_crop_and_box() -> None:
    rows = _page([(1, 'b1'), (1, 'b2')])['items']

    assert [r['row_key'] for r in rows] == [f'{_crop(1)}#b1', f'{_crop(1)}#b2']
    assert {r['crop_id'] for r in rows} == {_crop(1)}  # crop_id repeats; row_key does not


def test_keys_are_never_empty_and_unique_across_a_mixed_page() -> None:
    rows: list[tuple[int, str | None]] = [
        (i, box) for i in range(1, 6) for box in (f'x{i}', f'y{i}')
    ]
    rows.append((9, None))

    keys = [r['row_key'] for r in _page(rows)['items']]

    assert all(keys)
    assert len(keys) == len(set(keys)) == 11


def test_as_row_key_is_the_one_shared_rule() -> None:
    assert as_row({'crop_id': 'k'}, 'bx')['row_key'] == row_key('k', 'bx') == 'k#bx'
    assert as_row({'crop_id': 'k'}, None)['row_key'] == row_key('k', None) == 'k#item'

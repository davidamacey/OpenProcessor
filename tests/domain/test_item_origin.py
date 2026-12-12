"""Where a combined item came from (D16): the source of its oldest carried claim, else the photo's
first combine source; the conflict and merge origins are the live conflict claims' payloads."""

from __future__ import annotations

import uuid

from src.domain.item_origin import CombineClaim, CombineSource, item_origin


A = CombineSource('cars-a', uuid.UUID(int=1), 'train')
B = CombineSource('cars-b', uuid.UUID(int=2), 'val')


def carried(slug: str, kind: str = 'class_set') -> CombineClaim:
    return CombineClaim(kind=kind, actor=f'combine:job-1:{slug}', payload=None, withdrawn=False)


def conflict(origins: list[str], merged: list[str], *, withdrawn: bool = False) -> CombineClaim:
    payload = {'origins': origins, 'merged_origins': merged}
    return CombineClaim('combine_conflict', 'combine:job-1', payload, withdrawn)


def test_an_item_no_combine_touched_has_no_origin() -> None:
    assert item_origin([], []) is None


def test_the_oldest_carried_claim_names_the_source_and_its_photo_row_gives_the_rest() -> None:
    origin = item_origin([A, B], [carried('cars-b'), carried('cars-a')])
    assert origin is not None
    assert (origin.project, origin.image_id, origin.split) == ('cars-b', B.image_id, 'val')


def test_a_machine_item_names_the_photos_first_source() -> None:
    origin = item_origin([A, B], [])
    assert origin is not None
    assert (origin.project, origin.image_id, origin.split) == ('cars-a', A.image_id, 'train')


def test_the_combines_own_claims_do_not_name_a_source() -> None:
    origin = item_origin([A], [conflict(['cars-a:x', 'cars-b:y'], [])])
    assert origin is not None
    assert origin.project == 'cars-a'


def test_a_carried_source_with_no_photo_row_keeps_its_name_and_no_photo() -> None:
    origin = item_origin([A], [carried('cars-z')])
    assert origin is not None
    assert (origin.project, origin.image_id, origin.split) == ('cars-z', None, None)


def test_conflict_and_merge_origins_are_the_union_of_the_live_claims_in_order() -> None:
    origin = item_origin(
        [A],
        [
            conflict(['a:1', 'b:2'], []),
            conflict([], ['c:3']),
            conflict(['a:1', 'd:4'], ['c:3']),
            conflict(['gone:9'], ['gone:8'], withdrawn=True),
        ],
    )
    assert origin is not None
    assert origin.conflict_origins == ('a:1', 'b:2', 'd:4')
    assert origin.merged_origins == ('c:3',)


def test_a_withdrawn_carried_claim_still_names_where_the_item_came_from() -> None:
    gone = CombineClaim('class_set', 'combine:job-1:cars-b', None, True)
    origin = item_origin([A, B], [gone])
    assert origin is not None
    assert origin.project == 'cars-b'


def test_the_time_of_a_copied_still_goes_with_the_row_that_names_it() -> None:
    still = CombineSource('cars-a', uuid.UUID(int=3), None, 12.5)
    origin = item_origin([A, still], [carried('cars-a')])
    assert origin is not None
    assert origin.t_s is None  # the first row of the carried source is the photo's own
    only = item_origin([still], [])
    assert only is not None
    assert (only.image_id, only.t_s) == (uuid.UUID(int=3), 12.5)

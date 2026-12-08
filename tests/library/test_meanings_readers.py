"""The readers of stored matches and the utility rule on a real PostgreSQL (database tier, pending the
wave run)."""

from __future__ import annotations

from typing import Any

import pytest
from _meanings_world import MeaningWorld, meaning_world
from sqlalchemy import text

from src.db.queries.library_filter.meanings import utility_clause
from src.db.repos import meaning_reads as reads
from src.db.repos.photo_state import store_photo_states


pytestmark = pytest.mark.db


@pytest.fixture
def w(pg: Any, bound_async_engine: Any) -> MeaningWorld:
    return meaning_world(pg)


def _kept(w: MeaningWorld, *, on: bool) -> set[int]:
    """The photos a created output keeps: the clause run over ``photo_state s``."""
    where = ' AND '.join(['s.project_id = :project', *utility_clause(on)])

    async def go(session: Any) -> set[int]:
        found = await session.execute(
            text(f'SELECT s.photo_key FROM photo_state s WHERE {where}'), {'project': w.project}
        )
        return {int(r.photo_key) for r in found}

    return w.run(go)


def _everything(w: MeaningWorld) -> set[int]:
    return {w.photo(n) for n in range(12)}


def test_while_off_the_clause_keeps_nothing_out(w: MeaningWorld) -> None:
    w.meaning('receipt', 'utility')
    w.match('receipt', [1])
    assert _kept(w, on=False) == _everything(w)


def _mark(
    w: MeaningWorld,
    n: int,
    *,
    name: str | None = None,
    size: tuple[int, int] | None = None,
    make: str | None = None,
    software: str | None = None,
) -> None:
    """What the file says about photo ``n``: its file name, pixel size, camera make and Software tag."""
    key, analyser = w.photo(n), w.analyser()

    async def put(session: Any) -> None:
        if name is not None:
            await session.execute(
                text('UPDATE photos SET source_identifier = :n WHERE photo_key = :k'),
                {'n': name, 'k': key},
            )
        if size is not None:
            await session.execute(
                text('UPDATE photos SET width = :w, height = :h WHERE photo_key = :k'),
                {'w': size[0], 'h': size[1], 'k': key},
            )
        await session.execute(
            text(
                'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, camera_make, '
                "software) VALUES (:k, :project, :a, 'ok', :make, :software)"
            ),
            {'k': key, 'project': w.project, 'a': analyser, 'make': make, 'software': software},
        )
        # The verdict is stored on photo_state by its writer, as an ingest or a rescan would.
        await store_photo_states(session, w.project, [key])

    w.run(put)


@pytest.mark.parametrize('on', [False, True])
def test_a_capture_or_a_scan_by_its_metadata_is_out_with_meanings_on_or_off(
    w: MeaningWorld, on: bool
) -> None:
    w.seen(range(12))
    _mark(w, 1, name='/pics/Screenshot_2024-01-01.jpg')
    _mark(w, 2, name='a/b/chart.PNG')
    _mark(w, 3, size=(1179, 2556))
    _mark(w, 4, software='Greenshot 1.2', make='X')
    _mark(w, 5, name='a/b/chart.png', make='Canon')
    _mark(w, 6, size=(1179, 2556), make='Apple')
    _mark(w, 7, name='Scandinavia 2019.jpg', software='Adobe Photoshop CS5')
    assert _kept(w, on=on) == _everything(w) - {w.photo(n) for n in (1, 2, 3, 4)}


def test_while_on_a_utility_member_is_out(w: MeaningWorld) -> None:
    w.meaning('receipt', 'utility')
    w.match('receipt', [1, 2])
    w.seen(range(12))
    assert _kept(w, on=True) == _everything(w) - {w.photo(1), w.photo(2)}


def test_a_member_of_a_theme_is_not_out(w: MeaningWorld) -> None:
    w.meaning('beach', 'theme')
    w.match('beach', [3])
    w.seen(range(12))
    assert _kept(w, on=True) == _everything(w)


def test_a_deactivated_utility_meaning_keeps_nobody_out(w: MeaningWorld) -> None:
    w.meaning('receipt', 'utility', active=False)
    w.match('receipt', [1])
    w.seen(range(12))
    assert _kept(w, on=True) == _everything(w)


def test_while_on_a_photo_with_no_done_ledger_row_is_out(w: MeaningWorld) -> None:
    w.seen([0, 1, 2], 'done')
    w.seen([3], 'failed')
    assert _kept(w, on=True) == {w.photo(0), w.photo(1), w.photo(2)}


def test_a_human_removal_brings_a_utility_photo_back(w: MeaningWorld) -> None:
    from src.domain.claim_builders_entity import member_removed
    from src.services.record import human

    w.meaning('receipt', 'utility')
    w.match('receipt', [1])
    w.seen(range(12))
    assert w.photo(1) not in _kept(w, on=True)
    entity, photo = w.keys['receipt'], w.photo(1)
    image_id = w.base.ids[photo]

    async def make(_session: Any, op_id: str) -> Any:
        return lambda _seen: [
            member_removed(entity, photo_key=photo, photo_id=image_id, op_id=op_id)
        ]

    import asyncio

    done = asyncio.run(
        human.run_gallery_one(
            w.project,
            kind='keyword_tag',
            params={},
            subjects=human.GallerySubjects(photo_keys=(photo,), entity_keys=(entity,)),
            build_for=make,
        )
    )
    assert done.status == 'written'
    assert photo in _kept(w, on=True)


def test_utility_photo_keys_names_the_utility_members_among_the_asked(w: MeaningWorld) -> None:
    w.meaning('receipt', 'utility')
    w.meaning('document', 'utility')
    w.meaning('gone', 'utility', active=False)
    w.meaning('beach', 'theme')
    w.match('receipt', [1, 2])
    w.match('document', [2, 3])
    w.match('gone', [4])
    w.match('beach', [5])
    asked = [w.photo(n) for n in (0, 1, 2, 3, 4, 5)]
    found = w.run(lambda s: reads.utility_photo_keys(s, w.project, asked))
    assert found == {w.photo(1), w.photo(2), w.photo(3)}
    assert w.run(lambda s: reads.utility_photo_keys(s, w.project, [])) == set()


def test_utility_photo_page_pages_by_cursor_and_lists_only_active_utility_members(
    w: MeaningWorld,
) -> None:
    w.meaning('receipt', 'utility')
    w.meaning('document', 'utility')
    w.meaning('gone', 'utility', active=False)
    w.meaning('beach', 'theme')
    w.match('receipt', [1, 2, 4, 6])
    w.match('document', [2, 3, 6, 7])
    w.match('gone', [8])
    w.match('beach', [9])
    expected = [w.photo(n) for n in (1, 2, 3, 4, 6, 7)]
    seen: list[int] = []
    cursor = None
    pages = 0
    while True:
        page = w.run(lambda s, c=cursor: reads.utility_photo_page(s, w.project, c, 2))
        pages += 1
        assert len(page.photo_keys) <= 2
        seen += page.photo_keys
        cursor = page.next_cursor
        if cursor is None:
            break
    assert seen == expected, 'ascending, each photo once even when two meanings hold it'
    assert pages == 3

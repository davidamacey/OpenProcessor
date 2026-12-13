"""The album of a calendar entry against PostgreSQL (pending the wave run: needs the test database).

The eight photos of ``_exclusion_worlds`` (June 2019, one a day at noon; Ana on the first two) and calendar
entries written beside them. An album is a created output: a late photo is in it with no rebuild, a person under a
``block`` or ``hide`` rule never is (even added by hand), a utility photo is in it only when added, and a suggestion's
count leaves both out. The person adds and takes out photos, chooses ``add_only``, dismisses a suggestion for good,
and at most 50 suggestions exist at once.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from types import SimpleNamespace
from typing import Any

import pytest
from _calendar_album_world import (
    FAR,
    JUNE_FIRST,
    entry,
    image_ids,
    make,
    move,
    photos_of,
    run,
    serve,
    source,
    suggest,
)
from _exclusion_worlds import _sql, add_june_photo, create_person_rule

from src.core.exceptions import RequestRejectedError
from src.db.repos import calendar_albums as repo, library_smart_albums
from src.db.session import async_session_factory
from src.domain import calendar_words
from src.domain.calendar_albums import MAX_SUGGESTED
from src.domain.library_rules import RuleError
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.library_rules import LibraryRule, SmartAlbumWrite
from src.schemas.curation.library_today import SmartAlbumModePatch, SmartAlbumPhotosRequest
from src.services.library import exclusions, operations, smart_albums
from src.services.library.calendar import albums


pytestmark = pytest.mark.db

DAY = dt.timedelta(days=1)


def _go(world: dict[str, Any], fn: Any) -> Any:
    return asyncio.run(serve(world, fn))


def _album_row(world: dict[str, Any], album_id: str) -> tuple[Any, ...]:
    return _sql(
        world['pg'],
        'SELECT state, mode, kind, calendar_event_key FROM smart_albums WHERE smart_album_id = %s',
        album_id,
    )[0]


def _suggestions(world: dict[str, Any]) -> Any:
    return _go(world, lambda s: albums.list_calendar_albums(s, world['project'], PageQuery()))


def _add(world: dict[str, Any], album_id: str, *indexes: int) -> Any:
    body = SmartAlbumPhotosRequest(image_ids=image_ids(world, *indexes))
    return _go(world, lambda s: albums.add_photos(s, world['project'], album_id, body))


def _remove(world: dict[str, Any], album_id: str, *indexes: int) -> Any:
    body = SmartAlbumPhotosRequest(image_ids=image_ids(world, *indexes))
    return _go(world, lambda s: albums.remove_photos(s, world['project'], album_id, body))


def _two_days(world: dict[str, Any], source_key: int, name: str = 'Weekend') -> tuple[int, str]:
    """An entry whose album window holds the photos of June 1 and 2 only."""
    return entry(world, source_key, name, JUNE_FIRST, JUNE_FIRST + DAY + dt.timedelta(hours=8))


def _keys(world: dict[str, Any], *indexes: int) -> set[int]:
    return {world['keys'][i] for i in indexes}


def _decisions(world: dict[str, Any], album_id: str) -> list[str]:
    return [
        r[0]
        for r in _sql(
            world['pg'],
            'SELECT o.decision FROM smart_album_overrides o JOIN smart_albums a USING (smart_album_key) '
            'WHERE a.smart_album_id = %s ORDER BY o.photo_key',
            album_id,
        )
    ]


def _utility(world: dict[str, Any], index: int) -> None:
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s',
        world['keys'][index],
    )


# --- what is in the album -------------------------------------------------------------------------------


def test_a_late_photo_is_in_the_album_with_no_rebuild(world: dict[str, Any]) -> None:
    _, entry_id = entry(world, source(world), 'Trip')
    album = asyncio.run(make(world, entry_id))
    assert album.count == 8
    late = asyncio.run(add_june_photo(world, 4))
    assert late in asyncio.run(photos_of(world, album.smart_album_id))
    again = _go(
        world, lambda s: smart_albums.get_smart_album(s, world['project'], album.smart_album_id)
    )
    assert again.count == 9


@pytest.mark.parametrize('level', ['block', 'hide'])
def test_a_person_under_a_rule_is_never_in_the_album_even_when_added_by_hand(
    world: dict[str, Any], level: str
) -> None:
    _, entry_id = entry(world, source(world), 'Trip')
    album = asyncio.run(make(world, entry_id))
    assert world['keys'][0] in asyncio.run(photos_of(world, album.smart_album_id))
    asyncio.run(create_person_rule(world, level))
    shown = asyncio.run(photos_of(world, album.smart_album_id))
    assert world['keys'][0] not in shown
    assert _keys(world, 3, 4, 5, 6, 7) <= shown
    answer = _add(world, album.smart_album_id, 0)
    assert world['keys'][0] not in asyncio.run(photos_of(world, album.smart_album_id))
    assert answer.count == len(asyncio.run(photos_of(world, album.smart_album_id)))


async def _show_less_on(world: dict[str, Any], *days: str) -> None:
    """A show-less rule over each day (``YYYY-MM-DD``) of the library."""
    async with async_session_factory()() as session:
        for day in days:
            request = ExclusionRuleCreate.model_validate(
                {
                    'subject_kind': 'date_range',
                    'subject': {'from': day, 'to': day},
                    'level': 'show_less',
                }
            )
            await exclusions.create_rule(session, world['project'], request)


def _cover(world: dict[str, Any], album_id: str) -> tuple[int, str]:
    again = _go(world, lambda s: smart_albums.get_smart_album(s, world['project'], album_id))
    return again.count, again.cover_url or ''


def test_the_cover_of_an_album_is_a_photo_no_show_less_rule_covers(world: dict[str, Any]) -> None:
    _, entry_id = entry(world, source(world), 'Trip')
    album = asyncio.run(make(world, entry_id))
    newest = world['ids'][world['keys'][7]]
    assert newest in (album.cover_url or ''), 'the cover is the newest photo of the window'
    asyncio.run(_show_less_on(world, '2019-06-08'))
    count, cover = _cover(world, album.smart_album_id)
    assert count == 8, 'show less leaves the photo in the album'
    assert newest not in cover
    assert world['ids'][world['keys'][6]] in cover


def test_the_cover_stays_a_show_less_photo_when_no_other_photo_is_left(
    world: dict[str, Any],
) -> None:
    _, entry_id = entry(world, source(world), 'Day', JUNE_FIRST, JUNE_FIRST + dt.timedelta(hours=8))
    album = asyncio.run(make(world, entry_id))
    asyncio.run(_show_less_on(world, '2019-06-01'))
    count, cover = _cover(world, album.smart_album_id)
    assert (count, world['ids'][world['keys'][0]] in cover) == (1, True)


def test_a_utility_photo_is_in_the_album_only_when_the_person_adds_it(
    world: dict[str, Any],
) -> None:
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s',
        world['keys'][3],
    )
    _, entry_id = entry(world, source(world), 'Trip')
    album = asyncio.run(make(world, entry_id))
    assert world['keys'][3] not in asyncio.run(photos_of(world, album.smart_album_id))
    assert album.count == 7
    _add(world, album.smart_album_id, 3)
    assert world['keys'][3] in asyncio.run(photos_of(world, album.smart_album_id))


def test_a_pinned_photo_that_turns_out_to_be_utility_leaves_but_one_the_person_added_stays(
    world: dict[str, Any],
) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id, 'add_only'))
    _add(world, album.smart_album_id, 1)
    assert _decisions(world, album.smart_album_id) == ['pinned', 'added']
    _utility(world, 0)
    _utility(world, 1)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 1)


def test_a_pinned_utility_photo_the_person_removes_and_adds_back_is_theirs(
    world: dict[str, Any],
) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id, 'add_only'))
    _utility(world, 0)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 1)
    _remove(world, album.smart_album_id, 0)
    _add(world, album.smart_album_id, 0)
    assert _decisions(world, album.smart_album_id) == ['added', 'pinned']
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 0, 1)


def test_add_and_remove_flip_the_same_row_and_each_is_the_others_undo(
    world: dict[str, Any],
) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 0, 1)
    added = _add(world, album.smart_album_id, 5)
    assert (added.n_added, added.n_removed) == (1, 0)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 0, 1, 5)
    flipped = _remove(world, album.smart_album_id, 5, 0).album
    assert (flipped.n_added, flipped.n_removed) == (0, 2)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 1)
    restored = _add(world, album.smart_album_id, 5, 0)
    assert (restored.n_added, restored.n_removed) == (2, 0)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 0, 1, 5)


def test_a_take_out_is_one_operation_and_its_undo_puts_every_override_back_as_it_was(
    world: dict[str, Any],
) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    _add(world, album.smart_album_id, 5)
    taken = _remove(world, album.smart_album_id, 5, 0)
    assert (taken.n_photos, taken.album.n_removed) == (2, 2)
    assert taken.op_id is not None
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 1)
    again = _remove(world, album.smart_album_id, 5, 0)
    assert (again.n_photos, again.op_id) == (0, None)
    undone = _go(world, lambda s: operations.undo_operation(world['project'], taken.op_id))
    assert undone.n_media == 2
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 0, 1, 5)
    answer = _go(
        world, lambda s: smart_albums.get_smart_album(s, world['project'], album.smart_album_id)
    )
    assert (answer.n_added, answer.n_removed) == (1, 0)
    again_undo = _go(world, lambda s: operations.undo_operation(world['project'], taken.op_id))
    assert again_undo.n_media == 0


def test_an_undo_leaves_a_photo_the_person_put_back_by_hand_since(world: dict[str, Any]) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    taken = _remove(world, album.smart_album_id, 0)
    _add(world, album.smart_album_id, 0)
    _go(world, lambda s: operations.undo_operation(world['project'], taken.op_id))
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 0, 1)
    answer = _go(
        world, lambda s: smart_albums.get_smart_album(s, world['project'], album.smart_album_id)
    )
    assert (answer.n_added, answer.n_removed) == (1, 0)


def _candidates(world: dict[str, Any], album_id: str, **page: Any) -> Any:
    return _go(world, lambda s: albums.candidates(s, world['project'], album_id, PageQuery(**page)))


def test_the_candidates_are_the_window_photos_the_album_does_not_hold_each_with_its_mark(
    world: dict[str, Any],
) -> None:
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s',
        world['keys'][1],
    )
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 0)
    _remove(world, album.smart_album_id, 0)
    got = _candidates(world, album.smart_album_id)
    first, second = image_ids(world, 0, 1)
    assert {p.image_id: p.mark for p in got.photos} == {
        first: calendar_words.TAKEN_OUT_MARK,
        second: calendar_words.UTILITY_MARK,
    }
    assert got.next_cursor is None
    _add(world, album.smart_album_id, 1)
    assert [p.image_id for p in _candidates(world, album.smart_album_id).photos] == [first]


def test_the_candidates_are_paged_by_cursor_and_hold_no_photo_outside_the_window(
    world: dict[str, Any],
) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    _remove(world, album.smart_album_id, 0, 1)
    one = _candidates(world, album.smart_album_id, limit=1)
    assert len(one.photos) == 1
    assert one.next_cursor is not None
    two = _candidates(world, album.smart_album_id, limit=1, cursor=one.next_cursor)
    assert len(two.photos) == 1
    assert two.next_cursor is None
    seen = {p.image_id for p in (*one.photos, *two.photos)}
    assert seen == set(image_ids(world, 0, 1))
    assert image_ids(world, 5)[0] not in seen


@pytest.mark.parametrize('level', ['block', 'hide'])
def test_a_person_under_a_rule_is_never_offered_as_a_candidate(
    world: dict[str, Any], level: str
) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    asyncio.run(create_person_rule(world, level))
    _remove(world, album.smart_album_id, 0, 1)
    offered = {p.image_id for p in _candidates(world, album.smart_album_id).photos}
    assert image_ids(world, 0)[0] not in offered


def test_candidates_of_an_album_that_is_not_a_calendar_album_are_refused(
    world: dict[str, Any],
) -> None:
    rule = LibraryRule.model_validate(
        {'match': 'all', 'rules': [{'field': 'year', 'op': 'in', 'value': ['2019']}]}
    )
    body = SmartAlbumWrite(title='Mine', kind='smart_album', rule=rule)
    plain = _go(world, lambda s: smart_albums.create_smart_album(s, world['project'], body))
    with pytest.raises(RequestRejectedError) as refused:
        _candidates(world, plain.smart_album_id)
    assert refused.value.status_code == 409


def test_a_photo_the_person_never_saw_is_ignored_by_add_and_remove(world: dict[str, Any]) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    unknown = SmartAlbumPhotosRequest(image_ids=['0' * 32])
    done = _go(
        world, lambda s: albums.add_photos(s, world['project'], album.smart_album_id, unknown)
    )
    assert (done.n_added, done.n_removed) == (0, 0)


def test_add_only_keeps_a_photo_after_the_entry_moves_and_sync_drops_it(
    world: dict[str, Any],
) -> None:
    src = source(world)
    pinned_key, pinned_id = _two_days(world, src, 'Pinned')
    synced_key, synced_id = _two_days(world, src, 'Synced')
    pinned = asyncio.run(make(world, pinned_id, 'add_only'))
    synced = asyncio.run(make(world, synced_id, 'sync'))
    assert pinned.n_added == 0
    assert _decisions(world, pinned.smart_album_id) == ['pinned', 'pinned']
    assert synced.n_added == 0
    for key in (pinned_key, synced_key):
        move(world, key, FAR, FAR + DAY)
    assert asyncio.run(photos_of(world, pinned.smart_album_id)) == _keys(world, 0, 1)
    assert asyncio.run(photos_of(world, synced.smart_album_id)) == set()


def test_add_only_pins_a_photo_that_arrives_later_at_the_next_pin(world: dict[str, Any]) -> None:
    key, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id, 'add_only'))
    late = asyncio.run(add_june_photo(world, 2))
    written = asyncio.run(run(world, lambda s: albums.pin_matches(s, world['project'], [key])))
    assert written == 1
    move(world, key, FAR, FAR + DAY)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 0, 1) | {late}


def test_a_photo_taken_out_is_not_pinned_back_and_a_switch_to_add_only_pins_what_is_there(
    world: dict[str, Any],
) -> None:
    _, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    _remove(world, album.smart_album_id, 0)
    patch = SmartAlbumModePatch(mode='add_only')
    answer = _go(world, lambda s: albums.set_mode(s, world['project'], album.smart_album_id, patch))
    assert (answer.mode, answer.n_added, answer.n_removed) == ('add_only', 0, 1)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 1)


def test_an_unknown_entry_gives_an_empty_album_and_a_moved_entry_moves_the_album(
    world: dict[str, Any],
) -> None:
    key, entry_id = _two_days(world, source(world))
    album = asyncio.run(make(world, entry_id))
    move(world, key, JUNE_FIRST + 3 * DAY, JUNE_FIRST + 3 * DAY + dt.timedelta(hours=8))
    assert asyncio.run(photos_of(world, album.smart_album_id)) == _keys(world, 3)
    _sql(
        world['pg'],
        'UPDATE smart_albums SET calendar_event_key = NULL WHERE smart_album_id = %s',
        album.smart_album_id,
    )
    _sql(world['pg'], 'DELETE FROM calendar_events WHERE calendar_event_key = %s', key)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == set()


# --- making, saving and dismissing ----------------------------------------------------------------------


def test_a_second_post_for_one_entry_makes_no_second_album(world: dict[str, Any]) -> None:
    _, entry_id = _two_days(world, source(world))
    first = asyncio.run(make(world, entry_id, 'add_only'))
    second = asyncio.run(make(world, entry_id, 'sync'))
    assert second.smart_album_id == first.smart_album_id
    assert second.mode == 'add_only'
    assert second.kind == 'calendar_album'
    assert (
        _sql(
            world['pg'], 'SELECT count(*) FROM smart_albums WHERE project_id = %s', world['project']
        )[0][0]
        == 1
    )


def test_a_suggestion_needs_eight_photos_by_the_albums_own_test(world: dict[str, Any]) -> None:
    src = source(world)
    key, _ = entry(world, src, 'Trip')
    assert asyncio.run(suggest(world, [key])) != []
    _sql(world['pg'], 'DELETE FROM smart_albums WHERE project_id = %s', world['project'])
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s',
        world['keys'][3],
    )
    assert asyncio.run(suggest(world, [key])) == []


def test_the_suggestions_count_and_cover_leave_out_a_blocked_person(world: dict[str, Any]) -> None:
    for day in (9, 10):
        asyncio.run(add_june_photo(world, day))
    key, _ = entry(world, source(world), 'Trip', JUNE_FIRST, JUNE_FIRST + 12 * DAY)
    assert len(asyncio.run(suggest(world, [key]))) == 1
    assert _suggestions(world).albums[0].photo_count == 10
    asyncio.run(create_person_rule(world, 'block'))
    card = _suggestions(world).albums[0]
    assert card.photo_count < 10
    assert card.cover_url is None or world['ids'][world['keys'][0]] not in card.cover_url


def test_an_entry_that_has_started_gets_a_suggestion_before_it_ends(world: dict[str, Any]) -> None:
    key, _ = entry(world, source(world), 'Long trip', JUNE_FIRST, FAR)
    assert len(asyncio.run(suggest(world, [key]))) == 1


def test_an_entry_that_has_not_started_gets_none(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    key, _ = entry(world, source(world), 'Trip')

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Clock:
            del tz
            return cls(2019, 6, 1, 9, tzinfo=dt.UTC)

    monkeypatch.setattr(albums, 'dt', SimpleNamespace(datetime=Clock, UTC=dt.UTC))
    assert asyncio.run(suggest(world, [key])) == []


def test_a_private_cancelled_skipped_or_switched_off_entry_gets_none(world: dict[str, Any]) -> None:
    src, off = source(world), source(world, enabled=False, title='Work')
    keys = [
        entry(world, src, 'Secret', visibility='private')[0],
        entry(world, src, 'Hidden', visibility='confidential')[0],
        entry(world, src, 'Gone', status='cancelled')[0],
        entry(world, src, 'Focus', event_type='focusTime')[0],
        entry(world, off, 'Off calendar')[0],
    ]
    assert asyncio.run(suggest(world, keys)) == []
    assert (
        _sql(
            world['pg'], 'SELECT count(*) FROM smart_albums WHERE project_id = %s', world['project']
        )[0][0]
        == 0
    )


def test_nothing_is_saved_by_the_machine_unless_the_source_says_so(world: dict[str, Any]) -> None:
    src = source(world)
    first = entry(world, src, 'One')[0]
    second = entry(world, src, 'Two')[0]
    third = entry(world, src, 'Three')[0]
    asyncio.run(suggest(world, [first], {src: None}))
    asyncio.run(suggest(world, [second], {}))
    asyncio.run(suggest(world, [third], {src: 8}))
    states = dict(
        _sql(
            world['pg'],
            'SELECT calendar_event_key, state FROM smart_albums WHERE project_id = %s',
            world['project'],
        )
    )
    assert states == {first: 'suggested', second: 'suggested', third: 'saved'}


def test_a_source_threshold_above_the_photos_leaves_the_album_a_suggestion(
    world: dict[str, Any],
) -> None:
    src = source(world)
    key, _ = entry(world, src, 'One')
    asyncio.run(suggest(world, [key], {src: 9}))
    assert (
        _sql(world['pg'], 'SELECT state FROM smart_albums WHERE project_id = %s', world['project'])[
            0
        ][0]
        == 'suggested'
    )


def test_dismissed_stays_dismissed_until_the_person_makes_the_album(world: dict[str, Any]) -> None:
    key, entry_id = entry(world, source(world), 'Trip')
    (made,) = asyncio.run(suggest(world, [key]))
    (card,) = _suggestions(world).albums
    done = _go(world, lambda s: albums.dismiss(s, world['project'], card.smart_album_id))
    assert done.state == 'dismissed'
    assert asyncio.run(suggest(world, [key])) == []
    assert _suggestions(world).albums == []
    back = asyncio.run(make(world, entry_id))
    assert (back.smart_album_id, back.state) == (card.smart_album_id, 'saved')
    assert (
        made
        == _sql(
            world['pg'],
            'SELECT smart_album_key FROM smart_albums WHERE smart_album_id = %s',
            card.smart_album_id,
        )[0][0]
    )


def test_save_keeps_a_suggestion_and_a_saved_album_cannot_be_dismissed(
    world: dict[str, Any],
) -> None:
    key, _ = entry(world, source(world), 'Trip')
    asyncio.run(suggest(world, [key]))
    (card,) = _suggestions(world).albums
    kept = _go(world, lambda s: albums.save(s, world['project'], card.smart_album_id))
    assert kept.state == 'saved'
    with pytest.raises(RequestRejectedError) as refused:
        _go(world, lambda s: albums.dismiss(s, world['project'], card.smart_album_id))
    assert refused.value.status_code == 409


def test_the_cap_is_fifty_suggestions_at_once_and_the_rest_wait(world: dict[str, Any]) -> None:
    src = source(world)
    keys = [
        entry(world, src, f'Trip {i}', JUNE_FIRST - i * dt.timedelta(minutes=1))[0]
        for i in range(MAX_SUGGESTED + 2)
    ]
    assert len(asyncio.run(suggest(world, keys))) == MAX_SUGGESTED
    waiting = [
        k
        for (k,) in _sql(
            world['pg'],
            'SELECT calendar_event_key FROM calendar_events e WHERE project_id = %s AND NOT EXISTS '
            '(SELECT 1 FROM smart_albums a WHERE a.calendar_event_key = e.calendar_event_key)',
            world['project'],
        )
    ]
    assert len(waiting) == 2
    assert asyncio.run(suggest(world, waiting)) == []
    (card,) = _suggestions(world).albums[:1]
    _go(world, lambda s: albums.dismiss(s, world['project'], card.smart_album_id))
    assert len(asyncio.run(suggest(world, waiting))) == 1


def test_the_newest_entries_are_suggested_first_when_the_cap_bites(world: dict[str, Any]) -> None:
    src = source(world)
    old = [
        entry(world, src, f'Old {i}', JUNE_FIRST - (i + 1) * DAY, FAR)[0]
        for i in range(MAX_SUGGESTED)
    ]
    new, _ = entry(world, src, 'New', JUNE_FIRST + dt.timedelta(minutes=5), FAR)
    made = asyncio.run(suggest(world, [*old, new]))
    assert len(made) == MAX_SUGGESTED
    got = {
        k
        for (k,) in _sql(
            world['pg'],
            'SELECT calendar_event_key FROM smart_albums WHERE project_id = %s',
            world['project'],
        )
    }
    assert new in got
    assert old[-1] not in got


def test_the_smart_album_list_and_its_total_leave_out_suggested_and_dismissed(
    world: dict[str, Any],
) -> None:
    src = source(world)
    first, _ = entry(world, src, 'One')
    second, _ = entry(world, src, 'Two')
    asyncio.run(suggest(world, [first, second]))
    listed = _go(world, lambda s: smart_albums.list_smart_albums(s, world['project'], PageQuery()))
    assert (listed.smart_albums, listed.total) == ([], 0)
    (a, b) = _suggestions(world).albums
    _go(world, lambda s: albums.save(s, world['project'], a.smart_album_id))
    _go(world, lambda s: albums.dismiss(s, world['project'], b.smart_album_id))
    listed = _go(world, lambda s: smart_albums.list_smart_albums(s, world['project'], PageQuery()))
    assert [x.smart_album_id for x in listed.smart_albums] == [a.smart_album_id]
    assert listed.total == 1


def test_a_count_that_timed_out_is_served_unknown_and_never_as_zero(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    key, _ = entry(world, source(world), 'Trip')
    asyncio.run(suggest(world, [key]))
    (counted,) = _suggestions(world).albums
    assert (counted.count_unknown, counted.photo_count > 0) == (False, True)

    async def too_late(*a: Any, **k: Any) -> None:
        return None

    monkeypatch.setattr(library_smart_albums, 'rows_in_budget', too_late)
    (unknown,) = _suggestions(world).albums
    assert unknown.count_unknown is True


def test_the_suggestions_are_paged_newest_first_by_key(world: dict[str, Any]) -> None:
    src = source(world)
    keys = [entry(world, src, f'Trip {i}')[0] for i in range(3)]
    asyncio.run(suggest(world, keys))
    first = _go(
        world, lambda s: albums.list_calendar_albums(s, world['project'], PageQuery(limit=2))
    )
    assert len(first.albums) == 2
    assert first.next_cursor is not None
    assert first.total == 3
    rest = _go(
        world,
        lambda s: albums.list_calendar_albums(
            s, world['project'], PageQuery(cursor=first.next_cursor, limit=2)
        ),
    )
    assert len(rest.albums) == 1
    assert rest.next_cursor is None
    seen = [a.smart_album_id for a in (*first.albums, *rest.albums)]
    assert len(set(seen)) == 3


# --- what only an album of a calendar entry may do ------------------------------------------------------


def test_add_remove_and_mode_answer_409_for_an_album_that_is_not_of_a_calendar_entry(
    world: dict[str, Any],
) -> None:
    rule = LibraryRule.model_validate(
        {'match': 'all', 'rules': [{'field': 'year', 'op': 'in', 'value': ['2019']}]}
    )
    body = SmartAlbumWrite(title='2019', kind='smart_album', rule=rule)
    plain = _go(world, lambda s: smart_albums.create_smart_album(s, world['project'], body))
    photos = SmartAlbumPhotosRequest(image_ids=image_ids(world, 0))
    calls = (
        lambda s: albums.add_photos(s, world['project'], plain.smart_album_id, photos),
        lambda s: albums.remove_photos(s, world['project'], plain.smart_album_id, photos),
        lambda s: albums.set_mode(
            s, world['project'], plain.smart_album_id, SmartAlbumModePatch(mode='add_only')
        ),
        lambda s: albums.save(s, world['project'], plain.smart_album_id),
    )
    for call in calls:
        with pytest.raises(RequestRejectedError) as refused:
            _go(world, call)
        assert refused.value.status_code == 409


def test_an_unknown_album_or_entry_answers_404(world: dict[str, Any]) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        _go(
            world,
            lambda s: albums.save(s, world['project'], '00000000-0000-4000-8000-000000000000'),
        )
    assert refused.value.status_code == 404
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(make(world, '00000000-0000-4000-8000-000000000000'))
    assert refused.value.status_code == 404


def test_a_calendar_album_cannot_be_put_through_the_smart_album_route(
    world: dict[str, Any],
) -> None:
    _, entry_id = entry(world, source(world), 'Trip')
    album = asyncio.run(make(world, entry_id))
    rule = LibraryRule.model_validate(
        {'match': 'all', 'rules': [{'field': 'year', 'op': 'in', 'value': ['2019']}]}
    )
    body = SmartAlbumWrite(title='x', kind='smart_album', rule=rule)
    with pytest.raises(smart_albums.SmartAlbumNotFoundError):
        _go(
            world,
            lambda s: smart_albums.save_smart_album(
                s, world['project'], album.smart_album_id, body
            ),
        )
    assert _album_row(world, album.smart_album_id)[2] == 'calendar_album'


def test_during_in_a_rule_a_person_writes_is_refused(world: dict[str, Any]) -> None:
    rule = LibraryRule.model_validate(
        {
            'match': 'all',
            'rules': [
                {
                    'field': 'calendar_event',
                    'op': 'during',
                    'value': ['3f2c1b0a-0000-4000-8000-000000000001'],
                }
            ],
        }
    )
    body = SmartAlbumWrite(title='x', kind='smart_album', rule=rule)
    with pytest.raises(RuleError):
        _go(world, lambda s: smart_albums.create_smart_album(s, world['project'], body))


def test_the_candidates_probe_is_by_key_and_leaves_out_an_entry_with_an_album(
    world: dict[str, Any],
) -> None:
    src = source(world)
    first, first_id = entry(world, src, 'One')
    second, _ = entry(world, src, 'Two')
    asyncio.run(make(world, first_id))
    found = asyncio.run(run(world, lambda s: repo.candidates(s, world['project'], [first, second])))
    assert [c.calendar_event_key for c in found] == [second]

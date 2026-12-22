"""The locked folder, offline: the fold, the visibility rank, the lists, the refusals of an act on a
locked photo, the PIN rules and the elevation arithmetic (chapter 13, INTERFACE section 10).

The database tier of the same lane is ``test_locked_surfaces.py`` and ``tests/db/test_accounts_plans.py``
(pending the wave run).
"""

from __future__ import annotations

import ast
import datetime as dt
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_args
from unittest.mock import AsyncMock, MagicMock

import pytest
from _route_helpers import api_routes
from _scan import parsed, sources, spelling, text as source_text
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from src.core.auth import Principal
from src.core.exceptions import RequestRejectedError
from src.db.queries.library_filter.visibility import summary_vis, visibility_clause
from src.db.repos import photo_reads, photos, vector_search
from src.db.repos.library_annotations import PhotoMarks
from src.domain import claim_builders_library_photo as builders, locked_elevation
from src.domain.account_records import SessionRecord
from src.domain.account_words import locked_move_sentence
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import FlagSet, Payload
from src.domain.claims import Claim, ClaimDraft, Subject, commit
from src.domain.fold_photo import fold_photo
from src.domain.library_visibility import (
    ARCHIVED,
    HIDDEN,
    LOCKED,
    SHOWN,
    TRASHED,
    VISIBILITY_SQL,
    visibility,
)
from src.domain.tallies import timeline_key
from src.main import app
from src.routers._access import required_scope, route_class
from src.routers.curation import _derived_send as derived_send
from src.schemas.curation.library_organise import (
    LibraryFilter,
    LibrarySelection,
    Visibility as WireVisibility,
)
from src.services import core_search
from src.services.accounts import AccountRefusalError, locked_access
from src.services.curation import image_serving
from src.services.library import annotations as photo_acts, exclusion_filters, query
from tests._fake_args import present


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

SRC = Path(__file__).resolve().parents[2] / 'src'
OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000cc'))
T0 = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
TRASH_TIME = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)


class History:
    """A photo's claims in the order they were made."""

    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, kind: ClaimKind, payload: Payload) -> int:
        n = len(self.claims) + 1
        draft = ClaimDraft(
            ActorKind.HUMAN, 'api', OP, kind, Subject(SubjectKind.PHOTO, photo_key=5), payload
        )
        self.claims.append(commit(draft, claim_id=n, at=T0 + dt.timedelta(minutes=n)))
        return n

    def lock(self, *, value: bool = True) -> int:
        return self.add(ClaimKind.LOCKED_SET, FlagSet(value=value))

    def hide(self, *, value: bool = True) -> int:
        return self.add(ClaimKind.HIDDEN_SET, FlagSet(value=value))

    def withdraw(self, claim_id: int) -> None:
        n = len(self.claims) + 1
        draft = withdraw_claim(claim_id, op_id=OP)
        self.claims.append(commit(draft, claim_id=n, at=T0 + dt.timedelta(minutes=n)))


# --- the fold -------------------------------------------------------------------------------


def test_a_photo_nobody_locked_is_not_locked() -> None:
    row = fold_photo(None, [], location_policy='store')
    assert (row.locked, row.locked_at, row.hidden) == (False, None, False)


def test_a_locked_photo_is_hidden_too_and_carries_the_time_of_the_lock() -> None:
    h = History()
    h.lock()
    row = fold_photo(None, h.claims, location_policy='store')
    assert (row.locked, row.hidden) == (True, True)
    assert row.locked_at == T0 + dt.timedelta(minutes=1)


def test_moving_out_restores_the_hidden_value_the_photo_had_before() -> None:
    plain = History()
    plain.lock()
    plain.lock(value=False)
    out = fold_photo(None, plain.claims, location_policy='store')
    assert (out.locked, out.hidden, out.locked_at) == (False, False, None)

    was_hidden = History()
    was_hidden.hide()
    was_hidden.lock()
    assert fold_photo(None, was_hidden.claims, location_policy='store').hidden is True
    was_hidden.lock(value=False)
    back = fold_photo(None, was_hidden.claims, location_policy='store')
    assert (back.locked, back.hidden) == (False, True)


def test_unhiding_a_locked_photo_does_not_unlock_it() -> None:
    h = History()
    h.lock()
    h.hide(value=False)
    row = fold_photo(None, h.claims, location_policy='store')
    assert (row.locked, row.hidden) == (True, True)


def test_a_withdrawn_lock_is_no_lock() -> None:
    h = History()
    locked = h.lock()
    h.withdraw(locked)
    row = fold_photo(None, h.claims, location_policy='store')
    assert (row.locked, row.hidden, row.locked_at) == (False, False, None)


def test_the_newest_lock_claim_decides_and_its_time_is_the_locked_at() -> None:
    h = History()
    h.lock()
    h.lock(value=False)
    h.lock()
    row = fold_photo(None, h.claims, location_policy='store')
    assert row.locked is True
    assert row.locked_at == T0 + dt.timedelta(minutes=3)


def test_the_lock_claim_builder_writes_a_locked_set_claim_on_the_photo() -> None:
    draft = builders.locked_set(7, value=True, op_id=OP)
    assert draft.kind is ClaimKind.LOCKED_SET
    assert draft.subject == Subject(SubjectKind.PHOTO, photo_key=7)
    assert draft.payload == FlagSet(value=True)


# --- the visibility rank --------------------------------------------------------------------


def test_locked_is_ranked_first_and_has_its_own_value() -> None:
    assert (SHOWN, ARCHIVED, HIDDEN, TRASHED, LOCKED) == (0, 1, 2, 3, 4)
    assert visibility(TRASH_TIME, True, True, locked=True) == LOCKED
    assert visibility(None, True, False, locked=True) == LOCKED
    assert visibility(None, True, False) == HIDDEN


@pytest.mark.parametrize('locked', [False, True])
@pytest.mark.parametrize('trashed_at', [None, TRASH_TIME])
@pytest.mark.parametrize('hidden', [False, True])
@pytest.mark.parametrize('archived', [False, True])
def test_the_sql_form_agrees_with_the_function_on_every_row(
    locked: bool, trashed_at: dt.datetime | None, hidden: bool, archived: bool
) -> None:
    flags = {
        'locked': locked,
        'trashed_at IS NOT NULL': trashed_at is not None,
        'hidden': hidden,
        'archived': archived,
    }
    arms = re.findall(r'WHEN (.+?) THEN (\d)', VISIBILITY_SQL)
    assert [condition for condition, _ in arms] == list(flags)
    default = re.search(r'ELSE (\d) END', VISIBILITY_SQL)
    assert default
    expected = next((int(v) for c, v in arms if flags[c]), int(default.group(1)))
    assert expected == visibility(trashed_at, hidden, archived, locked=locked)


def test_the_month_counts_count_locked_photos_apart() -> None:
    taken = dt.datetime.fromisoformat('2025-01-09T08:00')
    assert timeline_key(taken, None, True, False, locked=True) == (dt.date(2025, 1, 1), LOCKED)
    assert timeline_key(taken, None, True, False) == (dt.date(2025, 1, 1), HIDDEN)


# --- the lists ------------------------------------------------------------------------------


def test_the_hidden_list_leaves_locked_photos_out_and_the_locked_list_holds_only_them() -> None:
    assert 'NOT s.locked' in visibility_clause('hidden')
    assert visibility_clause('locked').startswith('s.locked')
    assert 's.trashed_at IS NULL' in visibility_clause('locked')


def test_no_other_list_can_show_a_locked_photo() -> None:
    # a locked photo is hidden, and each of these lists names `NOT s.hidden` or `trashed_at IS NULL` plus it
    for name in ('default', 'favourites', 'archived'):
        assert 'NOT s.hidden' in visibility_clause(name)
    assert 'NOT s.locked' in visibility_clause('trash')


def test_the_summaries_count_the_hidden_and_the_locked_list_apart() -> None:
    assert summary_vis('hidden') == (HIDDEN,)
    assert summary_vis('locked') == (LOCKED,)
    assert summary_vis('default') == (SHOWN,)


# --- an act on a locked photo ---------------------------------------------------------------

LOCKED_MARKS = PhotoMarks(hidden=True, locked=True)


@pytest.mark.parametrize(
    'act',
    [
        photo_acts.trash_act(),
        photo_acts.restore_act(),
        photo_acts.annotate_of({'archived': True}),
        photo_acts.annotate_of({'hidden': False}),
        photo_acts.annotate_of({'favourite': True}),
    ],
)
def test_no_act_but_the_lock_changes_a_locked_photo(act: photo_acts.PhotoAct) -> None:
    with pytest.raises(AccountRefusalError) as refused:
        photo_acts.refuse_locked(act, {5: LOCKED_MARKS})
    assert (refused.value.status, refused.value.code) == (409, 'photo_locked')


def test_a_move_into_or_out_of_the_folder_may_name_a_locked_photo() -> (
    None
):  # smoke: a move into or out of the folder may name a locked photo
    photo_acts.refuse_locked(photo_acts.lock_act(value=True), {5: LOCKED_MARKS})
    photo_acts.refuse_locked(photo_acts.lock_act(value=False), {5: LOCKED_MARKS})


def test_an_act_on_photos_that_are_not_locked_is_not_refused() -> (
    None
):  # smoke: an act on photos that are not locked is not refused
    photo_acts.refuse_locked(photo_acts.trash_act(), {5: PhotoMarks(), 6: PhotoMarks(hidden=True)})


def test_moving_in_writes_one_claim_for_a_photo_that_is_not_locked() -> None:
    plan = photo_acts.lock_act(value=True).plan
    assert set(plan(PhotoMarks(), 5, OP)) == {'locked'}
    assert plan(LOCKED_MARKS, 5, OP) == {}


def test_moving_out_writes_one_claim_for_a_locked_photo_only() -> None:
    plan = photo_acts.lock_act(value=False).plan
    assert set(plan(LOCKED_MARKS, 5, OP)) == {'locked'}
    assert plan(PhotoMarks(), 5, OP) == {}


def test_a_trashed_photo_cannot_be_moved_in() -> None:
    plan = photo_acts.lock_act(value=True).plan
    assert plan(PhotoMarks(trashed_at=TRASH_TIME), 5, OP) == {}


# --- the elevation, on a fake clock ---------------------------------------------------------


def _minutes(n: float) -> dt.datetime:
    return T0 + dt.timedelta(minutes=n)


def test_unlocking_opens_the_folder_for_fifteen_minutes() -> None:
    at, until = locked_elevation.opened(_minutes(0))
    assert (at, until) == (_minutes(0), _minutes(15))
    assert locked_elevation.is_open(until, _minutes(14.9))
    assert not locked_elevation.is_open(until, _minutes(15))
    assert not locked_elevation.is_open(None, _minutes(1))


def test_a_read_moves_the_end_to_fifteen_minutes_after_the_read() -> None:
    at, until = locked_elevation.opened(_minutes(0))
    assert locked_elevation.extended_until(at, until, _minutes(10)) == _minutes(25)


def test_a_read_that_would_gain_under_thirty_seconds_writes_nothing() -> None:
    at = _minutes(0)
    assert locked_elevation.extended_until(at, _minutes(25), _minutes(10.2)) is None
    assert locked_elevation.extended_until(at, _minutes(25), _minutes(10.6)) == _minutes(25.6)


def test_a_shut_folder_is_never_extended() -> None:
    at, until = locked_elevation.opened(_minutes(0))
    assert locked_elevation.extended_until(at, until, _minutes(15)) is None
    assert locked_elevation.extended_until(None, None, _minutes(1)) is None


def test_reads_every_minute_keep_the_folder_open_to_sixty_minutes_and_no_longer() -> None:
    at, until = locked_elevation.opened(_minutes(0))
    shut_at = None
    for minute in range(1, 100):
        now = _minutes(minute)
        if not locked_elevation.is_open(until, now):
            shut_at = minute
            break
        until = locked_elevation.extended_until(at, until, now) or until
    assert shut_at == 60
    assert until == _minutes(60)


def test_the_seconds_left_are_whole_and_zero_when_shut() -> None:
    _at, until = locked_elevation.opened(_minutes(0))
    assert locked_elevation.seconds_left(until, _minutes(0)) == 900
    assert locked_elevation.seconds_left(until, _minutes(14.5)) == 30
    assert locked_elevation.seconds_left(until, _minutes(15)) == 0
    assert locked_elevation.seconds_left(None, _minutes(0)) == 0


# --- who may reach a locked photo by id -----------------------------------------------------


def _session(*, open_until: dt.datetime | None, at: dt.datetime | None = None) -> SessionRecord:
    now = dt.datetime.now(dt.UTC)
    return SessionRecord(
        session_key=1,
        id=uuid.uuid4(),
        user_key=1,
        auth_method='password',
        created_at=now,
        last_seen_at=now,
        idle_expires_at=now + dt.timedelta(days=1),
        expires_at=now + dt.timedelta(days=30),
        reauth_at=None,
        elevated_at=at,
        elevated_until=open_until,
        revoked_at=None,
        user_id=uuid.uuid4(),
        role='user',
        is_owner=False,
        state='active',
    )


def test_a_request_that_bound_no_session_finds_the_folder_shut() -> None:
    assert locked_access.is_open() is False
    with pytest.raises(AccountRefusalError) as shut:
        locked_access.require_open()
    assert (shut.value.status, shut.value.code) == (403, 'locked_folder_locked')


def test_the_folder_is_open_only_inside_a_bound_session_that_unlocked_it() -> None:
    now = dt.datetime.now(dt.UTC)
    with locked_access.bound(_session(open_until=now + dt.timedelta(minutes=5), at=now)):
        assert locked_access.is_open() is True
    with locked_access.bound(_session(open_until=now - dt.timedelta(seconds=1), at=now)):
        assert locked_access.is_open() is False
    with locked_access.bound(_session(open_until=None)):
        assert locked_access.is_open() is False
    with locked_access.bound(None):
        assert locked_access.is_open() is False
    assert locked_access.is_open() is False


def test_a_key_principal_never_has_the_folder_open() -> None:
    key = Principal(kind='user', scopes=frozenset({'library.read'}), user_key=1)
    assert key.elevated is False
    assert key.is_session is False


class _Recorder:
    """A session that records the statements it is asked to run and finds no rows."""

    def __init__(self) -> None:
        self.sql: list[str] = []

    async def execute(self, statement: Any) -> list[Any]:
        self.sql.append(str(statement.compile(dialect=postgresql.dialect())))
        return []


async def _statement_for(**kw: bool) -> str:
    recorder = _Recorder()
    await photos.photo_keys_by_image_id(
        cast('Any', recorder), uuid.uuid4(), [uuid.uuid4().hex], **kw
    )
    return recorder.sql[0]


@pytest.mark.asyncio
async def test_an_image_id_of_a_locked_photo_names_nothing_unless_a_locked_route_asks() -> None:
    plain = await _statement_for()
    assert 'photo_state' in plain
    assert 'photo_state.locked' in plain
    allowed = await _statement_for(with_locked=True)
    assert 'photo_state' not in allowed


@pytest.mark.asyncio
@pytest.mark.parametrize(('mode', 'expected'), [('out', False), ('with', True), ('list', True)])
async def test_a_selection_finds_a_named_locked_photo_only_in_the_modes_that_say_so(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: bool
) -> None:
    seen: list[bool] = []

    async def found(
        _session: Any, _project: Any, _ids: Any, *, with_locked: bool = False
    ) -> dict[str, int]:
        seen.append(with_locked)
        return {}

    monkeypatch.setattr(query, 'photo_keys_by_image_id', found)
    await query._named_keys(cast('Any', None), uuid.uuid4(), [uuid.uuid4().hex], cast('Any', mode))
    assert seen == [expected]


def test_a_move_out_reads_the_folder_and_every_other_act_leaves_it_alone() -> None:
    assert photo_acts.lock_act(value=False).locked == 'list'
    assert photo_acts.lock_act(value=True).locked == 'with'
    for act in (
        photo_acts.trash_act(),
        photo_acts.restore_act(),
        photo_acts.annotate_of({'favourite': True}),
    ):
        assert act.locked == 'with'
        assert act.moves_lock is False


def test_a_move_out_by_filter_walks_the_locked_list_not_the_default_one() -> None:
    selection = LibrarySelection(filter=LibraryFilter())
    assert present(query._filter_spec(selection, None)).filter.visibility == 'default'
    assert present(query._filter_spec(selection, None, 'list')).filter.visibility == 'locked'
    assert present(query._filter_spec(selection, None, 'with')).filter.visibility == 'default'


def test_the_wire_cannot_ask_for_the_locked_list_as_a_filter_choice() -> None:
    assert 'locked' not in get_args(WireVisibility)
    with pytest.raises(ValidationError):
        LibraryFilter(visibility='locked')


def test_the_folder_routes_are_member_routes_and_a_key_of_a_library_may_read_and_write_them() -> (
    None
):
    base = '/curation/projects/{project}/library/locked'
    assert route_class('GET', f'{base}/photos') == 'member'
    assert route_class('POST', f'{base}/move_in') == 'member'
    assert required_scope('member', 'GET', f'{base}/photos') == 'library.read'
    assert required_scope('member', 'POST', f'{base}/move_out') == 'library.write'


def _folder_routes() -> dict[str, Any]:
    return {
        r.path.rsplit('/', 1)[1]: r.original_route
        for r in api_routes(app)
        if '/library/locked/' in r.path
    }


def test_the_list_and_the_move_out_need_the_open_folder_and_the_move_in_needs_a_pin() -> None:
    routes = _folder_routes()
    assert set(routes) == {'photos', 'move_in', 'move_out'}
    needs = {
        name: {
            d.dependency.__name__ for d in route.dependencies if hasattr(d.dependency, '__name__')
        }
        for name, route in routes.items()
    }
    assert '_open_folder' in needs['photos']
    assert '_open_folder' in needs['move_out']
    assert '_open_folder' not in needs['move_in']
    assert '_pin_is_set' in needs['move_in']


def test_the_moves_say_in_words_what_they_did() -> None:
    assert (
        locked_move_sentence(3, into=True, dry_run=False) == '3 photos moved to the locked folder.'
    )
    assert (
        locked_move_sentence(1, into=False, dry_run=False)
        == '1 photo moved out of the locked folder.'
    )
    assert (
        locked_move_sentence(2, into=True, dry_run=True)
        == '2 photos would move to the locked folder.'
    )
    assert 'locked folder' in locked_move_sentence(0, into=False, dry_run=False)


# --- every surface that takes the view leaves a locked photo out -----------------------------


def test_the_view_leaves_locked_photos_out_of_every_count_and_list() -> None:
    project = uuid.uuid4()
    plain = exclusion_filters.with_locked_out(exclusion_filters.ViewFilter(), project)
    assert plain.where == ('NOT s.locked',)
    assert plain.applies is True
    assert plain.params['xlk_project'] == project
    assert plain.left_out.startswith('SELECT xlk.photo_key FROM photo_state xlk')
    ruled = exclusion_filters.with_locked_out(
        exclusion_filters.ViewFilter(
            where=('NOT (r1)',), params={'xv1': 1}, left_out='SELECT xh.photo_key FROM x'
        ),
        project,
    )
    assert ruled.where == ('NOT (r1)', 'NOT s.locked')
    assert ruled.params['xv1'] == 1
    assert ruled.left_out.startswith('SELECT xh.photo_key FROM x UNION SELECT xlk.photo_key')
    assert 'photo_state s WHERE' in ruled.on('f.photo_key')[0]
    assert 'NOT s.locked' in ruled.on('f.photo_key')[0]


@pytest.mark.asyncio
@pytest.mark.parametrize('holds_one', [False, True])
async def test_the_view_filter_asks_the_partial_index_once_and_changes_only_for_a_library_with_a_lock(
    monkeypatch: pytest.MonkeyPatch, holds_one: bool
) -> None:
    session = MagicMock()
    session.execute = AsyncMock(return_value=MagicMock(scalar_one=lambda: holds_one))
    monkeypatch.setattr(
        query, 'library_scope', AsyncMock(return_value=MagicMock(exclusion_rules=()))
    )
    view = await exclusion_filters.view_filter(session, uuid.uuid4())
    assert session.execute.await_count == 1
    assert 'locked' in str(session.execute.await_args.args[0])
    assert view.where == (('NOT s.locked',) if holds_one else ())
    assert view.applies is holds_one


@pytest.mark.asyncio
async def test_a_created_output_and_send_to_project_never_keep_a_locked_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []

    async def kept(_session: Any, keys: Any, where: list[str], _params: Any) -> list[int]:
        seen.append(list(where))
        return list(keys)

    monkeypatch.setattr(exclusion_filters, '_kept', kept)
    await exclusion_filters.created_photo_keys(MagicMock(), MagicMock(exclusion_rules=()), [1, 2])
    assert seen == [['NOT s.locked']]


def test_the_face_search_of_the_built_in_library_answers_no_hidden_photo() -> None:
    chosen = core_search.face_filter(exclusion_filters.ViewFilter())
    assert 'NOT ps.hidden' in chosen.where
    assert 'ps.trashed_at IS NULL' in vector_search._FACE_FROM


# --- the file routes ----------------------------------------------------------------------


def _source(*, locked: bool) -> photo_reads.PhotoSource:
    return photo_reads.PhotoSource(
        photo_key=7,
        image_id=uuid.uuid4().hex,
        storage_key='store/aa/bb',
        size_bytes=10,
        imohash='00',
        content_sha256=None,
        width=4,
        height=3,
        locked=locked,
    )


@pytest.fixture
def photo_of(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``find_photo`` and ``find_crop`` over one photo the test makes."""

    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(image_serving, 'project_tx', no_tx)

    def make(source: photo_reads.PhotoSource) -> None:
        crop = photo_reads.CropSource(source, 1, (0.1, 0.1, 0.5, 0.5), None, None)
        monkeypatch.setattr(photo_reads, 'photo_source', AsyncMock(return_value=source))
        monkeypatch.setattr(photo_reads, 'crop_source', AsyncMock(return_value=crop))

    return make


@pytest.mark.asyncio
async def test_a_locked_photo_is_missing_to_every_file_route_until_the_folder_is_open(
    photo_of: Any,
) -> None:
    source = _source(locked=True)
    photo_of(source)
    for find, name in (
        (image_serving.find_photo, source.image_id),
        (image_serving.find_crop, uuid.uuid4().hex),
    ):
        with pytest.raises(RequestRejectedError) as shut:
            await find(MagicMock(), uuid.uuid4(), name)
        assert shut.value.status_code == 404
    with locked_access.bound(_session(open_until=None)), pytest.raises(RequestRejectedError):
        await image_serving.find_photo(MagicMock(), uuid.uuid4(), source.image_id)


@pytest.mark.asyncio
async def test_a_share_reads_a_photo_through_the_same_gate_and_a_locked_one_is_not_there(
    photo_of: Any,
) -> None:
    locked = _source(locked=True)
    photo_of(locked)
    assert await image_serving.read_photo(MagicMock(), uuid.uuid4(), uuid.uuid4()) is None
    open_one = _source(locked=False)
    photo_of(open_one)
    assert await image_serving.read_photo(MagicMock(), uuid.uuid4(), uuid.uuid4()) == open_one


@pytest.mark.asyncio
async def test_an_open_folder_serves_the_locked_photo_and_marks_the_read(
    photo_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(locked=True)
    photo_of(source)
    touched = AsyncMock()
    monkeypatch.setattr(locked_access, 'extend', touched)
    monkeypatch.setattr(
        image_serving,
        'build_rooted_store',
        lambda _roots: MagicMock(local_path_for=lambda key: f'/store/{key}'),
    )
    now = dt.datetime.now(dt.UTC)
    with locked_access.bound(_session(open_until=now + dt.timedelta(minutes=5), at=now)):
        found = await image_serving.find_photo(MagicMock(), uuid.uuid4(), source.image_id)
        crop = await image_serving.find_crop(MagicMock(), uuid.uuid4(), uuid.uuid4().hex)
    assert found.locked is True
    assert crop.photo.locked is True
    assert image_serving.derived_photo(found).locked is True
    assert touched.await_count == 2


@pytest.mark.asyncio
async def test_a_photo_that_is_not_locked_is_served_to_anyone_and_touches_nothing(
    photo_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(locked=False)
    photo_of(source)
    touched = AsyncMock()
    monkeypatch.setattr(locked_access, 'extend', touched)
    found = await image_serving.find_photo(MagicMock(), uuid.uuid4(), source.image_id)
    assert found.locked is False
    touched.assert_not_called()


def test_a_locked_photos_answers_are_never_stored_by_a_browser() -> None:
    kept = {'Cache-Control': 'private, max-age=31536000, immutable'}
    assert derived_send.protected(kept, locked=False) == kept
    shut = derived_send.protected(kept, locked=True)
    assert shut['Cache-Control'] == 'no-store'
    assert shut['Vary'] == 'Cookie'


def _calls(name: str) -> list[tuple[str, int, set[str]]]:
    return [
        (path.name, node.lineno, {k.arg or '' for k in node.keywords})
        for path in spelling(name, SRC / 'routers')  # a call spells the function it calls
        for node in ast.walk(parsed(path))
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == name
    ]


@pytest.mark.parametrize('sender', ['send_derived', 'send_stored_original'])
def test_every_route_that_sends_a_photos_bytes_says_whether_the_photo_is_locked(
    sender: str,
) -> None:
    calls = _calls(sender)
    assert calls, sender
    assert [c[:2] for c in calls if 'locked' not in c[2]] == []


def test_only_the_gate_and_the_inline_embed_read_a_photo_or_a_crop_source_by_id() -> None:
    """A new reader of ``photo_source`` or ``crop_source`` that is not ``find_photo`` or ``find_crop`` would
    bypass the folder's gate: it is named here, so adding one is a decision a review sees."""
    readers = set()
    for path in sources(SRC):
        if (
            re.search(r'\b(photo_source|crop_source)\(', source_text(path))
            and path.name != 'photo_reads.py'
        ):
            readers.add(path.name)
    assert readers == {'image_serving.py', 'item_embed_inline.py'}

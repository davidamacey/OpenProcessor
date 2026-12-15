"""``where_shared``: which photos a share may hold (chapter 15 INTERFACE section 3 fact 2 and section 5).

The rule is the one a person's choice passes (``where_added``) without the capture-time test and with the
photo-only test; a surface that serves videos reads the same rule without that last test (``where_media``). The
offline tests prove the derivation and that a share reads nothing of the culling profile;
the database tests (``-m db``, pending the wave run) seed a library and read the conjuncts as a statement.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest
from _eligibility_build import PROJECT, build
from _exclusion_worlds import _sql, add_june_photo, create_person_rule
from sqlalchemy import text

from src.db.queries.library_filter.objects import LibraryScope
from src.db.session import async_session_factory, project_tx
from src.domain.library_visibility import ActiveRule
from src.services.library.memories import eligibility as elig
from tests._fake_args import fake_session


def _shared_unit(
    monkeypatch: pytest.MonkeyPatch, *, blur: float | None = 30.0, rules: tuple[Any, ...] = ()
) -> elig.SharedEligibility:
    scope = LibraryScope(project_id=PROJECT, exclusion_rules=rules, blur_max=blur)

    async def fake_scope(*_a: Any, **_k: Any) -> LibraryScope:
        return scope

    async def meanings_must_not_be_read(*_a: Any, **_k: Any) -> bool:
        msg = 'a share reads no meanings'
        raise AssertionError(msg)

    monkeypatch.setattr(elig.query, 'library_scope', fake_scope)
    monkeypatch.setattr(elig, 'meanings_on', meanings_must_not_be_read)
    monkeypatch.setattr(elig, 'project_tx', lambda *_a: contextlib.nullcontext())
    return asyncio.run(elig.shared_eligibility(fake_session(), PROJECT))


def test_where_shared_is_where_added_without_the_capture_time_test_and_with_the_photo_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = ActiveRule(None, 'text', 'block', {'text': 'receipt'})
    added = build(monkeypatch, on=True, rules=(rule,)).where_added
    shared = _shared_unit(monkeypatch, rules=(rule,)).where_shared
    assert set(added) - set(shared) == {elig.DATED}
    assert set(shared) - set(added) == {elig.PHOTO_ONLY}
    assert elig.DATED == 's.taken_local IS NOT NULL'
    assert elig.PHOTO_ONLY == "s.media_kind = 'photo'"


def test_where_shared_keeps_every_other_conjunct_of_the_shown_list_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    added = build(monkeypatch, on=False).where_added
    shared = _shared_unit(monkeypatch).where_shared
    assert shared == (*(c for c in added if c != elig.DATED), elig.PHOTO_ONLY)


def test_a_conjunct_added_to_the_shown_list_reaches_the_share_rule() -> None:
    assert elig.shared_where(('a', elig.DATED, 'later')) == ('a', 'later', elig.PHOTO_ONLY)


def test_the_media_rule_is_the_share_rule_without_the_photo_test_and_a_new_conjunct_reaches_it() -> (
    None
):
    assert elig.media_where(('a', elig.DATED, 'later')) == ('a', 'later')
    assert elig.shared_where(('a',)) == (*elig.media_where(('a',)), elig.PHOTO_ONLY)


def test_where_media_is_where_shared_without_the_photo_test_and_keeps_the_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = ActiveRule(None, 'text', 'block', {'text': 'receipt'})
    shared = _shared_unit(monkeypatch, rules=(rule,))
    assert elig.PHOTO_ONLY in shared.where_shared
    assert shared.where_media == tuple(c for c in shared.where_shared if c != elig.PHOTO_ONLY)
    assert elig.PHOTO_ONLY not in shared.where_media
    assert len(shared.where_media) == len(shared.where_shared) - 1


def test_a_share_does_not_carry_the_quality_stack_or_utility_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = build(monkeypatch, on=True)
    shared = elig.shared_where(e.where_added)
    text = ' AND '.join(shared)
    assert 'photo_signals' not in text
    assert all(c not in shared for c in e.utility)
    assert 'TRUE' not in shared


def test_an_unreadable_culling_profile_does_not_stop_a_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = _shared_unit(monkeypatch, blur=None)
    assert shared.where_shared[-1] == elig.PHOTO_ONLY
    with pytest.raises(elig.EligibilityError, match='culling profile'):
        build(monkeypatch, on=False, blur=None)  # the memories rule still fails closed


def test_a_share_rule_carries_the_values_of_a_blocking_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = ActiveRule(None, 'text', 'block', {'text': 'receipt'})
    plain = _shared_unit(monkeypatch)
    with_rule = _shared_unit(monkeypatch, rules=(rule,))
    assert len(with_rule.where_shared) == len(plain.where_shared) + 1
    assert any('receipt' in str(v).lower() for v in with_rule.params.values())


# --- against a database ------------------------------------------------------------------------------


async def _shared(world: dict[str, Any], *, media: bool = False) -> set[int]:
    """The photos of the world the share rule lets through, read as the statement a share page runs (``media``: the
    rule of a surface that serves videos too)."""
    async with async_session_factory()() as session:
        rule = await elig.shared_eligibility(session, world['project'])
    where = ' AND '.join(rule.where_media if media else rule.where_shared)
    statement = text(f'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :p AND {where}')
    async with async_session_factory()() as session, project_tx(session, world['project']):
        found = await session.execute(statement, {'p': world['project'], **rule.params})
        return {r[0] for r in found}


@pytest.mark.db
@pytest.mark.asyncio
async def test_every_photo_of_the_world_is_shared_and_an_undated_one_too(
    world: dict[str, Any],
) -> None:
    keys = set(world['keys'])
    assert await _shared(world) == keys
    undated = world['keys'][5]
    _sql(world['pg'], 'UPDATE photo_state SET taken_local = NULL WHERE photo_key = %s', undated)
    assert undated in await _shared(world)  # a memory would leave it out


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change',
    [
        'hidden = true',
        'archived = true',
        'trashed_at = now()',
        'hidden = true, locked = true',
        "media_kind = 'video'",
    ],
)
async def test_a_hidden_archived_trashed_locked_or_video_photo_is_not_shared(
    world: dict[str, Any], change: str
) -> None:
    gone = world['keys'][3]
    _sql(world['pg'], f'UPDATE photo_state SET {change} WHERE photo_key = %s', gone)
    assert await _shared(world) == set(world['keys']) - {gone}


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_video_is_listed_by_the_media_rule_and_left_out_by_the_photo_rule(
    world: dict[str, Any],
) -> None:
    video = world['keys'][3]
    _sql(world['pg'], "UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", video)
    assert await _shared(world, media=True) == set(world['keys'])
    assert await _shared(world) == set(world['keys']) - {video}


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change',
    ['hidden = true', 'archived = true', 'trashed_at = now()', 'hidden = true, locked = true'],
)
async def test_a_hidden_archived_trashed_or_locked_video_is_not_listed(
    world: dict[str, Any], change: str
) -> None:
    gone = world['keys'][3]
    _sql(
        world['pg'],
        f"UPDATE photo_state SET media_kind = 'video', {change} WHERE photo_key = %s",
        gone,
    )
    assert await _shared(world, media=True) == set(world['keys']) - {gone}


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_not_yet_processed_is_not_shared(world: dict[str, Any]) -> None:
    fresh = await add_june_photo(world, 9)  # its face ledger rows are pending
    assert fresh not in await _shared(world)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_a_blocking_rule_covers_is_not_shared_and_a_rule_added_now_counts(
    world: dict[str, Any],
) -> None:
    ana_assigned, ana_suggested, bo = world['keys'][:3]
    assert ana_assigned in await _shared(world)
    await create_person_rule(world, 'block')
    left = await _shared(world)
    assert ana_assigned not in left
    assert ana_suggested not in left
    assert bo in left


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_a_hide_rule_covers_is_not_shared(world: dict[str, Any]) -> None:
    ana_assigned = world['keys'][0]
    await create_person_rule(world, 'hide')
    assert ana_assigned not in await _shared(world)

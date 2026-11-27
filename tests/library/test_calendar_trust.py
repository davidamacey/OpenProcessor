"""Trust: what the person's own decisions on one calendar's matches earn it.

Nearly always rejected offers to turn the calendar off, nearly always accepted offers to accept its matches without
asking. Only decisions the person made count, an offer they dismissed is not repeated, and nothing is done until
they take it.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT
from _calendar_sources_fake import SourcesRepo, Tx
from pydantic import ValidationError

from src.db.repos import calendar_matches as matches_repo
from src.domain import calendar_matching as cm
from src.domain.calendar_albums import DEFAULT_AUTO_ALBUM_PHOTOS, MIN_ALBUM_PHOTOS
from src.schemas.curation.library_calendar import CalendarSourcesPatch, CalendarSourceToggle
from src.services.library.calendar import sources


@pytest.mark.parametrize(
    ('accepted', 'rejected', 'dismissed', 'expected'),
    [
        (1, 9, None, 'disable'),
        (2, 8, None, 'disable'),
        (9, 1, None, 'auto_accept'),
        (10, 0, None, 'auto_accept'),
        (0, 10, None, 'disable'),
        (1, 8, None, None),
        (8, 1, None, None),
        (0, 0, None, None),
        (3, 7, None, None),
        (5, 5, None, None),
        (8, 2, None, None),
        (1, 9, 'disable', None),
        (9, 1, 'auto_accept', None),
        (1, 9, 'auto_accept', 'disable'),
        (9, 1, 'disable', 'auto_accept'),
    ],
)
def test_the_offer_follows_the_rate_of_the_persons_decisions(
    accepted: int, rejected: int, dismissed: str | None, expected: str | None
) -> None:
    assert cm.trust_offer(accepted, rejected, dismissed) == expected


def test_the_default_limit_of_the_automatic_accept_is_inside_the_range_the_switch_takes() -> None:
    assert 0.5 <= cm.DEFAULT_AUTO_ACCEPT_SCORE <= 1


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SourcesRepo:
    made = SourcesRepo(seeded=False)
    monkeypatch.setattr(sources, 'repo', made)
    monkeypatch.setattr(sources, 'project_tx', lambda s, p: Tx())
    return made


def _counts(monkeypatch: pytest.MonkeyPatch, by_source: dict[int, tuple[int, int]]) -> None:
    async def counts(session: Any, project: Any, account_key: int) -> dict[int, tuple[int, int]]:
        return by_source

    monkeypatch.setattr(matches_repo, 'trust_counts', counts)


def _listed(world: SourcesRepo) -> list[Any]:
    served = asyncio.run(sources.list_sources(NO_SESSION, PROJECT, str(world.account.account_id)))
    return served.sources


def test_a_calendar_the_person_never_decided_has_no_trust(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add()
    _counts(monkeypatch, {})
    assert _listed(world)[0].trust is None


def test_nine_of_ten_rejected_offers_to_turn_the_calendar_off_in_words(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add()
    _counts(monkeypatch, {0: (1, 9)})
    trust = _listed(world)[0].trust
    assert (trust.n_accepted, trust.n_rejected, trust.rate) == (1, 9, 0.1)
    assert trust.offer == 'disable'
    assert trust.sentence == 'You rejected 9 of 10 matches from this calendar. Turn it off?'


def test_nine_of_ten_accepted_offers_the_automatic_accept_and_names_its_limit(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add()
    _counts(monkeypatch, {0: (9, 1)})
    trust = _listed(world)[0].trust
    assert trust.offer == 'auto_accept'
    assert trust.sentence == (
        'You accepted 9 of 10 matches from this calendar. '
        'Accept its matches of 85% or more without asking?'
    )


def test_nine_decisions_offer_nothing_but_the_counts_are_served(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add()
    _counts(monkeypatch, {0: (0, 9)})
    trust = _listed(world)[0].trust
    assert (trust.offer, trust.sentence, trust.n_rejected) == (None, None, 9)


def test_a_dismissed_offer_is_not_made_again_but_the_other_one_still_can_be(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add(dismissed='disable')
    world.add(dismissed='auto_accept')
    _counts(monkeypatch, {0: (1, 9), 1: (1, 9)})
    first, second = (s.trust for s in _listed(world))
    assert first.offer is None
    assert second.offer == 'disable'


def test_a_calendar_already_off_is_not_offered_to_be_turned_off_nor_one_that_accepts_offered_it(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add(enabled=False)
    world.add(accept=0.9)
    _counts(monkeypatch, {0: (1, 9), 1: (9, 1)})
    assert [s.trust.offer for s in _listed(world)] == [None, None]


def test_taking_an_offer_is_the_persons_own_patch_and_nothing_else_changes_it(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = world.add()
    _counts(monkeypatch, {0: (9, 1)})
    assert world.rows[first]['accept'] is None
    body = CalendarSourcesPatch.model_validate(
        {
            'sources': [
                {
                    'source_id': str(first),
                    'enabled': True,
                    'auto_accept_min_score': cm.DEFAULT_AUTO_ACCEPT_SCORE,
                }
            ]
        }
    )
    done = asyncio.run(
        sources.patch_sources(NO_SESSION, PROJECT, str(world.account.account_id), body)
    )
    assert world.rows[first]['accept'] == cm.DEFAULT_AUTO_ACCEPT_SCORE
    trust = done.sources[0].trust
    assert trust is not None
    assert trust.offer is None
    assert uuid.UUID(done.sources[0].source_id) == first


@pytest.fixture
def seeded(pg: Any) -> Any:
    from _calendar_matches_seed import Matches
    from db._library_people_seed import new_people_world

    return Matches(new_people_world(pg))


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_only_the_persons_own_decisions_count_for_each_calendar_of_the_account(
    seeded: Any,
) -> None:
    from _calendar_matches_seed import Matches

    a = seeded.source()
    b = seeded.source()
    for _ in range(3):
        seeded.match(a, score=0.9, state='accepted', decided_by='person')
    for _ in range(2):
        seeded.match(a, score=0.9, state='rejected', decided_by='person')
    for _ in range(4):
        seeded.match(a, score=0.9, state='accepted', decided_by='auto')
    seeded.match(a, score=0.9, state='accepted')
    seeded.match(a, score=0.9, state='rejected')
    seeded.match(a, score=0.9)
    seeded.match(b, score=0.9, state='rejected', decided_by='person')
    elsewhere = Matches(seeded.w)
    seeded.match(elsewhere.source(), score=0.9, state='rejected', decided_by='person')
    got = seeded.w.run(lambda s: matches_repo.trust_counts(s, seeded.w.project, seeded.account))
    assert got == {a: (3, 2), b: (0, 1)}


def _patch(world: SourcesRepo, source: uuid.UUID, **fields: Any) -> Any:
    body = CalendarSourcesPatch.model_validate(
        {'sources': [{'source_id': str(source), 'enabled': True, **fields}]}
    )
    return asyncio.run(
        sources.patch_sources(NO_SESSION, PROJECT, str(world.account.account_id), body)
    )


def test_not_now_stores_the_dismissed_offer_and_the_offer_goes_away(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = world.add()
    _counts(monkeypatch, {0: (1, 9)})
    assert _listed(world)[0].trust.offer == 'disable'
    done = _patch(world, first, trust_offer_dismissed='disable')
    assert world.rows[first]['dismissed'] == 'disable'
    assert done.sources[0].trust.offer is None
    assert world.writes[-1][2] == {'trust_offer_dismissed': 'disable'}


def test_a_patch_without_the_answer_leaves_a_dismissed_offer_and_null_clears_it(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = world.add(dismissed='disable')
    _counts(monkeypatch, {0: (1, 9)})
    _patch(world, first)
    assert world.rows[first]['dismissed'] == 'disable'
    done = _patch(world, first, trust_offer_dismissed=None)
    assert world.rows[first]['dismissed'] is None
    assert done.sources[0].trust.offer == 'disable'


def test_an_answer_that_is_not_an_offer_is_refused() -> None:
    with pytest.raises(ValidationError):
        CalendarSourcesPatch.model_validate(
            {
                'sources': [
                    {'source_id': str(uuid.uuid4()), 'enabled': True, 'trust_offer_dismissed': 'x'}
                ]
            }
        )


def test_every_calendar_serves_the_limits_its_switches_start_at_and_the_switch_takes_them(
    world: SourcesRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add()
    world.add(album=30, accept=0.95)
    _counts(monkeypatch, {})
    for served in _listed(world):
        assert served.default_auto_album_min_photos == DEFAULT_AUTO_ALBUM_PHOTOS
        assert served.default_auto_accept_min_score == cm.DEFAULT_AUTO_ACCEPT_SCORE
        assert DEFAULT_AUTO_ALBUM_PHOTOS >= MIN_ALBUM_PHOTOS
        CalendarSourceToggle(
            source_id=str(uuid.uuid4()),
            enabled=True,
            auto_album_min_photos=served.default_auto_album_min_photos,
            auto_accept_min_score=served.default_auto_accept_min_score,
        )

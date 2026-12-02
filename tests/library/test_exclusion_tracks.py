"""Tracks under the exclusion rules (audit M2, ruled): a track card, GPX or a video's, is dropped
whole when its time span overlaps a hidden date (a range or a yearly date) or its box meets a hidden
place's area, and a video's track goes with the video's date, read from the video's photo row. No point is clipped. The
library summary counts videos and tracks through the same view.

The offline cases check the conjuncts; the DB cases (``-m db``) are pending the wave run.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import pytest
from _exclusion_worlds import _sql

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import track_view_clauses
from src.db.queries.library_filter.objects import LibraryScope
from src.db.session import async_session_factory, project_tx
from src.domain.library_visibility import ActiveRule
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.schemas.curation.library_metadata import TrackQuery, TracksQuery
from src.services.library import exclusions, query, summary
from src.services.library.metadata import tracks


SCOPE = LibraryScope(project_id=uuid.UUID(int=3), location_policy='store')


def _clauses(*rules: ActiveRule) -> tuple[list[str], dict[str, Any]]:
    b = Binder(prefix='xt')
    return track_view_clauses(rules, SCOPE, b), b.params


def test_only_hide_rules_of_a_date_or_a_place_drop_a_track() -> None:
    person = ActiveRule(1, 'person', 'hide', {'entity_key': 4}, person_key=4)
    blocked = ActiveRule(2, 'date_range', 'block', {'from': '2019-06-01', 'to': '2019-06-01'})
    assert _clauses(person, blocked) == ([], {})


def test_a_date_range_drops_a_track_whose_span_meets_it_in_any_time_zone() -> None:
    rule = ActiveRule(1, 'date_range', 'hide', {'from': '2019-06-01', 'to': '2019-06-02'})
    (clause,), params = _clauses(rule)
    assert 't.end_utc' in clause
    assert 't.start_utc' in clause
    assert "interval '14 hours'" in clause
    assert {v for v in params.values() if isinstance(v, str)} == {'2019-06-01', '2019-06-02'}
    assert (
        'vs.taken_local' in clause
    )  # a video's track goes with the video's date, read from its photo
    assert 'capture' not in clause


def test_a_place_drops_a_track_whose_box_reaches_its_towns() -> None:
    country = ActiveRule(1, 'place', 'hide', {'country_code': 'PT'})
    box = ActiveRule(2, 'place', 'hide', {'bbox': [-9.2, 38.6, -9.0, 38.8]})
    (clause,), params = _clauses(country, box)
    assert 'geo_places' in clause
    assert 'point(g.lon, g.lat) <@ box(' in clause
    assert 'PT' in params.values()
    assert 't.min_lon' in clause
    assert 't.max_lat' in clause


def test_a_video_track_goes_with_its_hidden_video() -> None:
    rule = ActiveRule(1, 'annual_date', 'hide', {'month': 12, 'day': 24, 'span_days': 1})
    (clause,), _params = _clauses(rule)
    assert 'vs.taken_local' in clause
    assert 'generate_series' in clause


def _track(world: dict[str, Any], start: dt.datetime, box: tuple[float, ...]) -> str:
    (track_id,) = _sql(
        world['pg'],
        'INSERT INTO media_tracks (project_id, source_kind, file_name, start_utc, end_utc, '
        'n_points, min_lon, min_lat, max_lon, max_lat, simplified, policy_applied) '
        "VALUES (%s, 'gpx_upload', 'walk.gpx', %s, %s, 2, %s, %s, %s, %s, "
        "'{\"type\": \"LineString\", \"coordinates\": []}'::jsonb, 'store') RETURNING track_id",
        world['project'], start, start + dt.timedelta(hours=2), *box,
    )[0]  # fmt: skip
    return str(track_id)


async def _rule(world: dict[str, Any], subject_kind: str, subject: dict[str, Any]) -> None:
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': subject_kind, 'subject': subject, 'level': 'hide'}
    )
    async with async_session_factory()() as session:
        await exclusions.create_rule(session, world['project'], request)


async def _served(world: dict[str, Any], ids: list[str]) -> tuple[set[str], int, list[bool], int]:
    project = world['project']
    async with async_session_factory()() as session:
        page = await tracks.list_tracks(session, project, TracksQuery(limit=50))
    found = []
    for track_id in ids:
        async with async_session_factory()() as session:
            detail = await tracks.track_detail(
                session, project, uuid.UUID(track_id), TrackQuery(limit=10)
            )
        found.append(detail is not None)
    async with async_session_factory()() as session, project_tx(session, project):
        scope = await query.library_scope(session, project, positions=False)
        counted = await summary.library_summary(session, scope)
    return {t.track_id for t in page.tracks}, page.total, found, counted.tracks_total


@pytest.mark.db
def test_a_track_in_a_hidden_date_or_near_a_hidden_place_is_not_served(
    world: dict[str, Any],
) -> None:
    lisbon = (-9.2, 38.7, -9.1, 38.75)
    far = (150.0, -30.0, 150.1, -29.9)
    _sql(
        world['pg'],
        'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, lat, lon, '
        "dataset_version) VALUES (990000001, 'Zedtown', 'Zedtown', 'ZZ', 38.9, -9.3, 'test') "
        'ON CONFLICT (geonames_id) DO NOTHING',
    )
    on_the_day = _track(world, dt.datetime(2019, 6, 1, 23, tzinfo=dt.UTC), far)
    near_zz = _track(world, dt.datetime(2020, 3, 1, 9, tzinfo=dt.UTC), lisbon)
    kept = _track(world, dt.datetime(2020, 3, 2, 9, tzinfo=dt.UTC), far)
    ids = [on_the_day, near_zz, kept]
    assert asyncio.run(_served(world, ids)) == (set(ids), 3, [True, True, True], 3)
    asyncio.run(_rule(world, 'date_range', {'from': '2019-06-02', 'to': '2019-06-02'}))
    asyncio.run(_rule(world, 'place', {'country_code': 'ZZ'}))
    assert asyncio.run(_served(world, ids)) == ({kept}, 1, [False, False, True], 1)

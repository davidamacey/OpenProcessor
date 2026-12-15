"""A video the library could not take in is listed in the health report with its plain reason (w26 gate: a
file with no moov, a plain text file named .mp4 and a truncated one were "not registered" with nothing said)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.clients.photo_path_errors import PhotoPathError
from src.domain import health_words
from src.domain.video_words import REFUSAL_WORDS
from src.services.library import health_report as hr
from tests._fake_args import fake_job_context, fake_photo_path_client


def _read(width: int | None, height: int | None) -> Any:
    streams = SimpleNamespace(
        container='mp4', video=None, audio=None, width=width, height=height,
        duration_s=None, frame_rate=None, rotation_deg=None,
    )  # fmt: skip
    return SimpleNamespace(tracks=SimpleNamespace(streams=streams))


@pytest.mark.asyncio
async def test_a_video_with_no_picture_size_is_refused_unreadable_and_a_readable_one_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = [_read(None, None), _read(1920, 1080), PhotoPathError('c', 'failed', 'outage')]

    async def read_videos(_client: Any, items: Any) -> list[Any]:
        assert [i[0] for i in items] == ['a', 'b', 'c']
        return answers

    monkeypatch.setattr(hr, 'read_videos', read_videos)
    found = await hr.video_refusals(
        fake_photo_path_client(object()), [('a', 10), ('b', 20), ('c', 30)]
    )
    assert found == {'a': 'video_unreadable'}


def test_the_sentence_of_a_refused_video_names_the_file_and_the_reason() -> None:
    sentence = health_words.sentence_of(
        'unknown_file', 'source/p/no_moov.mp4', {health_words.DETAIL_REFUSED: 'video_unreadable'}
    )
    assert sentence.startswith('no_moov.mp4 was not imported')
    assert REFUSAL_WORDS['video_unreadable'] in sentence


def test_an_unknown_finding_of_a_refused_video_carries_its_reason() -> None:
    finding = hr._unknown_finding(hr.UnknownFile('source/p/x.mp4', False, 'video_unreadable'))
    assert finding.detail[health_words.DETAIL_REFUSED] == 'video_unreadable'
    plain = hr._unknown_finding(hr.UnknownFile('source/p/x.jpg', False))
    assert health_words.DETAIL_REFUSED not in plain.detail


def test_a_finding_serves_the_refusal_word_apart_from_the_sentence() -> None:
    assert (
        health_words.refusal_of({health_words.DETAIL_REFUSED: 'video_unreadable'})
        == 'video_unreadable'
    )
    assert health_words.refusal_of({health_words.DETAIL_REFUSED: 'not_a_word'}) is None
    assert health_words.refusal_of({}) is None


@pytest.mark.asyncio
async def test_a_video_the_source_does_not_list_and_the_library_refused_is_found_by_its_own_walk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """The folder source lists image extensions only, so no ingest record exists for a video and the unknown-file
    list never held one (w28: no_moov, not_a_video and truncated_moov were refused at registration, the report said
    nothing). The walk lists the videos, drops the held ones and the quarantined, reads the rest."""
    from tests.jobs_fakes import FakeJobContext

    base = 'source/set/'
    listed = {
        f'{base}no_moov.mp4', f'{base}held.mp4', f'{base}fine.mp4', f'{base}fresh.mp4',
        f'{base}.op-quarantine/old.mp4', f'{base}already.mp4',
    }  # fmt: skip
    monkeypatch.setattr(hr, '_list_videos', lambda _path, _stop: listed)

    async def held(_session: Any, _project: Any, keys: list[str]) -> set[str]:
        return {k for k in keys if k.endswith('held.mp4')}

    monkeypatch.setattr(hr, 'keys_still_held', held)
    old, new = 1_000.0, 10**12

    def stat(paths: list[str]) -> dict[str, tuple[str, float]]:
        return {p: (f'{p}\x1f1:77', new if p.endswith('fresh.mp4') else old) for p in paths}

    monkeypatch.setattr(hr, '_stat_versions', stat)
    asked: list[list[tuple[str, int]]] = []

    async def refusals(_client: Any, files: list[tuple[str, int]]) -> dict[str, str]:
        asked.append(files)
        return {k: 'video_unreadable' for k, _ in files if k.endswith('no_moov.mp4')}

    monkeypatch.setattr(hr, 'video_refusals', refusals)
    monkeypatch.setattr(hr, 'get_photo_path_client', lambda: object())
    root = hr.RootReading('set', base, tmp_path, 'source-id')
    ctx = FakeJobContext()
    found = await hr._refused_videos(
        fake_job_context(ctx), ctx.project_id, root, {f'{base}already.mp4'}
    )
    assert found == [hr.UnknownFile(f'{base}no_moov.mp4', False, 'video_unreadable')]
    # the held, quarantined, skipped and still-settling files were never read
    assert [k for k, _ in asked[0]] == [f'{base}fine.mp4', f'{base}no_moov.mp4']


def test_the_served_finding_of_a_refused_video_carries_the_refusal_and_any_other_does_not() -> None:
    import datetime as dt

    from src.db.repos.library_health import FindingRow

    now = dt.datetime(2026, 12, 5, tzinfo=dt.UTC)

    def row(kind: str, detail: dict[str, Any]) -> FindingRow:
        return FindingRow(1, kind, None, 'source/set/no_moov.mp4', detail, now, None, None, None)

    refused = hr._wire(row('unknown_file', {health_words.DETAIL_REFUSED: 'video_unreadable'}))
    assert refused.refusal == 'video_unreadable'
    assert 'was not imported' in refused.sentence
    assert hr._wire(row('unknown_file', {})).refusal is None
    assert hr._wire(row('missing_original', {})).refusal is None

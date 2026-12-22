"""A send that names videos (plan 13 section 4.10, card VC7): the dry run counts their kept stills apart from the
photos, a videos-only send still starts its job, and the job runs the still phase after the photos and reports what it
did. The recorded statements stand in for the database (the real ones are in the wave rows)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from jobs_fakes import FakeJobContext

from src.db.repos.video_still_reads import StillCount
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_people import ExistingProjectTarget, SendToProjectRequest
from src.services.library import send_to_project as send
from src.services.library.video.send_stills import StillCounts
from src.services.projects.combine import job
from src.services.projects.combine.execute import LeaseLostError
from src.services.projects.combine.selection import SendSelection
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    from collections.abc import Sequence

LIBRARY = uuid.UUID(int=1)
STILLS = StillCount(3, 5, {'car': 4, 'person': 1})


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    async def not_held(_l: uuid.UUID, _t: Any, keys: Sequence[int]) -> list[int]:
        seen.append(f'photos:{list(keys)}')
        return list(keys)

    async def count_stills(_session: Any, videos: Sequence[int]) -> StillCount:
        seen.append(f'stills:{list(videos)}')
        return STILLS

    class _Tx:
        def __init__(self, *_a: Any) -> None: ...

        async def __aenter__(self) -> None: ...

        async def __aexit__(self, *_exc: object) -> None: ...

    monkeypatch.setattr(send, '_not_held', not_held)
    monkeypatch.setattr(send, 'count_stills', count_stills)
    monkeypatch.setattr(send, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(send, 'project_tx', _Tx)
    return seen


@pytest.mark.asyncio
async def test_the_dry_run_counts_the_videos_stills_apart_and_never_as_photos(
    counted: list[str],
) -> None:
    counts = await send.count_send(LIBRARY, None, (1, 3), include_items=False, video_keys=(2, 4))
    assert counts.new_keys == (1, 3)  # the photos only: a video key never reaches the photo lookup
    assert counted[0] == 'photos:[1, 3]'
    assert counted[1] == 'stills:[2, 4]'
    assert counts.video_keys == (2, 4)
    with_items = await send.count_send(LIBRARY, None, (), include_items=True, video_keys=(2, 4))
    assert with_items.stills == STILLS


@pytest.mark.asyncio
async def test_a_dry_run_of_a_send_without_items_counts_bare_stills_and_no_box_or_class(
    counted: list[str],
) -> None:
    counts = await send.count_send(LIBRARY, None, (), include_items=False, video_keys=(2, 4))
    assert counts.stills == StillCount(3, 0, {})
    assert counts.video_keys == (2, 4)


@pytest.mark.asyncio
async def test_videos_with_no_still_to_send_leave_the_selection_with_none(
    counted: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(_session: Any, _videos: Sequence[int]) -> StillCount:
        return StillCount(0, 0, {})

    monkeypatch.setattr(send, 'count_stills', none)
    counts = await send.count_send(LIBRARY, None, (), include_items=False, video_keys=(2,))
    assert (counts.video_keys, counts.stills.stills) == ((), 0)


@pytest.mark.asyncio
async def test_the_answer_names_the_stills_and_their_classes_and_a_videos_only_send_starts_its_job(
    counted: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def target(_slug: str) -> Any:
        return SimpleNamespace(id=uuid.UUID(int=9))

    async def resolved(_project: uuid.UUID, _selection: Any) -> send.PhotosToSend:
        return send.PhotosToSend((), video_keys=(2, 4))

    started: list[send.SendCounts] = []

    async def start(_p: uuid.UUID, _r: Any, _resolved: Any, counts: send.SendCounts) -> str:
        started.append(counts)
        return 'job-1'

    monkeypatch.setattr(send, 'require_existing_target', target)
    monkeypatch.setattr(send, 'resolve_photos_to_send', resolved)
    monkeypatch.setattr(send, '_start_send', start)
    request = SendToProjectRequest(
        selection=LibrarySelection(image_ids=['x']),
        target=ExistingProjectTarget(slug='cars'),
        dry_run=False,
    )

    answer = await send.send_to_project(LIBRARY, request)

    assert (answer.n_photos, answer.n_video_stills, answer.n_still_boxes) == (0, 3, 5)
    assert {c.class_name: c.count for c in answer.classes} == {'car': 4, 'person': 1}
    assert answer.job_id == 'job-1'
    assert started[0].video_keys == (2, 4)


@pytest.mark.asyncio
async def test_a_send_of_nothing_to_copy_starts_no_job(
    counted: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def target(_slug: str) -> Any:
        return SimpleNamespace(id=uuid.UUID(int=9))

    async def resolved(_project: uuid.UUID, _selection: Any) -> send.PhotosToSend:
        return send.PhotosToSend(())

    async def start(*_a: Any) -> str:
        raise AssertionError('no job for an empty send')

    monkeypatch.setattr(send, 'require_existing_target', target)
    monkeypatch.setattr(send, 'resolve_photos_to_send', resolved)
    monkeypatch.setattr(send, '_start_send', start)
    request = SendToProjectRequest(
        selection=LibrarySelection(image_ids=['x']),
        target=ExistingProjectTarget(slug='cars'),
        dry_run=False,
    )
    answer = await send.send_to_project(LIBRARY, request)
    assert (answer.job_id, answer.n_video_stills) == (None, 0)


@pytest.mark.asyncio
async def test_the_job_runs_the_still_phase_after_the_photos_and_reports_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = SimpleNamespace(slug='lib')
    target = SimpleNamespace(slug='cars')
    order: list[str] = []

    async def lookup(slug: str) -> Any:
        return library if slug == 'lib' else target

    async def run_combine(*_a: Any, **_k: Any) -> dict[str, Any]:
        order.append('photos')
        return {'report': {'images_copied': 4, 'items_copied': 6, job.LEFT_OUT_BY_RULES: 1}}

    async def stills(
        _ctx: Any, *, library: Any, target: Any, send: SendSelection, carry: Any
    ) -> StillCounts:
        order.append('stills')
        assert (library.slug, target.slug, send.video_keys) == ('lib', 'cars', (2, 4))
        assert carry == {
            'combined': {'images_copied': 4, 'items_copied': 6, job.LEFT_OUT_BY_RULES: 1}
        }
        return StillCounts(stills=3, items=5, failed=1, left_out={4})

    async def location(_target: Any) -> str:
        return 'keep'

    monkeypatch.setattr(job, '_lookup', lookup)
    monkeypatch.setattr(job, '_target_when_active', lambda _ctx, _slug: lookup('cars'))
    monkeypatch.setattr(job, 'run_combine', run_combine)
    monkeypatch.setattr(job, 'send_stills', stills)
    monkeypatch.setattr(job, '_location_policy_of', location)
    monkeypatch.setattr(
        job,
        'load_plan',
        lambda *_a: SimpleNamespace(mapping=SimpleNamespace(target_classes=['car'])),
    )
    ctx = FakeJobContext(
        {
            'send': SendSelection(
                (1,), include_items=True, existing_target=True, video_keys=(2, 4)
            ).to_params(),
            'target_slug': 'cars',
            'document': {},
        },
        project_slug='lib',
    )

    result = await job.run_send_job(ctx)

    assert order == ['photos', 'stills']
    assert isinstance(result, JobResult)
    assert result.with_errors  # one still was not copied
    assert result.result == {
        'n_photos_copied': 4,
        'n_photos_failed': 0,
        'n_items_copied': 6,
        'n_classes_copied': 1,
        'n_left_out_by_rules': 2,  # one photo the page step left out, one video the still phase did
        'n_video_stills_copied': 3,
        'n_still_items_copied': 5,
        'n_video_stills_failed': 1,
    }


def _job_world(monkeypatch: pytest.MonkeyPatch, order: list[str], stills: Any) -> None:
    library, target = SimpleNamespace(slug='lib'), SimpleNamespace(slug='cars')

    async def lookup(slug: str) -> Any:
        return library if slug == 'lib' else target

    async def run_combine(*_a: Any, **_k: Any) -> dict[str, Any]:
        order.append('photos')
        return {'report': {'images_copied': 4}}

    async def location(_target: Any) -> str:
        return 'keep'

    monkeypatch.setattr(job, '_lookup', lookup)
    monkeypatch.setattr(job, '_target_when_active', lambda _ctx, _slug: lookup('cars'))
    monkeypatch.setattr(job, 'run_combine', run_combine)
    monkeypatch.setattr(job, 'send_stills', stills)
    monkeypatch.setattr(job, '_location_policy_of', location)
    monkeypatch.setattr(
        job,
        'load_plan',
        lambda *_a: SimpleNamespace(mapping=SimpleNamespace(target_classes=[])),
    )


def _params() -> dict[str, Any]:
    return {
        'send': SendSelection(
            (1,), include_items=True, existing_target=True, video_keys=(2,)
        ).to_params(),
        'target_slug': 'cars',
        'document': {},
    }


@pytest.mark.asyncio
async def test_a_job_resumed_in_its_still_phase_does_not_copy_the_photos_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def stills(_ctx: Any, **_k: Any) -> StillCounts:
        order.append('stills')
        return StillCounts(stills=1)

    _job_world(monkeypatch, order, stills)
    ctx = FakeJobContext(
        _params(),
        project_slug='lib',
        resume_from={'combined': {'images_copied': 7}, 'stills': {'after': [2, 1.0]}},
    )

    result = await job.run_send_job(ctx)

    assert order == ['stills']
    assert isinstance(result, dict)
    assert (result['n_photos_copied'], result['n_video_stills_copied']) == (7, 1)


@pytest.mark.asyncio
async def test_a_job_that_loses_its_lease_in_the_still_phase_ends_without_a_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def stills(_ctx: Any, **_k: Any) -> StillCounts:
        raise LeaseLostError('job')

    _job_world(monkeypatch, [], stills)

    assert await job.run_send_job(FakeJobContext(_params(), project_slug='lib')) is None


def test_a_prompt_hit_of_a_still_becomes_an_item_with_its_class_its_set_as_finder_and_its_mask() -> (
    None
):
    """Plan 13 section 4.10 (card VC8): the send takes ``open_vocab`` boxes as it takes the objects' and the
    people's, so a SAM 3 hit on a video's still is labeled in the target project like a photo's."""
    from src.db.repos.video_still_reads import SENT_SOURCES, StillBoxRow, StillRow
    from src.services.library.video import send_stills

    assert 'open_vocab' in SENT_SOURCES
    box = StillBoxRow(
        'open_vocab', 0, None, 'Forklift', 9, 'warehouse', '3',
        (0.1, 0.2, 0.5, 0.6), 0.8, None, (0.1, 0.2, 0.5, 0.2, 0.5, 0.6),
    )  # fmt: skip
    row = StillRow(100, 7, uuid.UUID(int=1), 4.0, 'k', 'ab' * 32, (box,))
    (item,) = send_stills._items(row, {'forklift': (5, 'Forklift')}, 1000, 500)
    assert (item.class_name, item.class_id) == ('Forklift', 5)
    assert (item.box_detector, item.box_detector_version) == ('warehouse', '3')
    assert item.extra_fields['mask_polygon'] == [[0.1, 0.2], [0.5, 0.2], [0.5, 0.6]]
    assert item.bbox_pixel == (100.0, 100.0, 500.0, 300.0)

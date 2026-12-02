"""A library's encoder switch: three builds start side by side, and the three spaces flip together
only when every build is complete.

The registry, the job service and the run rows are stand-ins (the real index and flip run in
``test_switch_db.py``); what is proved here is the order and the conditions of the switch.
"""

from __future__ import annotations

import dataclasses
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target
from src.services.embedding_spaces import flip, start, switch
from src.services.embedding_spaces.reindex import ReindexMode
from tests.embedding_spaces._switch_world import (
    KEY_CLIP,
    KEY_PE_CROP,
    KEY_PE_FRAME,
    PROJECT,
    TARGETS,
    pe_primaries as _pe_primaries,
    run as _run,
    snapshot as _snapshot,
    space as _space,
)


if TYPE_CHECKING:
    from src.db.repos import embedding_spaces as repo


@pytest.fixture(autouse=True)
def _mobileclip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')


class _Registry:
    """The snapshot the switch reads, and every call it makes to start jobs and flip spaces."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, snap: switch.Snapshot) -> None:
        self.snap = snap
        self.after_loss = snap
        self.missing: set[Target] = set()
        self.registered: list[dict[str, Any]] = []
        self.rebuilt: list[dict[str, Any]] = []
        self.flipped: list[list[tuple[Target, str]]] = []
        self.retire_previous: list[bool] = []
        self.revived: list[tuple[Target, str]] = []
        self.cleared: list[tuple[Target, str]] = []
        self.retired: list[tuple[Target, str]] = []
        self.dependents: list[Target] = []
        self.flip_error: EmbeddingSpaceError | None = None

        async def read(_session: Any, _project: Any) -> switch.Snapshot:
            return self.after_loss if self.lost else self.snap

        async def register_and_build(*_a: Any, **kw: Any) -> start.Started:
            self.registered.append(kw)
            return start.Started(_space(kw['target'], KEY_CLIP), uuid.uuid4(), uuid.uuid4(), 1)

        async def build_again(*_a: Any, **kw: Any) -> start.Started:
            self.rebuilt.append(kw)
            return start.Started(_space(kw['target'], KEY_CLIP), uuid.uuid4(), uuid.uuid4(), 1)

        async def promote_all(
            _s: Any, _p: Any, keys: Any, *, force: bool = False, retire_previous: bool = False
        ) -> list[flip.FlipResult]:
            assert force is True
            if self.flip_error is not None:
                self.lost = True
                raise self.flip_error
            self.flipped.append(list(keys))
            self.retire_previous.append(retire_previous)
            old = {s.target: s for s in self.snap.spaces if s.role is Role.PRIMARY}
            return [
                flip.FlipResult(
                    _space(t, k),
                    dataclasses.replace(old[t], status=Status.RETIRING) if t in old else None,
                    7,
                )
                for t, k in keys
            ]

        async def revive_space(_s: Any, _p: Any, *, target: Target, key: str, **_k: Any) -> Any:
            self.revived.append((target, key))

        async def queue_clear(_s: Any, _p: Any, row: repo.SpaceRow, **_k: Any) -> Any:
            self.cleared.append((row.target, row.space_key))

        async def retire_and_clear(_s: Any, _p: Any, *, target: Target, key: str, **_k: Any) -> Any:
            self.retired.append((target, key))

        async def queue_dependents(_s: Any, _p: Any, primary: Any, **_k: Any) -> list[str]:
            self.dependents.append(primary.target)
            return []

        async def has_missing(_s: Any, _p: Any, space: Any) -> bool:
            return space.target in self.missing

        async def list_spaces(_s: Any, _p: Any, **_k: Any) -> list[Any]:
            return self.snap.spaces

        class _Session:
            async def __aenter__(self) -> Any:
                return object()

            async def __aexit__(self, *_a: Any) -> None:
                return None

        @asynccontextmanager
        async def project_tx(*_a: Any, **_k: Any) -> Any:
            yield

        self.lost = False
        monkeypatch.setattr(switch, 'read', read)
        monkeypatch.setattr(switch.start, 'register_and_build', register_and_build)
        monkeypatch.setattr(switch.start, 'build_again', build_again)
        monkeypatch.setattr(switch.start, 'queue_clear', queue_clear)
        monkeypatch.setattr(switch.start, 'retire_and_clear', retire_and_clear)
        monkeypatch.setattr(switch.spaces, 'revive_space', revive_space)
        monkeypatch.setattr(switch.flip, 'promote_all', promote_all)
        monkeypatch.setattr(switch, 'queue_dependents', queue_dependents)
        monkeypatch.setattr(switch, 'has_missing', has_missing)
        monkeypatch.setattr(switch.repo, 'list_spaces', list_spaces)
        monkeypatch.setattr(switch, 'project_tx', project_tx)
        monkeypatch.setattr(switch, 'async_session_factory', lambda: _Session)


def _ready_candidates(**run: Any) -> tuple[list[repo.SpaceRow], dict[Target, dict[str, Any]]]:
    spaces = [*_pe_primaries(), *(_space(t, KEY_CLIP) for t in TARGETS)]
    return spaces, {t: _run(**run) for t in TARGETS}


async def _start(idempotency_key: str | None = None) -> list[start.Started]:
    return await switch.start_switch(object(), PROJECT, idempotency_key=idempotency_key)  # type: ignore[arg-type]


# --- the three builds start side by side -----------------------------------------------------


@pytest.mark.asyncio
async def test_three_builds_start_with_one_key_each_and_the_switch_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = _Registry(monkeypatch, _snapshot(_pe_primaries()))
    started = await _start('re-embed-2026-11-26')
    assert len(started) == len(TARGETS) == 4, 'frame, item, box and video frame'
    assert {kw['target'] for kw in reg.registered} == set(TARGETS)
    assert {kw['idempotency_key'] for kw in reg.registered} == {
        f're-embed-2026-11-26:{t.value}' for t in TARGETS
    }
    assert all(kw['switch'] is True for kw in reg.registered)
    assert {(kw['model_key'], kw['version']) for kw in reg.registered} == {('mobileclip2_s2', 2)}


@pytest.mark.asyncio
async def test_a_repeat_with_the_same_key_sends_the_same_key_per_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job service answers a repeated key with the first job; the switch must send the same
    per-target keys each time for that to hold."""
    reg = _Registry(monkeypatch, _snapshot(_pe_primaries()))
    await _start('re-embed-2026-11-26')
    await _start('re-embed-2026-11-26')
    keys = [(kw['target'], kw['idempotency_key']) for kw in reg.registered]
    assert keys[: len(TARGETS)] == keys[len(TARGETS) :]


@pytest.mark.asyncio
async def test_each_build_of_one_space_key_has_a_scope_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MobileCLIP's frame, item and box spaces share one key; the job kind is exclusive per scope,
    so the scope must name the target as well or the second start answers 409 ``job_busy``."""
    seen: list[dict[str, Any]] = []

    async def start_job(_s: Any, _kind: str, _p: Any, **kw: Any) -> Any:
        seen.append(kw)
        return type('R', (), {'job': type('J', (), {'id': uuid.uuid4()})(), 'created': True})()

    async def create_run(*_a: Any, **_k: Any) -> uuid.UUID:
        return uuid.uuid4()

    monkeypatch.setattr(start, 'start_job', start_job)
    monkeypatch.setattr(start.reindex_runs, 'create_run', create_run)
    for target in TARGETS:
        await start._start(
            object(),  # type: ignore[arg-type]
            PROJECT,
            _space(target, KEY_CLIP),
            ReindexMode.BUILD,
            batch_size=64,
            estimate=None,
            idempotency_key=None,
            requested_by='t',
            switch=True,
        )
    scopes = [kw['scope'] for kw in seen]
    assert len(set(scopes)) == len(TARGETS)
    assert scopes == [f'{t.value}:{KEY_CLIP}' for t in TARGETS]
    assert all(kw['params']['switch'] is True for kw in seen)


@pytest.mark.asyncio
async def test_builds_that_are_running_are_not_started_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces = [*_pe_primaries(), *(_space(t, KEY_CLIP, status=Status.BUILDING) for t in TARGETS)]
    runs = {t: _run(status='running', total=10, done=3, finished=False) for t in TARGETS}
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await _start() == []
    assert (reg.registered, reg.rebuilt, reg.flipped) == ([], [], [])


@pytest.mark.asyncio
async def test_a_failed_build_starts_again_and_a_short_ready_space_runs_a_backfill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces = [
        *_pe_primaries(),
        _space(Target.FRAME, KEY_CLIP, status=Status.FAILED),
        _space(Target.ITEM, KEY_CLIP),
        _space(Target.BOX, KEY_CLIP),
    ]
    runs = {
        Target.FRAME: _run(status='failed', done=0),
        Target.ITEM: _run(total=10, done=9, failed=1, status='completed_with_errors'),
        Target.BOX: _run(),
    }
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    await _start()
    modes = {kw['target']: kw['mode'] for kw in reg.rebuilt}
    assert modes == {Target.FRAME: ReindexMode.BUILD, Target.ITEM: ReindexMode.BACKFILL}
    assert reg.flipped == []


@pytest.mark.asyncio
async def test_a_library_already_on_the_install_encoder_has_nothing_to_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primaries = [_space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS]
    reg = _Registry(monkeypatch, _snapshot(primaries))
    assert await _start() == []
    assert (reg.registered, reg.rebuilt, reg.flipped) == ([], [], [])


# --- a retired space is built again, never reused ---------------------------------------------


@pytest.mark.asyncio
async def test_a_retired_wanted_space_is_revived_and_built_from_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PE -> MobileCLIP -> PE: the PE spaces were retired by the first flip; the switch back
    revives each (same row) and builds it with a full ``build``, never a ``backfill``."""
    spaces = [
        *(_space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS),
        *(_space(t, KEY_PE_CROP, role=Role.OPTIONAL, status=Status.RETIRED) for t in TARGETS),
    ]
    reg = _Registry(monkeypatch, _snapshot(spaces))
    reg.snap = dataclasses.replace(
        reg.snap, wanted=[dataclasses.replace(w, space_key=KEY_PE_CROP) for w in reg.snap.wanted]
    )
    await _start()
    assert sorted(t.value for t, _k in reg.revived) == sorted(t.value for t in TARGETS)
    assert {kw['mode'] for kw in reg.rebuilt} == {ReindexMode.BUILD}
    assert all(kw['switch'] is True for kw in reg.rebuilt)
    assert reg.flipped == []


@pytest.mark.asyncio
async def test_a_retiring_wanted_space_is_refused_until_cleared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces = [*_pe_primaries(), _space(Target.FRAME, KEY_CLIP, status=Status.RETIRING)]
    reg = _Registry(monkeypatch, _snapshot(spaces))
    with pytest.raises(EmbeddingSpaceError) as err:
        await _start()
    assert err.value.code == 'embedding_space_state'
    assert 'still being cleared' in err.value.detail
    assert reg.cleared == [(Target.FRAME, KEY_CLIP)], 'the clear is queued again, not forgotten'
    assert reg.revived == []


@pytest.mark.asyncio
async def test_an_optional_ready_wanted_space_is_retired_not_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A former primary that was demoted by hand holds stale vectors: it is retired and cleared,
    and the next POST revives it."""
    spaces = [*_pe_primaries(), _space(Target.FRAME, KEY_CLIP, role=Role.OPTIONAL)]
    reg = _Registry(monkeypatch, _snapshot(spaces, {Target.FRAME: _run()}))
    with pytest.raises(EmbeddingSpaceError) as err:
        await _start()
    assert err.value.code == 'embedding_space_state'
    assert reg.retired == [(Target.FRAME, KEY_CLIP)]
    assert reg.rebuilt == []


@pytest.mark.asyncio
async def test_a_capacity_refusal_on_the_first_post_does_not_block_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``register_and_build`` retires the new pending space when the room check refuses (here: the
    counts could not be read). That must not be for good: the next POST revives it."""
    retired: list[str] = []

    async def register_space(*_a: Any, **kw: Any) -> Any:
        return _space(kw['target'], KEY_CLIP, status=Status.PENDING)

    async def require_room(*_a: Any, **_k: Any) -> int:
        raise EmbeddingSpaceError('embedding_capacity_unknown', 'the counts cannot be read')

    async def retire_space(*_a: Any, key: str, **_k: Any) -> Any:
        retired.append(key)

    monkeypatch.setattr(start.spaces, 'register_space', register_space)
    monkeypatch.setattr(start.spaces, 'retire_space', retire_space)
    monkeypatch.setattr(start, 'require_room', require_room)
    with pytest.raises(EmbeddingSpaceError) as err:
        await start.register_and_build(
            object(),  # type: ignore[arg-type]
            PROJECT,
            object(),  # type: ignore[arg-type]
            model_key='mobileclip2_s2',
            version=2,
            target=Target.FRAME,
            dim=None,
            idempotency_key=None,
            requested_by='t',
            switch=True,
        )
    assert err.value.code == 'embedding_capacity_unknown'
    assert retired == [KEY_CLIP]

    # the retired candidate is what the next POST finds
    spaces = [*_pe_primaries(), _space(Target.FRAME, KEY_CLIP, status=Status.RETIRED)]
    reg = _Registry(monkeypatch, _snapshot(spaces))
    await _start()
    assert reg.revived == [(Target.FRAME, KEY_CLIP)]
    assert {kw['target']: kw['mode'] for kw in reg.rebuilt} == {Target.FRAME: ReindexMode.BUILD}


@pytest.mark.asyncio
async def test_a_leftover_retiring_space_gets_its_clear_on_the_next_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primaries = [_space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS]
    leftover = _space(Target.ITEM, KEY_PE_CROP, role=Role.OPTIONAL, status=Status.RETIRING)
    reg = _Registry(monkeypatch, _snapshot([*primaries, leftover]))
    assert await _start() == []
    assert reg.cleared == [(Target.ITEM, KEY_PE_CROP)]


@pytest.mark.asyncio
async def test_a_clear_that_already_runs_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.core.exceptions import RequestRejectedError

    primaries = [_space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS]
    leftover = _space(Target.ITEM, KEY_PE_CROP, role=Role.OPTIONAL, status=Status.RETIRING)
    _Registry(monkeypatch, _snapshot([*primaries, leftover]))

    async def busy(*_a: Any, **_k: Any) -> Any:
        raise RequestRejectedError(409, {'error': 'job_busy', 'message': 'a clear runs'})

    monkeypatch.setattr(switch.start, 'queue_clear', busy)
    assert await _start() == []


# --- the flip waits for the third build, and for complete runs -------------------------------


@pytest.mark.asyncio
async def test_the_flip_waits_for_the_third_build(monkeypatch: pytest.MonkeyPatch) -> None:
    spaces, runs = _ready_candidates()
    spaces[-1] = dataclasses.replace(spaces[-1], status=Status.BUILDING)
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.promote_when_built(PROJECT) is False
    assert reg.flipped == [], 'promoted after 2 of 3'


@pytest.mark.asyncio
async def test_a_run_with_one_failed_photo_blocks_the_promote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces, runs = _ready_candidates()
    runs[Target.FRAME] = _run(total=10, done=9, failed=1, status='completed_with_errors')
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.promote_when_built(PROJECT) is False
    assert reg.flipped == []
    assert reg.cleared == []


@pytest.mark.asyncio
@pytest.mark.parametrize('run', [None, _run(total=10, done=7)])
async def test_a_run_that_did_not_visit_every_subject_blocks_the_promote(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any] | None
) -> None:
    spaces, runs = _ready_candidates()
    if run is None:
        del runs[Target.ITEM]
    else:
        runs[Target.ITEM] = run
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.promote_when_built(PROJECT) is False
    assert reg.flipped == []


@pytest.mark.asyncio
async def test_a_run_whose_counts_are_complete_but_whose_job_has_not_finished_blocks_the_promote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backfill on a ready space records its counts before the verify step; promoting in that
    window would flip a space the job may still mark failed."""
    spaces, runs = _ready_candidates()
    runs[Target.BOX] = _run(finished=False, status='running')
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.promote_when_built(PROJECT) is False
    assert reg.flipped == []


@pytest.mark.asyncio
async def test_complete_counts_with_a_subject_that_has_no_vector_block_the_promote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A box that moved while it was read is skipped and gets no vector, so ``skipped`` is not
    proof of one: the promote asks the table for a subject with no vector."""
    spaces, runs = _ready_candidates(total=10, done=9, skipped=1)
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    reg.missing = {Target.BOX}
    assert await switch.promote_when_built(PROJECT) is False
    assert reg.flipped == []
    assert reg.cleared == []


@pytest.mark.asyncio
async def test_a_ready_space_with_a_hole_runs_a_backfill_instead_of_promoting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces, runs = _ready_candidates(total=10, done=9, skipped=1)
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    reg.missing = {Target.BOX}
    await _start()
    assert {kw['target']: kw['mode'] for kw in reg.rebuilt} == {Target.BOX: ReindexMode.BACKFILL}
    assert reg.flipped == []


@pytest.mark.asyncio
async def test_every_complete_build_flips_together_once_and_retires_the_old_spaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces, runs = _ready_candidates(total=10, done=8, skipped=2)
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.promote_when_built(PROJECT) is True
    assert reg.flipped == [[(t, KEY_CLIP) for t in TARGETS]]
    assert reg.retire_previous == [True], 'the old primaries retire inside the flip'
    assert sorted(reg.cleared) == sorted(
        [
            (Target.FRAME, KEY_PE_FRAME),
            (Target.VIDEO_FRAME, KEY_PE_FRAME),
            (Target.ITEM, KEY_PE_CROP),
            (Target.BOX, KEY_PE_CROP),
        ]
    )


@pytest.mark.asyncio
async def test_a_win_queues_what_reads_the_new_primary_once_per_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stacks and clusters of the old encoder's vectors are rebuilt on the new ones, as the promote
    route does; otherwise the first incremental rescore mixes the two encoders."""
    spaces, runs = _ready_candidates()
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.promote_when_built(PROJECT) is True
    assert sorted(t.value for t in reg.dependents) == sorted(t.value for t in TARGETS)


@pytest.mark.asyncio
async def test_a_lost_race_queues_neither_clears_nor_dependents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces, runs = _ready_candidates()
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    reg.flip_error = EmbeddingSpaceError('embedding_space_already_primary', 'x')
    reg.after_loss = _snapshot([_space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS])
    assert await switch.promote_when_built(PROJECT) is False
    assert reg.cleared == []
    assert reg.dependents == []


@pytest.mark.asyncio
async def test_a_fence_lost_while_the_library_is_still_not_switched_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody else won: the library is still on the old encoder, so the refusal is a fault the
    caller must see, not a race."""
    spaces, runs = _ready_candidates()
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    reg.flip_error = EmbeddingSpaceError('embedding_space_already_primary', 'x')
    with pytest.raises(EmbeddingSpaceError):
        await switch.promote_when_built(PROJECT)


@pytest.mark.asyncio
async def test_another_refusal_of_the_flip_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces, runs = _ready_candidates()
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    reg.flip_error = EmbeddingSpaceError('embedding_space_not_ready', 'x')
    with pytest.raises(EmbeddingSpaceError):
        await switch.promote_when_built(PROJECT)


@pytest.mark.asyncio
async def test_a_second_finisher_finds_the_spaces_primary_and_does_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primaries = [_space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS]
    reg = _Registry(monkeypatch, _snapshot(primaries))
    assert await switch.promote_when_built(PROJECT) is False
    assert reg.flipped == []
    assert reg.cleared == []


@pytest.mark.asyncio
async def test_start_promotes_directly_when_all_three_are_built_and_no_flip_happened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An earlier flip failed: the next ``POST re_embed`` finishes it without a new build."""
    spaces, runs = _ready_candidates()
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await _start() == []
    assert reg.flipped == [[(t, KEY_CLIP) for t in TARGETS]]


@pytest.mark.asyncio
async def test_a_half_switched_library_flips_only_the_targets_still_on_the_old_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A target promoted by hand is already primary: flipping it again raises 'already primary',
    which would be taken for a lost race and leave the other two on the old encoder for good."""
    primaries = {s.target: s for s in _pe_primaries()}
    by_hand = _space(Target.FRAME, KEY_CLIP, role=Role.PRIMARY)
    old_frame = dataclasses.replace(primaries[Target.FRAME], role=Role.OPTIONAL)
    spaces = [
        by_hand,
        old_frame,
        *(primaries[t] for t in (Target.ITEM, Target.BOX, Target.VIDEO_FRAME)),
        *(_space(t, KEY_CLIP) for t in (Target.ITEM, Target.BOX, Target.VIDEO_FRAME)),
    ]
    runs = {t: _run() for t in (Target.ITEM, Target.BOX, Target.VIDEO_FRAME)}
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.promote_when_built(PROJECT) is True
    assert reg.flipped == [[(t, KEY_CLIP) for t in TARGETS if t is not Target.FRAME]]


@pytest.mark.parametrize(
    ('run', 'complete'),
    [
        (None, False),
        (_run(total=0, done=0), True),
        (_run(total=None, done=0), False),
        (_run(total=10, done=8, skipped=2), True),
        (_run(total=10, done=9, skipped=0), False),
        (_run(total=10, done=9, failed=1), False),
        (_run(total=10, done=10, finished=False), False),
    ],
)
def test_a_run_is_complete_when_it_finished_after_visiting_every_subject_and_failed_none(
    run: dict[str, Any] | None, complete: bool
) -> None:
    assert switch.run_is_complete(run) is complete


# --- the video-frame space moves with the others ----------------------------------------------


def test_the_switch_covers_the_video_frame_space_with_the_frame_encoder() -> None:
    assert Target.VIDEO_FRAME in switch.TARGETS


@pytest.mark.asyncio
async def test_the_video_frame_space_of_the_install_encoder_is_built_with_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = _Registry(monkeypatch, _snapshot(_pe_primaries()))

    await _start('re-embed-2026-12-01')

    video = [kw for kw in reg.registered if kw['target'] is Target.VIDEO_FRAME]
    assert [(kw['model_key'], kw['version'], kw['switch']) for kw in video] == [
        ('mobileclip2_s2', 2, True)
    ]


@pytest.mark.asyncio
async def test_a_video_frame_build_has_no_subjects_in_the_record() -> None:
    from src.db.repos import reindex_reads

    class _NoSession:
        async def execute(self, *_a: object, **_k: object) -> object:
            raise AssertionError('a video-frame build reads nothing from the record')

    session: Any = _NoSession()
    project = uuid.uuid4()
    assert await reindex_reads.count_subjects(session, project, Target.VIDEO_FRAME) == 0
    assert (
        await reindex_reads.page_docs(
            session, project, Target.VIDEO_FRAME, 't', after=0, limit=10, missing_only=True
        )
        == []
    )
    assert await reindex_reads.docs_by_keys(session, project, Target.VIDEO_FRAME, [1]) == []
    assert await reindex_reads.current_revisions(session, project, Target.VIDEO_FRAME, [1]) == {}


class PastTheGuardError(Exception):
    """Raised by the stand-in transaction: the call got past the refusals of the target."""


@pytest.mark.asyncio
async def test_only_the_switch_may_register_a_video_frame_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.embedding_spaces import spaces

    def past_the_guard(*_a: Any, **_k: Any) -> Any:
        raise PastTheGuardError

    monkeypatch.setattr(spaces, 'deployment_tx', past_the_guard)
    asked: dict[str, Any] = {
        'model_key': 'x', 'version': 1, 'target': Target.VIDEO_FRAME, 'created_by': 't',
    }  # fmt: skip
    with pytest.raises(EmbeddingSpaceError) as refused:
        await spaces.register_space(None, uuid.uuid4(), **asked)  # type: ignore[arg-type]
    assert refused.value.code == 'embedding_space_target_fixed'

    with pytest.raises(PastTheGuardError):
        await spaces.register_space(None, uuid.uuid4(), switch=True, **asked)  # type: ignore[arg-type]

"""A library's encoder switch: three builds start side by side, and the three spaces flip together
only when every build is complete.

The registry, the job service and the run rows are stand-ins (the real index and flip run in
``test_switch_db.py``); what is proved here is the order and the conditions of the switch.
"""

from __future__ import annotations

import dataclasses
import uuid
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
        self.registered: list[dict[str, Any]] = []
        self.rebuilt: list[dict[str, Any]] = []
        self.flipped: list[list[tuple[Target, str]]] = []
        self.retired: list[tuple[Target, str]] = []
        self.flip_error: EmbeddingSpaceError | None = None

        async def read(_session: Any, _project: Any) -> switch.Snapshot:
            return self.snap

        async def register_and_build(*_a: Any, **kw: Any) -> start.Started:
            self.registered.append(kw)
            return start.Started(_space(kw['target'], KEY_CLIP), uuid.uuid4(), uuid.uuid4(), 1)

        async def build_again(*_a: Any, **kw: Any) -> start.Started:
            self.rebuilt.append(kw)
            return start.Started(_space(kw['target'], KEY_CLIP), uuid.uuid4(), uuid.uuid4(), 1)

        async def promote_all(
            _s: Any, _p: Any, keys: Any, *, force: bool = False
        ) -> list[flip.FlipResult]:
            assert force is True
            if self.flip_error is not None:
                raise self.flip_error
            self.flipped.append(list(keys))
            old = {s.target: s for s in self.snap.spaces if s.role is Role.PRIMARY}
            return [flip.FlipResult(_space(t, k), old.get(t), 7) for t, k in keys]

        async def retire_and_clear(_s: Any, _p: Any, *, target: Target, key: str, **_k: Any) -> Any:
            self.retired.append((target, key))

        class _Session:
            async def __aenter__(self) -> Any:
                return object()

            async def __aexit__(self, *_a: Any) -> None:
                return None

        monkeypatch.setattr(switch, 'read', read)
        monkeypatch.setattr(switch.start, 'register_and_build', register_and_build)
        monkeypatch.setattr(switch.start, 'build_again', build_again)
        monkeypatch.setattr(switch.start, 'retire_and_clear', retire_and_clear)
        monkeypatch.setattr(switch.flip, 'promote_all', promote_all)
        monkeypatch.setattr(switch, 'async_session_factory', lambda: _Session)


def _ready_candidates(**run: Any) -> tuple[list[repo.SpaceRow], dict[Target, dict[str, Any]]]:
    spaces = [*_pe_primaries(), *(_space(t, KEY_CLIP) for t in TARGETS)]
    return spaces, {t: _run(**run) for t in TARGETS}


# --- the three builds start side by side -----------------------------------------------------


@pytest.mark.asyncio
async def test_three_builds_start_with_one_key_each_and_the_switch_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = _Registry(monkeypatch, _snapshot(_pe_primaries()))
    started = await switch.start_switch(object(), PROJECT, idempotency_key='re-embed-2026-11-26')  # type: ignore[arg-type]
    assert len(started) == 3
    assert {kw['target'] for kw in reg.registered} == set(TARGETS)
    assert {kw['idempotency_key'] for kw in reg.registered} == {
        f're-embed-2026-11-26:{t.value}' for t in TARGETS
    }
    assert all(kw['switch'] is True for kw in reg.registered)
    assert {(kw['model_key'], kw['version']) for kw in reg.registered} == {('mobileclip2_s2', 2)}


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
    assert len(set(scopes)) == 3
    assert scopes == [f'{t.value}:{KEY_CLIP}' for t in TARGETS]
    assert all(kw['params']['switch'] is True for kw in seen)


@pytest.mark.asyncio
async def test_builds_that_are_running_are_not_started_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces = [*_pe_primaries(), *(_space(t, KEY_CLIP, status=Status.BUILDING) for t in TARGETS)]
    runs = {t: _run(status='running', total=10, done=3) for t in TARGETS}
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.start_switch(object(), PROJECT, idempotency_key=None) == []  # type: ignore[arg-type]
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
    await switch.start_switch(object(), PROJECT, idempotency_key=None)  # type: ignore[arg-type]
    modes = {kw['target']: kw['mode'] for kw in reg.rebuilt}
    assert modes == {Target.FRAME: ReindexMode.BUILD, Target.ITEM: ReindexMode.BACKFILL}
    assert reg.flipped == []


@pytest.mark.asyncio
async def test_a_wanted_space_that_was_retired_cannot_be_built_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces = [*_pe_primaries(), _space(Target.FRAME, KEY_CLIP, status=Status.RETIRED)]
    _Registry(monkeypatch, _snapshot(spaces))
    with pytest.raises(EmbeddingSpaceError) as err:
        await switch.start_switch(object(), PROJECT, idempotency_key=None)  # type: ignore[arg-type]
    assert err.value.code == 'embedding_space_state'
    assert 'retired' in err.value.detail


@pytest.mark.asyncio
async def test_a_library_already_on_the_install_encoder_has_nothing_to_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primaries = [_space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS]
    reg = _Registry(monkeypatch, _snapshot(primaries))
    assert await switch.start_switch(object(), PROJECT, idempotency_key=None) == []  # type: ignore[arg-type]
    assert (reg.registered, reg.rebuilt, reg.flipped) == ([], [], [])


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
    assert reg.retired == []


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
async def test_three_complete_builds_flip_together_once_and_retire_the_old_three(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces, runs = _ready_candidates(total=10, done=8, skipped=2)
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.promote_when_built(PROJECT) is True
    assert reg.flipped == [[(t, KEY_CLIP) for t in TARGETS]]
    assert reg.retired == [
        (Target.FRAME, KEY_PE_FRAME),
        (Target.ITEM, KEY_PE_CROP),
        (Target.BOX, KEY_PE_CROP),
    ]


@pytest.mark.asyncio
async def test_a_finisher_that_loses_the_fence_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spaces, runs = _ready_candidates()
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    reg.flip_error = EmbeddingSpaceError('embedding_space_already_primary', 'x')
    assert await switch.promote_when_built(PROJECT) is False
    assert reg.retired == []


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
    assert reg.retired == []


@pytest.mark.asyncio
async def test_start_promotes_directly_when_all_three_are_built_and_no_flip_happened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An earlier flip failed: the next ``POST re_embed`` finishes it without a new build."""
    spaces, runs = _ready_candidates()
    reg = _Registry(monkeypatch, _snapshot(spaces, runs))
    assert await switch.start_switch(object(), PROJECT, idempotency_key=None) == []  # type: ignore[arg-type]
    assert reg.flipped == [[(t, KEY_CLIP) for t in TARGETS]]


@pytest.mark.parametrize(
    ('run', 'complete'),
    [
        (None, False),
        (_run(total=0, done=0), True),
        (_run(total=None, done=0), False),
        (_run(total=10, done=8, skipped=2), True),
        (_run(total=10, done=9, skipped=0), False),
        (_run(total=10, done=9, failed=1), False),
    ],
)
def test_a_run_is_complete_when_it_visited_every_subject_and_failed_none(
    run: dict[str, Any] | None, complete: bool
) -> None:
    assert switch.run_is_complete(run) is complete

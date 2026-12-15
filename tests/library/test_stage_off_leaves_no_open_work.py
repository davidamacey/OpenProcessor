"""A run whose processing choice leaves a stage out ends idle: nothing is left open for work that never runs.

Round 2 of the Immich comparison (11 Dec) ended `complete_stalled` for the presets that leave faces or
crop vectors out: a near-duplicate mark or a ledger row stayed open for ever. The oracle below is stated
once, from what each run can close, and checked against the real writers for every preset of both project
kinds and for the two single-stage cuts (faces off, crop vectors off):

* a near-duplicate mark is written only when the level's run can read what it names (the image level needs
  ``near_duplicates``; the item level needs it too, and a crop vector for an item that is new or whose group
  moved: no crop vector ever arrives while ``embed_crops`` is off);
* a ledger row of a stage left out is ``skipped``/``stage_off``, never ``pending``.

Turning the stage on later finds the photos again: the near-duplicate backfill is the full run the stage's
backfill step names (every stored frame is read), and ``analysis_skipped`` selects the ``stage_off`` rows.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.projects import ProjectKind
from src.domain import near_dup as rules
from src.domain.processing_choice import PRESET_STAGES, STAGES
from src.services.curation import processing_store
from src.services.curation.ingest_library import (
    LibraryAnalysers,
    LibraryAnswer,
    LibraryPhoto,
    library_rows,
)
from src.services.library import stack_chain
from src.services.near_duplicates import pending
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.config.projects import ProjectRecord

KINDS: tuple[ProjectKind, ...] = ('library', 'workspace')
PROJECT = uuid.uuid4()
RUN = uuid.uuid4()


def _cases() -> Iterator[tuple[str, str, frozenset[str]]]:
    """``(id, kind, stages)`` for every preset the kind has, and the two single-stage cuts of the full set."""
    for kind in KINDS:
        for preset, by_kind in PRESET_STAGES.items():
            stages = by_kind[kind]
            if stages is not None:
                yield f'{preset}-{kind}', kind, stages
        full = PRESET_STAGES['full'][kind]
        assert full is not None
        yield f'full-without-embed_crops-{kind}', kind, full - {'embed_crops', 'clustering'}
        yield f'full-without-faces-{kind}', kind, full - {'faces'}


CASES = list(_cases())
IDS = [c[0] for c in CASES]
LIBRARY_CASES = [c[1:] for c in CASES if c[1] == 'library']
LIBRARY_IDS = [c[0] for c in CASES if c[1] == 'library']


def _stored(stages: frozenset[str]) -> dict[str, Any]:
    """The stored document of a stage set (``faces`` and ``plates`` are library settings, never stored: a
    document that names either breaks the rules and reads as every stage on)."""
    return {
        'preset': 'custom',
        'stages': {s: s in stages for s in STAGES if s not in {'faces', 'plates'}},
    }


def _can_close(stages: frozenset[str], level: str, reason: str) -> bool:
    """Whether the run of ``level`` can ever settle a mark of ``reason``, from the stages alone.

    The image run reads frame vectors (``near_duplicates`` requires ``embed_frame``). The item run groups
    inside the image run's leak groups and reads crop vectors: a new item, and an item whose photo's group
    moved, has one only while ``embed_crops`` runs. A removed item, a re-embedded one and one whose boxes
    changed name a record that already has (or no longer needs) a vector."""
    if 'near_duplicates' not in stages:
        return False
    if level == 'image':
        return True
    return reason not in {'added', 'group_changed'} or 'embed_crops' in stages


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    marks: list[tuple[str, str]] = []

    async def enqueue(
        _session: Any, _project: Any, level: str, member_ids: Any, reason: str
    ) -> int:
        marks.append((level, reason))
        return len(list(member_ids))

    monkeypatch.setattr(pending.pending_repo, 'enqueue_pending', enqueue)
    return marks


def _settings(monkeypatch: pytest.MonkeyPatch, stages: frozenset[str]) -> None:
    async def get_settings(_session: Any, _project: Any) -> Any:
        return SimpleNamespace(processing=_stored(stages))

    monkeypatch.setattr(pending.settings_repo, 'get_settings', get_settings)


@pytest.mark.asyncio
@pytest.mark.parametrize(('kind', 'stages'), [c[1:] for c in CASES], ids=IDS)
async def test_a_mark_is_written_only_when_its_level_can_close_it(
    kind: str,
    stages: frozenset[str],
    written: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _settings(monkeypatch, stages)
    asked = [(level, reason) for level in rules.LEVELS for reason in rules.PENDING_REASONS]
    for level, reason in asked:
        await pending.enqueue_keys(fake_session(object()), PROJECT, level, [1], reason)
    expected = [(lv, rs) for lv, rs in asked if _can_close(stages, lv, rs)]
    assert written == expected, f'{kind}: marks that no run of the choice can close'


@pytest.mark.parametrize(('kind', 'stages'), LIBRARY_CASES, ids=LIBRARY_IDS)
def test_a_stage_left_out_leaves_no_pending_ledger_row(kind: str, stages: frozenset[str]) -> None:
    """The ledger rows an ingest writes for a photo: a stage left out is closed as ``stage_off`` at once.
    With faces on the grouping row stays ``pending`` for the people service, which runs only then."""
    faces_on = 'faces' in stages
    text_on = 'ocr' in stages
    answer = LibraryAnswer(
        None,
        {'texts': [], 'boxes_normalized': [], 'boxes': [], 'det_scores': [], 'rec_scores': []}
        if text_on
        else None,
        'done' if faces_on else 'skipped',
        signals_off='signals' not in stages,
    )
    photo = LibraryPhoto(7, 'img', 100, 100, answer)
    rows = library_rows([photo], LibraryAnalysers(face=1, text=2, grouping=3, signals=4))
    got = {(e.kind, e.state, e.reason) for e in rows.ledger}
    if not faces_on:
        assert ('face_detector', 'skipped', 'stage_off') in got
        assert ('face_grouping', 'skipped', 'stage_off') in got
    if not text_on:
        assert ('text_reader', 'skipped', 'stage_off') in got
    assert {k for k, state, _r in got if state == 'pending'} <= (
        {'face_grouping'} if faces_on else set()
    )


class _Tx:
    """Stands in for the session factory and ``project_tx``: the reads under test are stubbed."""

    def __call__(self) -> _Tx:
        return self

    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(('kind', 'stages'), LIBRARY_CASES, ids=LIBRARY_IDS)
async def test_the_first_stack_build_starts_only_when_the_choice_runs_near_duplicates(
    kind: str,
    stages: frozenset[str],
    bound_library: ProjectRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A library whose choice leaves ``near_duplicates`` out gets no first build at a run end: a build of
    nothing would be a current run that never ran the stage, and a stage turned on later would then find
    its stacks "built"."""

    async def no_run(*_a: Any, **_k: Any) -> None:
        return None

    async def has_profile(*_a: Any, **_k: Any) -> bool:
        return True

    async def runs(_session: Any, _project: Any, _kind: str, stage: str) -> bool:
        return stage in stages

    monkeypatch.setattr(stack_chain, 'async_session_factory', _Tx())
    monkeypatch.setattr(stack_chain, 'project_tx', lambda *_a, **_k: _tx_cm())
    monkeypatch.setattr(stack_chain.repo, 'current_run', no_run)
    monkeypatch.setattr(stack_chain.profiles, 'has_active_profile', has_profile)
    monkeypatch.setattr(processing_store, 'runs_stage', runs)

    assert await stack_chain.needs_first_build(PROJECT) is ('near_duplicates' in stages)


@asynccontextmanager
async def _tx_cm() -> Any:
    yield None

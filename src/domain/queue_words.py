"""The queues page's closed lists and its words: which queues a person may hold, which kinds a hold never
stops, the word for each count of a queue, and the library stages that can run again.

A hold is a row of ``queue_controls`` (deployment-wide); the worker's claim and the reaper read it. Two
queues are never held: ``periodic`` carries the beat's ticks and ``interactive`` carries what a person is
waiting for right now. ``jobs`` is not listed either: it carries project create and delete. A kind that runs
the erasure runner is never held: a person's erase request runs while the queue is paused.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues


PAUSABLE_QUEUES: Final[tuple[str, ...]] = (
    TaskQueues.LIBRARY,
    TaskQueues.LIBRARY_SCAN,
    TaskQueues.MEDIA_REMUX,
    TaskQueues.MEDIA_TRANSCODE,
    TaskQueues.MEDIA_RENDER,
    TaskQueues.BACKUP,
    TaskQueues.MEDIA_ANALYSE,
)

EXEMPT_KINDS: Final[frozenset[str]] = frozenset(
    {'library_erasure', 'library_trash_empty', 'library_trash_expire'}
)
"""The kinds registered with the erasure runner (``src/tasks/library_erasure.py``, ``library_organise.py``)."""

QUEUE_LABELS: Final[dict[str, str]] = {
    TaskQueues.LIBRARY: 'Library work',
    TaskQueues.LIBRARY_SCAN: 'Library scans',
    TaskQueues.MEDIA_REMUX: 'Videos: quick prepare',
    TaskQueues.MEDIA_TRANSCODE: 'Videos: convert',
    TaskQueues.MEDIA_RENDER: 'Movies and music',
    TaskQueues.BACKUP: 'Backups',
    TaskQueues.MEDIA_ANALYSE: 'Videos: analysis',
}

COUNT_LABELS: Final[dict[str, str]] = {
    'queued': 'Waiting',
    'running': 'Running',
    'paused': 'Paused',
    'failed': 'Failed',
}
"""The word for each key of a queue's ``counts``; the keys are :data:`COUNT_OF_STATUS`'s values."""

COUNT_OF_STATUS: Final[dict[str, str]] = {
    'queued': 'queued',
    'interrupted': 'queued',
    'running': 'running',
    'cancelling': 'running',
    'paused': 'paused',
    'failed': 'failed',
}
"""A job status to the count that holds it: an interrupted job waits to resume, so it is waiting."""

PAUSED_REFUSAL: Final = 'This work is paused. Resume the queue first.'
QUEUES_SENTENCE: Final = (
    'A pause holds a queue for every library on this server. Work that can pause stops at its next step, '
    'other work that has started finishes, and erasing photos is never held.'
)


@dataclass(frozen=True)
class Stage:
    """A library stage with a job: the ledger kind that says which photos wait, and the job it starts.

    ``ledger_states`` are the ledger states the job takes as its work and the count therefore serves as
    waiting: the assignment job reads only ``pending`` rows (a ``failed`` face row means the face branch
    failed at ingest, and placing "no faces" over it would close it as done), the others read both.

    ``scopes`` is what the stage's job takes: all of them read their work list from the ledger, and none
    takes a parameter that means every photo, so ``all`` is not offered for any of them.
    """

    stage: str
    label: str
    job_kind: str
    ledger_kind: str
    ledger_states: tuple[str, ...] = ('pending', 'failed')
    scopes: tuple[str, ...] = ('missing',)


STAGES: Final[tuple[Stage, ...]] = (
    Stage('places', 'Places', 'library_places', 'geocoder'),
    Stage('meanings', 'Meanings', 'library_meanings_build', 'meanings'),
    Stage('plates', 'Plates', 'library_identity_text', 'identity_text_read'),
    Stage('people', 'People', 'library_people_assign', 'face_grouping', ledger_states=('pending',)),
)


def kinds_of(queue: str) -> tuple[str, ...]:
    """Every job kind that runs on ``queue``."""
    return tuple(sorted(name for name, spec in KINDS.items() if spec.queue == queue))


def stage_of(name: str) -> Stage | None:
    return next((s for s in STAGES if s.stage == name), None)


GPU_CLAIM_WORDS: Final[dict[str, str]] = {
    'train': 'training',
    'probe': 'a model test',
    'bakeoff': 'a bake-off',
}
"""What a running GPU claim is called in the reason a held queue shows, by job kind."""
GPU_CLAIM_OTHER: Final = 'a GPU job'


def gpu_hold_reason(claim_kinds: list[str]) -> str:
    """The sentence a queue held by the GPU sequencer shows: what is using the GPU (``claim_kinds`` are the
    running claims' job kinds; none when the claim ended and the sequencer has not released the queue yet)."""
    if not claim_kinds:
        return 'Paused while the GPU is handed back.'
    words = sorted({GPU_CLAIM_WORDS.get(kind, GPU_CLAIM_OTHER) for kind in claim_kinds})
    verb = 'uses' if len(words) == 1 else 'use'
    return f'Paused while {" and ".join(words)} {verb} the GPU.'


def kind_word(kind: str) -> str:
    """The word for a job kind in an answer: its stage, else its queue, else the kind itself."""
    for stage in STAGES:
        if stage.job_kind == kind:
            return stage.label
    queue = KINDS[kind].queue
    return QUEUE_LABELS.get(queue, kind.replace('_', ' ').capitalize())

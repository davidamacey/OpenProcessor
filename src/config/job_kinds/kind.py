"""The ``JobKind`` record: one row of the kind table in the job plan (02b section 2.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config.queue import TaskQueues


ProjectScope = Literal['project', 'deployment', 'target', 'either']
GpuAffinity = Literal['none', 'any_card']
GPU_AFFINITIES: tuple[str, ...] = ('none', 'any_card')
MAX_ATTEMPTS = 3  # D-20: every kind
# The longest wait for a slice boundary is one VLM request; a sliced kind's soft limit must
# clear the slice plus this, or the limit would fire at a boundary.
VLM_REQUEST_TIMEOUT_S = 300
# The queue wait of a nightly job: its idempotency key carries the day, so the later ticks of that
# day answer the failed job and the whole night's work is lost if it gives up sooner.
NIGHT_WAIT_S = 24 * 3600


@dataclass(frozen=True)
class JobKind:
    """Pure data. ``register_job`` and ``start_job`` read queue, limits and auto-resume here.

    ``exclusive_group`` / ``exclusive_scope``: at most one active job per (project, group,
    scope value); the scope names the ``params`` key whose value narrows the group, ``''``
    meaning the whole project. ``None`` means no exclusivity.

    ``maintenance``: a job the system starts on its own to keep derived data tidy (a summary
    compaction). It never changes an item, a class or a box, so it does not block an archive, a
    delete or a combine source; a delete still cancels it and waits for it to stop.

    ``api_scopes``: the scopes of the API key the job runtime makes for a run of this kind (empty: the
    kind never calls the API over HTTP). The key acts as the person who started the job, is limited to
    the job's project and is revoked when the run ends (``src.tasks.runtime.job_keys``). Only a
    project kind may have one.

    ``writes_store``: the run writes files under the durable store (``store/projects/<n>/derived/...``). Every
    service that consumes the kind's queue must mount ``/data/store`` read-write, or the run fails with
    ``Errno 30``; ``tests/compose/test_store_write_policy.py`` checks it against the compose file.
    """

    name: str
    task_name: str
    queue: str
    project_scope: ProjectScope
    soft_limit_s: int
    hard_limit_s: int
    max_queue_wait_s: int
    exclusive_group: str | None = None
    exclusive_scope: str = ''
    auto_resume: bool = False
    max_attempts: int = MAX_ATTEMPTS
    pausable: bool = False
    slice_s: int | None = None
    gpu_affinity: GpuAffinity = 'none'
    maintenance: bool = False
    api_scopes: tuple[str, ...] = ()
    writes_store: bool = False

    def __post_init__(self) -> None:
        if self.queue not in TaskQueues.ALL:
            raise ValueError(f'job kind {self.name}: unknown queue {self.queue!r}')
        if not 0 < self.soft_limit_s < self.hard_limit_s:
            raise ValueError(f'job kind {self.name}: need 0 < soft limit < hard limit')
        if self.gpu_affinity not in GPU_AFFINITIES:
            raise ValueError(f'job kind {self.name}: unknown gpu_affinity {self.gpu_affinity!r}')
        if self.api_scopes and self.project_scope != 'project':
            raise ValueError(f'job kind {self.name}: api_scopes need project_scope="project"')
        if self.slice_s is not None:
            if not self.pausable:
                raise ValueError(f'job kind {self.name}: slice_s needs pausable=True')
            if self.soft_limit_s <= self.slice_s + VLM_REQUEST_TIMEOUT_S:
                raise ValueError(
                    f'job kind {self.name}: soft limit {self.soft_limit_s} s must exceed '
                    f'slice_s {self.slice_s} s plus one VLM request ({VLM_REQUEST_TIMEOUT_S} s)'
                )

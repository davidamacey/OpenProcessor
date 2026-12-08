"""Seams the image's own modules fill, so ``src.tasks.runtime`` stays a leaf layer.

The runtime may import only ``src.db``, ``src.config``, ``src.domain`` and ``src.utils`` (the
trainer, export and evaluator images carry it without FastAPI or torch). Two things
it needs live elsewhere:

* the producer side of the queue (``src.clients.task_queue``), used to send a yielded job's
  message again and to keep the ``op:queued:<id>`` marker honest. The API image installs it from
  ``src/tasks/app.py``; an image that does not install it cannot run a kind that yields.
* the router's choice of Triton server for a ``gpu_affinity = 'any_card'`` kind (GPU research
  S-11). Until a router installs one, the handler gets ``None`` and uses its configured server.
"""

from __future__ import annotations

from typing import Protocol


class HookError(Exception):
    """A queue hook could not reach the broker; the runtime logs it and carries on."""


class QueueHooks(Protocol):
    """The three producer calls of ``src.clients.task_queue``, raising :class:`HookError`."""

    def enqueue(self, task_name: str, *, job_id: str) -> None: ...

    def mark_queued(self, job_id: str, *, ttl_s: int) -> None: ...

    def clear_queued(self, job_id: str) -> None: ...


class _InstalledHooks:
    """The producer of this process, installed at app import (one per process)."""

    hooks: QueueHooks | None = None


_INSTALLED = _InstalledHooks()


def install_queue_hooks(hooks: QueueHooks | None) -> None:
    _INSTALLED.hooks = hooks


def queue_hooks() -> QueueHooks | None:
    return _INSTALLED.hooks

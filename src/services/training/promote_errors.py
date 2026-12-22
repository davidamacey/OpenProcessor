"""Errors raised by the frame engine promote/unload pipeline.

Split out of :mod:`src.services.training.model_promote`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


# =============================================================================
# Errors
# =============================================================================


class PromoteError(RuntimeError):
    """Top of the local error hierarchy. Wraps the underlying cause."""

    def __init__(self, message: str, *, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


class CheckpointNotFoundError(PromoteError):
    """The job's status.json doesn't point at a valid ONNX export."""

    def __init__(self, job_id: str, expected_path: Path) -> None:
        super().__init__(
            f'job {job_id}: ONNX export not found at {expected_path}; did the '
            'trainer finish its exporting phase?',
            status_code=404,
        )


class ModelNameConflictError(PromoteError):
    """A model with this frame engine name already exists; refuse to overwrite."""

    def __init__(self, served_name: str) -> None:
        super().__init__(
            f'a served model named {served_name!r} already exists; rename '
            'and retry, or delete the existing model first',
            status_code=409,
        )


class ModelLoadError(PromoteError):
    """The frame engine's load endpoint returned an error."""


class EngineBuildError(PromoteError):
    """The TensorRT engine of the trained ONNX (or, for a native family, the converted model of its
    checkpoint) could not be built; nothing was placed."""


class ModelNotPromotedError(PromoteError):
    """No on-disk model repo directory exists for this name.

    Distinguishes "nothing to unload" from an engine-side failure — the
    caller gets a clean 404 instead of us attempting an unload against a
    name that was never promoted through this service.
    """

    def __init__(self, served_name: str) -> None:
        super().__init__(
            f'no promoted model directory found for {served_name!r} under the served model repo',
            status_code=404,
        )


class ClassRemapUnreadableError(PromoteError):
    """A class_remap payload was present but unparseable, empty, or
    internally inconsistent. This used to silently fall back to the
    full class registry with only a log line — now a loud 422 instead,
    since a mislabeled ``labels.txt`` is a serving-correctness bug."""

    def __init__(self, source: str, reason: str) -> None:
        super().__init__(
            f'class_remap from {source} is present but unreadable: {reason}',
            status_code=422,
        )


class ClassRemapMissingError(PromoteError):
    """A run has no resolvable class_remap from any source.

    The trainer writes one for every run, so a run without it is not promoted: guessing the
    classes from registry order has produced a ``labels.txt`` that names the wrong classes.
    ``force=true`` does not bypass this.
    """

    def __init__(self, job_id: str) -> None:
        super().__init__(
            f'job {job_id!r} has no class_remap in its manifest or the checkpoint weights dir; '
            'refusing to promote, because class identity is the name and the model cannot be '
            'labeled without it; retrain the run on 0.8.0 or later (force does not apply)',
            status_code=422,
        )


class ModelUnloadError(PromoteError):
    """The frame engine's unload endpoint returned an error, or was unreachable.

    Deliberately fatal (unlike ``_trigger_load``'s fail-soft-on-timeout):
    the caller is about to ``rmtree`` a model directory next, and doing
    that without confirmation frame engine actually released the model risks
    the frame engine's repository index disagreeing with what's on disk. Refuse to
    delete anything unless the frame engine told us, unambiguously, that it's safe.
    """

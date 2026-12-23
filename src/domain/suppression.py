"""The suppression a detector runs with: score floor, overlap threshold, class rule and row limit.

One vocabulary for the stored per-model settings, the per-request values of ``/detect`` and the plan the
engine receives. Every field is optional: a missing one means the model's own value (the recipe its
``model.json`` records). Heads that keep their top rows with no suppression (YOLO26's one-to-one head) take
only ``conf`` and ``max_det``; ``iou`` and ``agnostic`` have nothing to act on there and are refused, never
ignored. The rows such a head repeats for one object are dropped by the engine at fixed overlaps
(``one_per_object`` in ``frame_engine``'s ``models/yolo.rs``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Final


MAX_DET: Final = 300
"""Rows an answer has room for (the arena of the detector's output)."""
TOPK_DEFAULT_CONF: Final = 0.25
"""The floor of a head with no suppression when nothing says another: Ultralytics' predict default. Its rows
come with near-zero scores that no caller wants."""
NO_NMS_FIELDS: Final = ('iou', 'agnostic')
"""The fields a head without suppression refuses."""


class SuppressionRefusedError(ValueError):
    """A suppression the model cannot take: ``code`` is the wire code, ``field`` the first field at fault."""

    def __init__(self, code: str, field: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.field = field


@dataclass(frozen=True)
class SuppressionSettings:
    """Values for any of the four suppression fields; ``None`` is the model's own."""

    conf: float | None = None
    iou: float | None = None
    agnostic: bool | None = None
    max_det: int | None = None

    @property
    def is_empty(self) -> bool:
        return self == SuppressionSettings()

    def over(self, base: SuppressionSettings) -> SuppressionSettings:
        """This one's fields where given, else ``base``'s."""
        return replace(
            self,
            **{
                name: getattr(base, name)
                for name in ('conf', 'iou', 'agnostic', 'max_det')
                if getattr(self, name) is None
            },
        )

    def to_json(self) -> dict[str, Any]:
        """The plan's ``suppression`` object: only the fields given."""
        return {
            name: value
            for name in ('conf', 'iou', 'agnostic', 'max_det')
            if (value := getattr(self, name)) is not None
        }


def refuse_unusable(settings: SuppressionSettings, *, model: str, has_nms: bool) -> None:
    """Raise unless ``model``'s head can take ``settings``.

    Raises:
        SuppressionRefusedError: ``iou`` or ``agnostic`` for a head with no suppression (``code``
            ``suppression_not_supported``, ``field`` the first of the two).
    """
    if has_nms:
        return
    for name in NO_NMS_FIELDS:
        if getattr(settings, name) is not None:
            msg = (
                f'{model!r} keeps its top rows with no suppression, so {name} has nothing to act on; '
                'only conf and max_det apply'
            )
            raise SuppressionRefusedError('suppression_not_supported', name, msg)

"""What a face's expression scores mean (plan 17, ``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` 3.1).

A face's ``eyes_closed`` score is the lower of the landmarker's two blink blendshapes, so it is high only when both eyes
are closed. Eyes count as closed at or above :data:`EYES_CLOSED_CUT`. The scores are stored, not the decision, so a
re-registered cut needs no model run, only the counts again.
"""

from __future__ import annotations

from typing import Final


EYES_CLOSED_CUT: Final = 0.3456573486328125
"""The closed-eyes cut: the highest threshold with precision at least 0.95 on all 2,386 faces of the CEW set, the
registered re-fit R5c (``docs/research/photo_quality_eval.md``)."""

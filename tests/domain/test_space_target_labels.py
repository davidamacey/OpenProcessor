"""Every embedding-space target has a served label: a library with videos has a ``video_frame`` space, and its
settings page answered 500 (KeyError in ``SPACE_TARGET_LABELS``) until the label existed."""

from src.domain.display_names import SPACE_TARGET_LABELS
from src.domain.embedding_spaces import Target


def test_every_space_target_has_a_label() -> None:
    assert {t.value for t in Target} <= set(SPACE_TARGET_LABELS)

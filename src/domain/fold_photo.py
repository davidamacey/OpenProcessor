"""The photo fold: a photo's capture data and its live photo and media claims, as its ``photo_state``.

Pure. Per field the newest live claim wins (:attr:`~src.domain.claims.Claim.order`); a withdraw
removes its target, so the older value comes back. The time and position of a ``capture_corrected``
claim override the capture row, a ``text_set`` claim overrides the file's title or caption, and the
flags (favourite, pick, hidden, archived, trashed) default to their column defaults. ``revision`` is
the number of the photo's ``photo`` and ``media`` claims plus the withdraws naming them, so it only
grows and a rebuild reproduces it. A photo with no capture row (the parser failed, the policy
blocked it) folds from ``None``: no time, so the undated bucket.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.claims import Claim
    from src.domain.fold_gallery_state import PhotoCaptureView, PhotoStateRow


def fold_photo(capture: PhotoCaptureView | None, claims: Sequence[Claim]) -> PhotoStateRow:
    """The ``photo_state`` values of one photo from its capture row and its claims (withdraws
    included, as :func:`src.db.repos.claims.load_photo_claims` loads them)."""
    raise NotImplementedError('GF step 2')

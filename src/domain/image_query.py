"""The photo list's query: the photo-only parameters beside the shared item filter.

Value types only, so the SQL readers in ``src/db`` and the services share them (``src/db`` may not
import ``src.services``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal


if TYPE_CHECKING:
    from src.domain.item_filter import ItemFilter


LabelState = Literal['has_unlabeled', 'all_labeled', 'no_items']
NearDupFilter = Literal['member', 'representative', 'none', 'collapsed']

DEFAULT_SORT: Final = 'indexed_at:desc'
LIMIT_MAX: Final = 200
LIMIT_DEFAULT: Final = 60


class ImageQueryError(ValueError):
    """The request names a sort or combination the route does not serve."""


@dataclass(frozen=True)
class ImageViewParams:
    """The image-only list parameters (what ``ImageViewQuery`` collects)."""

    source: str | None = None
    in_holdout: bool | None = None
    near_dup: NearDupFilter | None = None
    label_state: LabelState | None = None
    sort: str | None = None
    include_test: bool = False

    @property
    def sort_id(self) -> str:
        return self.sort or DEFAULT_SORT

    def narrowed(self) -> bool:
        return any(
            v is not None
            for v in (
                self.source,
                self.in_holdout,
                self.near_dup,
                self.label_state,
            )
        )


@dataclass(frozen=True)
class ImageQuery:
    item_filter: ItemFilter
    view: ImageViewParams = ImageViewParams()
    cursor: str | None = None
    limit: int = LIMIT_DEFAULT

    def narrowed(self) -> bool:
        return not self.item_filter.is_empty() or self.view.narrowed()

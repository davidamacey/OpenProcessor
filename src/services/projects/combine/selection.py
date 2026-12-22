"""A photo-key source for a combine (ruling K5): the photos of ONE project a send names, by key.

A project-to-project combine walks a whole source in key order (:func:`~.source.read_page`); a send
walks only the keys of its selection, in the same ascending order, so the job's checkpoint (the last
key read) and the page step are the combine's own. The keys are resolved once when the send starts
(:func:`src.services.library.send_to_project.resolve_photos_to_send`) and travel in the job
parameters, so a resumed job copies what the dry run counted.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    KeepPhotos = Callable[[AsyncSession, uuid.UUID, Sequence[int]], Awaitable[list[int]]]


@dataclass(frozen=True)
class SendSelection:
    """What a send copies from its source project."""

    photo_keys: tuple[int, ...]
    """Source photo keys, ascending and unique."""
    include_items: bool
    """Whether the objects on the photos travel with them."""
    existing_target: bool
    """The target was there before the send (it is not built or settled by the job)."""
    video_keys: tuple[int, ...] = ()
    """Source video keys, ascending and unique: the videos whose kept stills the still phase sends. A video is
    never in ``photo_keys``: the page step copies photos only."""
    n_left_out_by_rules: int = 0
    hidden_keys: tuple[int, ...] = ()
    """The keys that were hidden when the send was asked for: named on purpose, so still sent. A key
    hidden since is not."""
    keep: KeepPhotos | None = field(default=None, compare=False)
    """The keys of a page that may still leave the source, read again when the page is copied (the
    library's created clauses as the rules are then: INTERFACE section 7, audit L6); ``None`` keeps
    every key. Not a job parameter: the job that runs the send sets it."""

    def page(self, after: int, limit: int) -> tuple[tuple[int, ...], bool]:
        """The next up to ``limit`` keys above ``after``, and whether no key is left after them."""
        start = bisect_right(self.photo_keys, after)
        keys = self.photo_keys[start : start + limit]
        return keys, start + limit >= len(self.photo_keys)

    def to_params(self) -> dict[str, Any]:
        return {
            'photo_keys': list(self.photo_keys),
            'include_items': self.include_items,
            'existing_target': self.existing_target,
            'video_keys': list(self.video_keys),
            'n_left_out_by_rules': self.n_left_out_by_rules,
            'hidden_keys': list(self.hidden_keys),
        }

    @classmethod
    def from_params(cls, raw: Mapping[str, Any]) -> SendSelection:
        return cls(
            photo_keys=tuple(int(k) for k in raw['photo_keys']),
            include_items=bool(raw['include_items']),
            existing_target=bool(raw['existing_target']),
            video_keys=tuple(int(k) for k in raw.get('video_keys') or ()),
            n_left_out_by_rules=int(raw.get('n_left_out_by_rules') or 0),
            hidden_keys=tuple(int(k) for k in raw.get('hidden_keys') or ()),
        )


__all__ = ['SendSelection']

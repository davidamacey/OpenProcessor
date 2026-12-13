"""The tags of a library zip's entries: which photos get tags inside their copy, which get an XMP sidecar, and what
each says (plan 17 section 9; the rules of files that leave the app are plan 15 section 4.10).

For a slice of the zip, :func:`plan_slice` reads the served values once (the photos' rows, their keyword paths and,
only where the rules allow, their people) and answers, by photo key, the :class:`~src.domain.sidecar_tags.CopyTags` of
the photos whose copy carries tags and the sidecar tags of the photos that get an ``.xmp`` beside them.

* **Inside a copy**: a photo of a format ExifTool writes (:func:`~src.domain.sidecar_tags.tag_target`) and a burned
  picture, with the option ``embed_tags``.
* **A sidecar**: a camera RAW other than DNG with ``raw_sidecars`` or ``sidecars``, and any photo with ``sidecars``.
  Its tags are written by the same builder under the same rules.
* **Nothing**: a share's zip (it never shows more than the share), the location choice ``strip`` (no tag in any
  entry, whatever the options say) and a photo that has nothing to say.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import library_metadata as metadata_repo, library_sidecars as sidecar_repo
from src.domain import export_words as words
from src.domain.sidecar_tags import (
    TAGS_INSIDE,
    TAGS_SIDECAR,
    CopyTags,
    copy_tags,
    rating_of,
    sidecar_tags,
    tag_target,
)
from src.services.library import export_tags


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from src.tasks.runtime.context import JobContext

POLICY_OF_CHOICE: Final = {
    words.KEEP: 'store',
    words.COARSE: 'store_coarse',
    words.DROP: 'drop',
}
"""The location policy a sidecar is written under for each choice that writes one (``strip`` writes none)."""


@dataclass(frozen=True)
class Options:
    """What the zip's request and kind say about tags."""

    choice: str
    share: bool = False
    embed_tags: bool = True
    sidecars: bool = False
    raw_sidecars: bool = True

    @property
    def writes_tags(self) -> bool:
        """Whether any entry of the zip may carry a tag: not a share's, and not under ``strip``."""
        return not self.share and self.choice != words.STRIP


@dataclass(frozen=True)
class Entry:
    """One photo of the slice that may get tags."""

    photo_key: int
    suffix: str
    """The original's suffix in lower case with its dot (a burned picture is ``.jpg``)."""
    burned: bool
    """The entry is a burned copy: tags go inside it, never beside it."""


@dataclass(frozen=True)
class SliceTags:
    """The tags of the entries of one slice, by photo key."""

    inside: Mapping[int, CopyTags] = field(default_factory=dict)
    sidecars: Mapping[int, dict[str, list[str]]] = field(default_factory=dict)


def _wants(entry: Entry, options: Options) -> tuple[bool, bool]:
    """Whether the entry's copy gets tags and whether it gets a sidecar."""
    if entry.burned:
        return options.embed_tags, False
    target = tag_target(entry.suffix)
    inside = options.embed_tags and target == TAGS_INSIDE
    sidecar = options.sidecars or (options.raw_sidecars and target == TAGS_SIDECAR)
    return inside, sidecar


async def plan_slice(
    ctx: JobContext,
    project: uuid.UUID,
    entries: Sequence[Entry],
    options: Options,
    context: export_tags.ExportContext,
    origin: str,
) -> SliceTags:
    """The tags of the entries of a slice; empty when the zip writes none. One session, three set reads."""
    if not options.writes_tags:
        return SliceTags()
    wanted = {e.photo_key: _wants(e, options) for e in entries}
    keys = [k for k, (inside, sidecar) in wanted.items() if inside or sidecar]
    if not keys:
        return SliceTags()
    async with ctx.session() as session:
        rows = {r.photo_key: r for r in await sidecar_repo.sidecar_rows(session, keys)}
        if not rows:
            return SliceTags()
        paths = await metadata_repo.keyword_paths(session, project, list(rows))
        people = await export_tags.read_people(
            session, project, list(rows), context, options.choice
        )
    inside: dict[int, CopyTags] = {}
    sidecars: dict[int, dict[str, list[str]]] = {}
    for key, row in rows.items():
        common: dict[str, Any] = {
            'taken_local': row.taken_local,
            'taken_utc': row.taken_utc,
            'lat': row.lat,
            'lon': row.lon,
            'altitude_m': row.altitude_m,
            'title': row.title,
            'caption': row.caption,
            'keyword_paths': paths.get(key, ()),
            'rating': rating_of(favourite=row.favourite, pick=row.pick),
            'people': people.names.get(key, ()),
            'region_info': people.regions.get(key),
            'template': context.template,
        }
        wants_inside, wants_sidecar = wanted[key]
        if wants_inside:
            built = copy_tags(choice=options.choice, **common)
            if built.tags or built.position is not None:
                inside[key] = built
        if wants_sidecar:
            tags = sidecar_tags(
                location_policy=POLICY_OF_CHOICE[options.choice], origin=origin, **common
            )
            if tags:
                sidecars[key] = tags
    return SliceTags(inside, sidecars)

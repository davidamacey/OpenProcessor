"""Face regions of a file against the faces of a photo: where a region lies, and which face it is.

Pure. A file's region (:mod:`src.domain.capture_regions`) is a centre and a size, normalised, against
the *stored* image, before the EXIF orientation (Metadata Working Group Guidelines 2.0; ExifTool's
MWG page, https://exiftool.org/TagNames/MWG.html, and the forum topic quoting the rule,
https://exiftool.org/forum/index.php?topic=14046.0). The library's faces (``faces.bbox``) are boxes
``[x1, y1, x2, y2]`` normalised to the *displayed* frame: the engine applies the photo's orientation
(``photos.frame``) before it detects (``kernels.orient_source``: transpose for 5 to 8, then a
horizontal flip for 2, 3, 6, 7, then a vertical flip for 3, 4, 7, 8). The two maps below are that
transform and its inverse on normalised centres, so a table of the eight orientations holds them.

Writers in the wild get the space wrong, so a region is trusted only after its
``AppliedToDimensions`` is compared with the photo's stored size (:func:`region_box`): equal, the
spec; transposed under a turned orientation, a writer that used the displayed size (Lightroom does),
so the area is already displayed; anything else, or no dimensions where the orientation matters, is
refused and counted, never placed (a face in the wrong place is worse than a face not imported).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.box_overlap import iou
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import EntityCreated, EntityNamed, FaceDecision
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from src.domain.fold_gallery_state import FaceRef

Box4 = tuple[float, float, float, float]

#: A region matches a detected face from this overlap (intersection over union) up.
MATCH_IOU: Final = 0.3
#: Regions the person gave a name to are the analyser ``face_region_import``'s faces.
ANALYSER_NAME: Final = 'face_region_import'

IMPORT_ACTOR: Final = 'import:face_region'
"""The ``actor`` of every claim made from a file's regions: the import rank, below a person's own."""
REFUSED_SIZE_WORDS: Final = 'region size does not match the photo'
"""The served words of a file whose regions were refused (the import report's line)."""
_TURNED: Final = frozenset({5, 6, 7, 8})
_ORIENTATIONS: Final = frozenset(range(1, 9))


def turned(frame: int) -> bool:
    """Whether the orientation swaps width and height (5 to 8)."""
    return frame in _TURNED


def stored_size(width: int, height: int, frame: int) -> tuple[int, int]:
    """The stored raster ``(w, h)`` of a photo whose displayed size is ``width`` x ``height``."""
    return (height, width) if turned(frame) else (width, height)


def to_displayed(x: float, y: float, w: float, h: float, frame: int) -> Box4:
    """A centre and size normalised to the stored image, in the displayed frame."""
    if frame not in _ORIENTATIONS:
        raise ValueError(f'not an EXIF orientation: {frame}')
    cx, cy = {
        1: (x, y),
        2: (1 - x, y),
        3: (1 - x, 1 - y),
        4: (x, 1 - y),
        5: (y, x),
        6: (1 - y, x),
        7: (1 - y, 1 - x),
        8: (y, 1 - x),
    }[frame]
    return (cx, cy, h, w) if turned(frame) else (cx, cy, w, h)


def to_stored(x: float, y: float, w: float, h: float, frame: int) -> Box4:
    """The inverse of :func:`to_displayed`: a displayed centre and size, against the stored image."""
    if frame not in _ORIENTATIONS:
        raise ValueError(f'not an EXIF orientation: {frame}')
    cx, cy = {
        1: (x, y),
        2: (1 - x, y),
        3: (1 - x, 1 - y),
        4: (x, 1 - y),
        5: (y, x),
        6: (y, 1 - x),
        7: (1 - y, 1 - x),
        8: (1 - y, x),
    }[frame]
    return (cx, cy, h, w) if turned(frame) else (cx, cy, w, h)


def _corners(x: float, y: float, w: float, h: float) -> Box4:
    """A centre and size as ``[x1, y1, x2, y2]``, kept inside the picture."""
    return (
        max(0.0, x - w / 2),
        max(0.0, y - h / 2),
        min(1.0, x + w / 2),
        min(1.0, y + h / 2),
    )


@dataclass(frozen=True)
class RegionBox:
    """A named region placed in the photo's displayed frame."""

    name: str
    bbox: Box4
    """``[x1, y1, x2, y2]`` normalised to the displayed frame, inside 0 to 1."""


@dataclass(frozen=True)
class Placement:
    """What :func:`place_regions` made of a file's regions."""

    boxes: tuple[RegionBox, ...]
    refused: int
    """Regions left out because their size or orientation could not be checked."""


def _space(applied: tuple[int, int] | None, stored: tuple[int, int], frame: int) -> str | None:
    """``'stored'`` (the spec), ``'displayed'`` (a writer that used the displayed size) or ``None``
    (refuse)."""
    if applied is None:
        return 'stored' if frame == 1 else None
    if applied == stored:
        return 'stored'
    if turned(frame) and applied == (stored[1], stored[0]):
        return 'displayed'
    return None


def _number(value: object) -> float:
    """``value`` as a float; a region value that is not a number or a numeric string is a ``TypeError``."""
    if not isinstance(value, int | float | str):
        msg = f'not a number: {value!r}'
        raise TypeError(msg)
    return float(value)


def region_box(
    region: Mapping[str, object], *, width: int, height: int, frame: int
) -> RegionBox | None:
    """The region as a box of the displayed frame, or ``None`` when its space cannot be trusted.

    ``width`` and ``height`` are the photo's displayed size and ``frame`` the orientation the engine
    applied (``photos.width``, ``height``, ``frame``). A Microsoft region has no dimensions, so it is
    placed only on a photo that needs no orientation."""
    stored = stored_size(width, height, frame)
    applied_w, applied_h = region.get('applied_w'), region.get('applied_h')
    applied = (
        (int(_number(applied_w)), int(_number(applied_h)))
        if applied_w is not None and applied_h is not None
        else None
    )
    space = _space(applied, stored, frame)
    if space is None:
        return None
    x, y, w, h = (_number(region[k]) for k in ('x', 'y', 'w', 'h'))
    if space == 'stored':
        x, y, w, h = to_displayed(x, y, w, h, frame)
    return RegionBox(str(region['name']), _corners(x, y, w, h))


def place_regions(
    regions: Sequence[Mapping[str, object]], *, width: int, height: int, frame: int
) -> Placement:
    """Every region of a file placed in the displayed frame; the ones that cannot be counted apart."""
    boxes: list[RegionBox] = []
    refused = 0
    for region in regions:
        placed = region_box(region, width=width, height=height, frame=frame)
        if placed is None:
            refused += 1
        else:
            boxes.append(placed)
    return Placement(tuple(boxes), refused)


@dataclass(frozen=True)
class Matched:
    """One region and the detected face it is (``face_index`` into the faces given), or ``None``:
    the region is a face of its own."""

    region: RegionBox
    face_index: int | None


def match_regions(boxes: Sequence[RegionBox], faces: Sequence[Sequence[float]]) -> list[Matched]:
    """Each region to the face it overlaps best, at least :data:`MATCH_IOU`; a face takes one region.

    Best overlap first, ties by region then face order, so any input order of equal data gives the
    same answer (a re-run never moves a name)."""
    pairs = sorted(
        (-score, r, f)
        for r, box in enumerate(boxes)
        for f, face in enumerate(faces)
        if (score := iou(box.bbox, face)) >= MATCH_IOU
    )
    taken_regions: set[int] = set()
    taken_faces: set[int] = set()
    chosen: dict[int, int] = {}
    for _neg, r, f in pairs:
        if r in taken_regions or f in taken_faces:
            continue
        taken_regions.add(r)
        taken_faces.add(f)
        chosen[r] = f
    return [Matched(box, chosen.get(r)) for r, box in enumerate(boxes)]


def export_regions(
    named: Sequence[tuple[str, Sequence[float]]], *, width: int, height: int, frame: int
) -> dict[str, object] | None:
    """The MWG ``RegionInfo`` of the named faces of a photo, as ExifTool's structure of nested
    mappings: areas against the *stored* image (the original's), ``AppliedToDimensions`` its stored
    size in pixels. ``named`` is ``(name, [x1, y1, x2, y2] of the displayed frame)``; ``None`` when
    there is nothing to write."""
    if not named:
        return None
    stored_w, stored_h = stored_size(width, height, frame)
    items = []
    for name, (x1, y1, x2, y2) in named:
        cx, cy, w, h = to_stored((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, frame)
        items.append(
            {
                'Area': {
                    'X': round(cx, 6),
                    'Y': round(cy, 6),
                    'W': round(w, 6),
                    'H': round(h, 6),
                    'Unit': 'normalized',
                },
                'Name': name,
                'Type': 'Face',
            }
        )
    return {
        'AppliedToDimensions': {'W': stored_w, 'H': stored_h, 'Unit': 'pixel'},
        'RegionList': items,
    }


def person_created(entity_key: int, *, name: str, op_id: str) -> list[ClaimDraft]:
    """The claims that make a person the file named: its creation and its name, of the import actor,
    so a person's own rename or merge wins (the lock rule)."""
    subject = Subject(SubjectKind.ENTITY, entity_key=entity_key)
    return [
        ClaimDraft(
            ActorKind.IMPORT,
            IMPORT_ACTOR,
            op_id,
            ClaimKind.ENTITY_CREATED,
            subject,
            EntityCreated(kind='person', name=name),
        ),
        ClaimDraft(
            ActorKind.IMPORT,
            IMPORT_ACTOR,
            op_id,
            ClaimKind.ENTITY_NAMED,
            subject,
            EntityNamed(name=name, parent_entity_id=None),
        ),
    ]


def face_confirmed_by_file(
    face: FaceRef, *, person_key: int, person_entity_id: uuid.UUID, op_id: str
) -> ClaimDraft:
    """The face is this person because the file says so: ``face_confirmed`` of the import actor. A
    person's own ``face_confirmed`` or ``face_rejected`` outranks it whenever it was made (R3, B2)."""
    subject = Subject(
        SubjectKind.FACE, photo_key=face.photo_key, face_id=face.face_id, entity_key=person_key
    )
    return ClaimDraft(
        ActorKind.IMPORT,
        IMPORT_ACTOR,
        op_id,
        ClaimKind.FACE_CONFIRMED,
        subject,
        FaceDecision(person_entity_id=person_entity_id),
    )

"""File bundles: the files of one photo (a Live Photo's video, an edited render, a RAW, an edit
recipe, a sidecar) are members of it and never show up as photos of their own.

Matching is by directory and stem, so the same files always give the same bundles and a renamed
member re-links on the next scan. This module holds the naming rules; the scan reads them
(``scan.py``) and the rows are written through ``src/db/repos/library_files.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Final

from src.db.repos.library_files import (
    NewOrphan,
    NewPhotoFile,
    content_identifiers_of,
    delete_orphans,
    insert_orphans,
    member_sizes,
    orphan_sizes,
    stored_at_keys,
    taken_local_of,
    upsert_photo_files,
    videos_by_content_key,
)
from src.db.repos.motion_clips import NewMotionClip, upsert_motion_clips
from src.db.repos.photos import lock_original_hashes
from src.services.curation.bulk_ingest.limits import (
    DEFAULT_EXTENSIONS,
    RAW_EXTENSIONS,
    VIDEO_EXTENSIONS,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.video_codec import VideoFacts

# ``IMG_E1234`` is the edited render of ``IMG_1234`` (the iPhone's transfer naming).
_EDITED_STEM: Final = re.compile(r'^(IMG_)E(\d+)$', re.IGNORECASE)
# The files a render, a recipe or a sidecar can sit beside, in the order they are tried.
STILL_SUFFIXES: Final = DEFAULT_EXTENSIONS
MOTION_SUFFIXES: Final = VIDEO_EXTENSIONS
LIVE_PAIR_WINDOW_S: Final = 2.0
"""A Live Photo's clip and a RAW start within this many seconds of the still they belong to."""
_CONFIRMED_BY_TIME: Final = frozenset({'motion', 'raw'})
_ORIGINAL_KEY: Final = re.compile(
    r'^store/projects/[^/]+/originals/[0-9a-f]{2}/(?P<sha>[0-9a-f]{64})$'
)
ROLE_BY_SUFFIX: Final[dict[str, str]] = {
    **dict.fromkeys(VIDEO_EXTENSIONS, 'motion'),
    **dict.fromkeys(RAW_EXTENSIONS, 'raw'),
    '.aae': 'recipe',
    '.xmp': 'sidecar',
    '.srt': 'subtitle',
    '.vtt': 'subtitle',
}


def original_stem(stem: str) -> str | None:
    """``IMG_1234`` for ``IMG_E1234`` (the case of the prefix kept), ``None`` for any other stem."""
    found = _EDITED_STEM.match(stem)
    return None if found is None else f'{found.group(1)}{found.group(2)}'


def suffix_variants(suffixes: tuple[str, ...]) -> Iterator[str]:
    """Each suffix as written lower case and as a camera writes it, upper case."""
    for suffix in suffixes:
        yield suffix
        yield suffix.upper()


def sibling_names(stem: str, suffixes: tuple[str, ...]) -> list[str]:
    """The file names ``stem`` + a suffix (each in both cases) a sibling can have."""
    return [f'{stem}{suffix}' for suffix in suffix_variants(suffixes)]


def is_member_still(path: Path) -> bool:
    """Whether ``path`` is an edited render (``IMG_E1234.*``) whose original (``IMG_1234.*``, a still
    or a video) is in the same directory. A stat of the sibling candidates: no directory is listed
    and nothing is kept. An ``IMG_E`` file with no original beside it is a photo of its own."""
    original = original_stem(path.stem)
    if original is None:
        return False
    return any(
        (path.parent / name).exists()
        for name in sibling_names(original, (*STILL_SUFFIXES, *MOTION_SUFFIXES))
    )


def is_member_raw(path: Path) -> bool:
    """Whether ``path`` is a camera RAW with a still of the same stem in the same directory: the two
    are one photo and the RAW is its member (a RAW with no such still is a photo of its own, made from
    the JPEG inside it). A TIFF is never a member: its content says whether it is a RAW. A stat of the
    sibling candidates: no directory is listed."""
    if path.suffix.lower() not in RAW_EXTENSIONS:
        return False
    return any((path.parent / name).exists() for name in sibling_names(path.stem, STILL_SUFFIXES))


def is_member_file(path: Path) -> bool:
    """Whether ``path`` belongs to another photo of its directory and is never listed as a photo."""
    return is_member_still(path) or is_member_raw(path)


def edited_stem(stem: str) -> str:
    """``IMG_E1234`` for ``IMG_1234``: the stem a render of it has."""
    return re.sub(r'^(IMG_)(\d+)$', r'\1E\2', stem, flags=re.IGNORECASE)


def _sibling_keys(storage_key: str, stem: str, suffixes: tuple[str, ...]) -> list[str]:
    parent = PurePosixPath(storage_key).parent
    return [str(parent / name) for name in sibling_names(stem, suffixes)]


async def _present_photo_keys(
    session: AsyncSession, project_id: uuid.UUID, storage_keys: Sequence[str]
) -> dict[str, int]:
    """The photo of each storage key: the lowest ``photo_key`` of the ones that are present (a ``missing`` photo
    is not the still a member belongs to); a key with none is absent. One read for the batch."""
    found = await stored_at_keys(session, project_id, storage_keys)
    return {
        key: min(r.photo_key for r in rows if r.source_state == 'present')
        for key, rows in found.items()
        if any(r.source_state == 'present' for r in rows)
    }


def photo_candidates(storage_key: str, role: str) -> list[str]:
    """The storage keys of the photo a member can belong to, best first: the still of the same
    stem in the same directory; an edited render's original has the stem without its ``E``; a
    sidecar named ``photo.jpg.xmp`` belongs to ``photo.jpg``; a subtitle file belongs to the video of its
    stem (a video is a photo row, its storage key the file's)."""
    path = PurePosixPath(storage_key)
    stem = path.stem
    if role == 'subtitle':
        return _sibling_keys(storage_key, stem, MOTION_SUFFIXES)
    if role == 'edited':
        stem = original_stem(stem) or stem
    elif role == 'sidecar' and PurePosixPath(stem).suffix.lower() in STILL_SUFFIXES:
        return [str(path.with_name(stem))]
    return _sibling_keys(storage_key, stem, STILL_SUFFIXES)


def motion_candidates(photo_key_text: str) -> list[str]:
    """The storage keys of the clip of a still (Live Photo): the same stem with a video suffix."""
    return _sibling_keys(photo_key_text, PurePosixPath(photo_key_text).stem, MOTION_SUFFIXES)


def edited_candidates(photo_key_text: str) -> list[str]:
    """The storage keys an edited render of a still can have: none when its name is not a camera's
    ``IMG_1234`` (the stem would be its own, and the still would be listed as its own render)."""
    original = PurePosixPath(photo_key_text).stem
    stem = edited_stem(original)
    if stem == original:
        return []
    return _sibling_keys(photo_key_text, stem, STILL_SUFFIXES)


def within_pair_window(member: str | None, photo: datetime | None) -> bool:
    """Whether two capture times (the member's ISO text and the photo's) are at most
    :data:`LIVE_PAIR_WINDOW_S` apart; a missing time confirms nothing."""
    if member is None or photo is None:
        return False
    return (
        abs(
            (
                datetime.fromisoformat(member) - datetime.combine(photo.date(), photo.time())
            ).total_seconds()
        )
        <= LIVE_PAIR_WINDOW_S
    )


def confirms_pair(
    member_id: str | None,
    still_id: str | None,
    member_taken: str | None,
    still_taken: datetime | None,
) -> bool:
    """Whether a clip of the stem of a still is that still's Live Photo clip. Two content identifiers (Apple's
    ``ContentIdentifier``, the key a Live Photo's still and clip share) decide it: equal pair, different do not,
    whatever their capture times. When either file has none the clip is confirmed by its capture time
    (:func:`within_pair_window`), as a pair of a camera that writes no identifier always was."""
    if member_id is not None and still_id is not None:
        return member_id == still_id
    return within_pair_window(member_taken, still_taken)


@dataclass(frozen=True)
class MemberFile:
    """A file that may belong to a photo. ``taken_local`` is the capture time a motion or RAW member is
    confirmed by; ``content_identifier`` is a motion member's Apple content identifier; ``recipe`` is the
    parsed edit recipe of a ``recipe`` member."""

    role: str
    storage_key: str
    size_bytes: int
    taken_local: str | None = None
    recipe: dict[str, Any] | None = None
    content_identifier: str | None = None
    facts: VideoFacts | None = None
    tracks_reader: str | None = None
    """The stream facts of a ``motion`` member and the reader that read them: a clip is never recorded without."""


@dataclass(frozen=True)
class MotionMember:
    """A Live photo's clip as one writer takes it: the still it belongs to, its file and what was read of it."""

    photo_key: int
    storage_key: str
    size_bytes: int
    facts: VideoFacts
    tracks_reader: str


@dataclass
class Linked:
    """What one batch of members became: ``linked`` maps a member to its photo, ``orphaned`` have no
    photo, ``plain`` are clips that are no Live Photo (they stay videos)."""

    linked: dict[str, int] = field(default_factory=dict)
    orphaned: list[str] = field(default_factory=list)
    plain: list[str] = field(default_factory=list)
    own: list[str] = field(default_factory=list)
    """RAW files that are photos of their own: members of nothing, orphans of nothing."""
    subtitled: list[int] = field(default_factory=list)
    """The videos (photo keys, ascending) a subtitle file was linked to: their captions are read again."""


async def record_photo_files(
    session: AsyncSession,
    project_id: uuid.UUID,
    project_lock_key: int,
    rows: Sequence[NewPhotoFile],
) -> None:
    """The one writer of ``photo_files``. A row naming a kept original (``store/projects/<key>/originals/
    <xx>/<sha256>``) takes that original's lock (``lock_original_hashes``) in this transaction before the
    row is written, so an erasure of the original cannot run between them."""
    held: list[NewPhotoFile] = []
    shas: list[str] = []
    for row in rows:
        found = _ORIGINAL_KEY.match(row.storage_key)
        if found is None:
            held.append(row)
            continue
        shas.append(found['sha'])
        held.append(replace(row, content_sha256=bytes.fromhex(found['sha'])))
    await lock_original_hashes(session, project_lock_key, shas)
    await upsert_photo_files(session, project_id, held)


async def record_motion_members(
    session: AsyncSession,
    project_id: uuid.UUID,
    project_lock_key: int,
    members: Sequence[MotionMember],
) -> None:
    """The one writer of a ``motion`` member: its ``photo_files`` row and its ``motion_clips`` facts, in the
    caller's transaction, so no clip is a member without the facts its playback plan reads."""
    if not members:
        return
    await record_photo_files(
        session,
        project_id,
        project_lock_key,
        [NewPhotoFile(m.photo_key, 'motion', m.storage_key, m.size_bytes) for m in members],
    )
    await upsert_motion_clips(
        session,
        project_id,
        [NewMotionClip(m.photo_key, m.storage_key, m.tracks_reader, m.facts) for m in members],
    )


def _motion_member(photo_key: int, member: MemberFile) -> MotionMember:
    if member.facts is None or member.tracks_reader is None:
        msg = f'the motion member {member.storage_key} has no stream facts: read its tracks first'
        raise ValueError(msg)
    return MotionMember(
        photo_key, member.storage_key, member.size_bytes, member.facts, member.tracks_reader
    )


async def link_members(
    session: AsyncSession,
    project_id: uuid.UUID,
    project_lock_key: int,
    members: Sequence[MemberFile],
) -> Linked:
    """Find the photo of each member (one lookup by storage key for the batch), record the members that
    have one in ``photo_files`` and the rest in ``orphan_files``. A clip or a RAW is a member only when
    its capture time is within two seconds of the still's; a clip that is not stays a video, a RAW
    that is not is an orphan. Re-running with the same files gives the same rows."""
    result = Linked()
    own = await _present_photo_keys(
        session, project_id, sorted({m.storage_key for m in members if m.role == 'raw'})
    )
    members = [m for m in members if m.storage_key not in own]
    result.own = sorted(own)
    candidates = {m.storage_key: photo_candidates(m.storage_key, m.role) for m in members}
    found = await _present_photo_keys(
        session, project_id, sorted({key for keys in candidates.values() for key in keys})
    )
    chosen = {
        m.storage_key: found[key]
        for m in members
        for key in candidates[m.storage_key]
        if key in found
    }
    chosen = {m.storage_key: chosen[m.storage_key] for m in members if m.storage_key in chosen}
    times = await taken_local_of(
        session,
        sorted(
            {
                chosen[m.storage_key]
                for m in members
                if m.role in _CONFIRMED_BY_TIME and m.storage_key in chosen
            }
        ),
    )
    ids = (
        await content_identifiers_of(session, sorted(set(chosen.values())))
        if any(m.content_identifier for m in members if m.storage_key in chosen)
        else {}
    )
    files: list[NewPhotoFile] = []
    clips: list[MotionMember] = []
    orphans: list[NewOrphan] = []
    for member in members:
        photo = chosen.get(member.storage_key)
        if photo is not None and member.role in _CONFIRMED_BY_TIME:
            still_id = ids.get(photo) if member.role == 'motion' else None
            member_id = member.content_identifier if member.role == 'motion' else None
            if not confirms_pair(member_id, still_id, member.taken_local, times.get(photo)):
                photo = None
        if photo is not None:
            if member.role == 'motion':
                clips.append(_motion_member(photo, member))
            else:
                files.append(
                    NewPhotoFile(
                        photo,
                        member.role,
                        member.storage_key,
                        member.size_bytes,
                        None,
                        member.recipe,
                    )
                )
            result.linked[member.storage_key] = photo
        elif member.role == 'motion':
            result.plain.append(member.storage_key)
        else:
            orphans.append(NewOrphan(member.role, member.storage_key, member.size_bytes))
            result.orphaned.append(member.storage_key)
    await record_photo_files(session, project_id, project_lock_key, files)
    await record_motion_members(session, project_id, project_lock_key, clips)
    await insert_orphans(session, project_id, orphans)
    await delete_orphans(session, project_id, [*result.linked, *result.own])
    result.subtitled = sorted({f.photo_key for f in files if f.role == 'subtitle'})
    return result


async def recorded_members(
    session: AsyncSession, project_id: uuid.UUID, items: Sequence[tuple[str, str, int]]
) -> set[str]:
    """The ``(role, storage key, size)`` files that :func:`link_members` already recorded with this size,
    as a photo's member or as an orphan: a scan that lists them again has nothing to read. Three reads
    for the batch (the orphans, the photos by storage key, the members of those photos)."""
    keys = sorted({key for _role, key, _size in items})
    sizes = await orphan_sizes(session, project_id, keys)
    candidates = {key: photo_candidates(key, role) for role, key, _size in items}
    found = await _present_photo_keys(
        session, project_id, sorted({c for names in candidates.values() for c in names})
    )
    photo_of = {
        key: found[c] for key, names in candidates.items() for c in reversed(names) if c in found
    }
    sizes.update(await member_sizes(session, sorted(set(photo_of.values())), list(photo_of)))
    own = await _present_photo_keys(
        session, project_id, sorted({key for role, key, _size in items if role == 'raw'})
    )
    return {key for _role, key, size in items if key in own or sizes.get(key) == size}


@dataclass(frozen=True)
class Adopted:
    """What :func:`adopt_clips` found: the clips that became members, and the photos of the clips that had
    been registered as library items before their still arrived (to be removed as items)."""

    clips: int
    registered: tuple[int, ...]


async def adopt_clips(
    session: AsyncSession,
    project_id: uuid.UUID,
    project_lock_key: int,
    photos: Sequence[tuple[int, str]],
) -> Adopted:
    """For photos that arrived after their clip: the videos stored under the stem of each photo that are
    its Live Photo clip (capture times within two seconds) become its ``motion`` member, written first.
    A clip is never an item of its own, so the video rows of the clips go as well: their photos are
    returned for the caller to remove (the erasure runner, after this transaction, with no tombstone: the
    file stays, it is a member). The photos are ``(photo_key, storage_key)``."""
    by_clip: dict[str, int] = {}
    for photo_key, storage_key in photos:
        for clip in motion_candidates(storage_key):
            by_clip.setdefault(clip, photo_key)
    videos = await videos_by_content_key(session, project_id, sorted(by_clip))
    stills = sorted({by_clip[v.content_key] for v in videos})
    times = await taken_local_of(session, stills)
    ids = (
        await content_identifiers_of(session, stills)
        if any((v.capture or {}).get('content_identifier') for v in videos)
        else {}
    )
    adopted = [
        (v, v.tracks_reader)
        for v in videos
        if v.tracks_reader is not None  # a row no reader stamped has facts nothing vouches for
        and confirms_pair(
            (v.capture or {}).get('content_identifier'),
            ids.get(by_clip[v.content_key]),
            (v.capture or {}).get('taken_local'),
            times.get(by_clip[v.content_key]),
        )
    ]
    await record_motion_members(
        session,
        project_id,
        project_lock_key,
        [
            MotionMember(by_clip[v.content_key], v.content_key, v.size_bytes, v.facts, reader)
            for v, reader in adopted
        ],
    )
    return Adopted(len(adopted), tuple(sorted(v.photo_key for v, _ in adopted)))

"""Public test files for the chapter 16 kit: the upload plan, Live Photos and edited pairs (lane EK16).

Nothing private: every file is made from a public COCO val2017 photo (and, for the motion clips, a public Jellyfin
test clip) that the chapter 9 kit already reads (``library_eval_completeness.Inputs``). Writes go through
``_eval_sets_ch9.WorkTree``; each set ends with a ``manifest.json`` (sources, licences, SHA-256 of every file and the
truth the rows score against) made by ``_eval_sets_ch9.finish``.

Two honest stand-ins, named in each manifest: a Live Photo's still is a JPEG, not a HEIC (this host's ImageMagick
reads HEIC but cannot write it, and ExifTool does not encode images), and the motion clip is a stream copy of a
public test clip tagged with ``Keys:ContentIdentifier``, the pairing tag of a real Live Photo (ExifTool does not write
Apple's maker-note identifier into a JPEG). The server pairs by the phone's ``OP-Of`` header, not by this tag.
A file of an upload plan is a re-encoded public photo padded with JPEG comment segments to its exact size: a valid
image of any size, with random filler so no two files share bytes.
"""

from __future__ import annotations

import io
import math
import plistlib
import random
import subprocess  # nosec B404  fixed argv lists below
import uuid
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageEnhance

from scripts.bench import _eval_sets_ch9 as sets


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

MIB = 1 << 20
MIN_FILE_BYTES = 10_000
MAX_FILE_BYTES = 400 * MIB
COM_MARKER = b'\xff\xfe'
SOS_MARKER = 0xDA
COM_PAYLOAD = 65_533  # a JPEG segment's length field counts its own two bytes
SEGMENT_OVERHEAD = 4  # marker and length
SIDES = (640, 320, 160, 96, 64)
JPEG_QUALITY = 70
LIVE_PHOTOS = 20
EDITED_PHOTOS = 20
CLIP_SECONDS = '1.5'
FFMPEG_TIMEOUT_SECONDS = 120
PAD_NAME = 'ek16_pad'
SOURCE = sets.Source(
    'coco',
    'https://cocodataset.org/#download',
    'images: Flickr terms of use, per-image Creative Commons licences; annotations CC BY 4.0',
    'COCO 2017 val photos, re-encoded and padded by the kit',
)


def size_plan(
    n: int, rng: random.Random, low: int = MIN_FILE_BYTES, high: int = MAX_FILE_BYTES
) -> list[int]:
    """``n`` sizes, log-uniform between ``low`` and ``high`` inclusive, smallest first; both ends are always present."""
    if n < 2:
        return [low] * n
    inner = sorted(
        round(math.exp(rng.uniform(math.log(low), math.log(high)))) for _ in range(n - 2)
    )
    return [low, *inner, high]


def cut_offsets(size: int, cuts: int, rng: random.Random) -> list[int]:
    """Up to ``cuts`` distinct offsets inside ``(0, size)``, ascending: where an upload is stopped and resumed."""
    if size < 2:
        return []
    return sorted(rng.sample(range(1, size), min(cuts, size - 1)))


def encode_base(photo: Path, limit: int) -> bytes:
    """A JPEG of the public photo no larger than ``limit`` bytes (it shrinks until it fits)."""
    with Image.open(photo) as source:
        rgb = source.convert('RGB')
    for side in SIDES:
        small = rgb.copy()
        small.thumbnail((side, side))
        buffer = io.BytesIO()
        small.save(buffer, 'JPEG', quality=JPEG_QUALITY)
        if buffer.tell() <= limit:
            return buffer.getvalue()
    raise ValueError(f'no JPEG of {photo.name} fits in {limit} bytes')


def segment_end(data: bytes, at: int) -> int:
    """The index just after the JPEG segment that starts at ``at`` (a marker and its length)."""
    return at + 2 + int.from_bytes(data[at + 2 : at + 4], 'big')


def pad_jpeg(base: bytes, size: int, filler_seed: int) -> bytes:
    """``base`` grown to exactly ``size`` bytes by comment segments placed before its first scan.

    Comment segments are legal anywhere in the header, readers skip them, and the random filler keeps files that
    share a base photo different from one another (``size`` must be at least ``len(base)``).
    """
    if size < len(base):
        raise ValueError(f'a base JPEG of {len(base)} bytes cannot be padded down to {size}')
    at = 2  # after SOI
    while base[at] == 0xFF and base[at + 1] != SOS_MARKER:
        at = segment_end(base, at)
    rng = random.Random(filler_seed)
    parts = [base[:at]]
    room = size - len(base)
    while room >= SEGMENT_OVERHEAD:
        take = min(room, COM_PAYLOAD + SEGMENT_OVERHEAD)
        if 0 < room - take < SEGMENT_OVERHEAD:
            take = room - SEGMENT_OVERHEAD  # leave a whole (empty) segment for the next turn
        payload = take - SEGMENT_OVERHEAD
        parts.append(COM_MARKER + (payload + 2).to_bytes(2, 'big') + rng.randbytes(payload))
        room -= take
    parts.append(base[at:])
    parts.append(
        bytes(room)
    )  # one to three bytes no segment can hold: trailing bytes after EOI, ignored by readers
    return b''.join(parts)


def make_upload_plan(
    tree: sets.WorkTree, pool: Sequence[Path], sizes: Sequence[int], seed: int
) -> dict[str, Any]:
    """One padded public photo per size under ``<work>/upload/files``; the manifest names each file's size.

    The files of an earlier plan are removed first, so a smaller plan leaves none of a larger one behind."""
    for stale in tree.under('upload', 'files').glob(f'{PAD_NAME}_*.jpg'):
        stale.unlink()
    rng = random.Random(seed)
    for index, size in enumerate(sizes):
        base = encode_base(pool[index % len(pool)], size)
        data = pad_jpeg(base, size, rng.getrandbits(48))
        tree.write(data, 'upload', 'files', f'{PAD_NAME}_{index:03d}.jpg')
    return sets.finish(
        tree, 'upload', seed=seed, sources=[SOURCE], origin={'': SOURCE.name},
        truth={'sizes': list(sizes)},
    )  # fmt: skip


def cut_clip(clip: Path, dest: Path, start: float) -> None:
    """A short stream-copied piece of a public test clip (ffmpeg ``-c copy``, no re-encode)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(  # nosec B603 B607  fixed argv list, no shell, a clip of the public set
        ['ffmpeg', '-y', '-v', 'error', '-ss', f'{start:.2f}', '-t', CLIP_SECONDS, '-i', str(clip), '-an', '-c:v', 'copy', str(dest)],
        check=True,
        timeout=FFMPEG_TIMEOUT_SECONDS,
    )  # fmt: skip


def make_live_and_edited(
    tree: sets.WorkTree,
    pool: Sequence[Path],
    clip: Path,
    exif: sets.Exif,
    seed: int,
) -> dict[str, Any]:
    """20 Live Photos (a still and a ``.MOV`` with one content identifier) and 20 edited photos (the original, its
    rendered edit and the edit recipe, an ``.AAE`` property list) under ``<work>/live``."""
    rng = random.Random(seed)
    live: list[dict[str, str]] = []
    edited: list[dict[str, str]] = []
    for i in range(LIVE_PHOTOS):
        stem = f'IMG_{i:04d}'
        tree.write(encode_base(pool[i], 10**9), 'live', f'{stem}.JPG')
        movie = tree.under('live', f'{stem}.MOV')
        cut_clip(clip, movie, rng.uniform(0, 1))
        content_id = str(uuid.UUID(int=rng.getrandbits(128), version=4)).upper()
        exif.set_tags(movie, {'Keys:ContentIdentifier': content_id})
        live.append({'still': f'{stem}.JPG', 'motion': f'{stem}.MOV', 'content_id': content_id})
    for i in range(EDITED_PHOTOS):
        stem = f'IMG_E{i:04d}'
        original = encode_base(pool[LIVE_PHOTOS + i], 10**9)
        tree.write(original, 'live', f'{stem}.JPG')
        with Image.open(io.BytesIO(original)) as picture:
            brighter = ImageEnhance.Brightness(picture.convert('RGB')).enhance(1.25)
        out = io.BytesIO()
        brighter.save(out, 'JPEG', quality=JPEG_QUALITY)
        tree.write(out.getvalue(), 'live', f'{stem}_edit.JPG')
        recipe = {
            'adjustmentFormatIdentifier': 'com.example.ek16',
            'adjustmentBaseVersion': 0,
            'brightness': 1.25,
        }
        tree.write(plistlib.dumps(recipe, fmt=plistlib.FMT_XML), 'live', f'{stem}.AAE')
        edited.append(
            {'original': f'{stem}.JPG', 'edited': f'{stem}_edit.JPG', 'recipe': f'{stem}.AAE'}
        )
    return sets.finish(
        tree, 'live', seed=seed, sources=[SOURCE], origin={'': SOURCE.name},
        truth={'live': live, 'edited': edited, 'stand_ins': ['still is JPEG, not HEIC', 'ContentIdentifier on the MOV only']},
    )  # fmt: skip

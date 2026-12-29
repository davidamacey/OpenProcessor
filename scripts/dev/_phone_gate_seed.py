"""The photos a phone gate starts from: public photos (the round's COCO sample) and films made by ffmpeg, under the
file names the gate's steps ask for (``phone/e2e/ios_gate.py`` and ``phone/e2e/android_gate.py``).

A file's time is when it was taken: the EXIF date and the modification time say the same, more than the seven days
of the free-up step ago, but for the photos a step calls new.

Documentation: ExifTool writing dates (https://exiftool.org/TagNames/EXIF.html); FFmpeg's lavfi sources ``testsrc2``
and the ``scroll`` filter (https://ffmpeg.org/ffmpeg-filters.html); a constant bit rate with x264's ``nal-hrd=cbr``
(https://trac.ffmpeg.org/wiki/Encode/H.264), which sets the large film's size; the Android Motion Photo format 1.0
(https://developer.android.com/media/platform/motion-photo-format).
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Final

from scripts.bench._eval_sets_ch9 import ExifToolSession, WorkTree
from scripts.bench._eval_sets_media import write_motion_photo
from scripts.datasets.live_photo import apple_makernote, exiftool_clip_args, exiftool_still_args
from scripts.lib.ffmpeg_run import run_tool


REPO: Final = Path(__file__).resolve().parents[2]
TOOL_TIMEOUT_S: Final = 900
FILM_BYTES: Final = 900_000_000  # the server is taken away, or the app killed, while this is sent
FILM_BITS_PER_SECOND: Final = 160_000_000
FILM_NAME: Final = 'BIGFILM_1.mp4'
FREE_MARGIN_BYTES: Final = 2_000_000_000
OLD_DAYS: Final = 60  # well past the seven days of the free-up step
# iOS: the gate trashes the 13th IMG_* photo; a few more than it needs.
IOS_PHOTOS: Final = 16
ANDROID_TRIP_PHOTOS: Final = 10


class Photos:
    """Source photos, each handed out once: every file of a seed has other bytes."""

    def __init__(self, source: Path) -> None:
        self.left = sorted(source.glob('*.jpg'), reverse=True)
        if not self.left:
            raise SystemExit(f'phone gate seed: no *.jpg under {source}')

    def put(self, dest: Path, taken: dt.datetime) -> Path:
        if not self.left:
            raise SystemExit('phone gate seed: the source folder has too few photos')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.left.pop().read_bytes())
        _date_photo(dest, taken)
        return dest


def _tool(argv: list[str]) -> None:
    done = run_tool(argv, TOOL_TIMEOUT_S, stdin_devnull=True)
    if done.returncode != 0:
        raise SystemExit(f'phone gate seed: {argv[0]} failed: {done.stderr[-400:]}')


def _set_time(path: Path, taken: dt.datetime) -> None:
    os.utime(path, (taken.timestamp(), taken.timestamp()))


def _date_photo(path: Path, taken: dt.datetime) -> None:
    said = taken.strftime('%Y:%m:%d %H:%M:%S')
    _tool(
        [
            *('exiftool', '-m', '-overwrite_original'),
            f'-DateTimeOriginal={said}',
            f'-CreateDate={said}',
            '-OffsetTimeOriginal=+00:00',
            '-OffsetTimeDigitized=+00:00',
            str(path),
        ]
    )
    _set_time(path, taken)


def _film(
    dest: Path,
    taken: dt.datetime,
    *,
    size: str,
    seconds: float,
    bits_per_second: int | None = None,
) -> Path:
    """A moving test picture: every part of it changes from frame to frame (the play step compares pictures of one
    part). ``bits_per_second`` holds the stream at that rate, filler included."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    rate: list[str] = []
    if bits_per_second is not None:
        said = str(bits_per_second)
        rate = [
            '-b:v',
            said,
            '-minrate',
            said,
            '-maxrate',
            said,
            '-bufsize',
            str(2 * bits_per_second),
        ]
        rate += ['-x264-params', 'nal-hrd=cbr']
    _tool(
        [
            *('ffmpeg', '-hide_banner', '-nostdin', '-y', '-loglevel', 'error'),
            *('-f', 'lavfi', '-i', f'testsrc2=size={size}:rate=30:duration={seconds}'),
            *('-vf', 'scroll=horizontal=0.01:vertical=0.01', '-an'),
            *('-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p'),
            *rate,
            *('-metadata', f'creation_time={taken.strftime("%Y-%m-%dT%H:%M:%SZ")}'),
            *('-movflags', '+faststart', str(dest)),
        ]
    )
    _set_time(dest, taken)
    return dest


def _large_film(dest: Path, taken: dt.datetime, size_bytes: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest.parent).free
    if free < size_bytes + FREE_MARGIN_BYTES:
        raise SystemExit(
            f'phone gate seed: {free} bytes free at {dest.parent}; the large film needs '
            f'{size_bytes + FREE_MARGIN_BYTES}'
        )
    _film(
        dest,
        taken,
        size='1920x1080',
        seconds=round(size_bytes * 8 / FILM_BITS_PER_SECOND, 2),
        bits_per_second=FILM_BITS_PER_SECOND,
    )


def _live_photo(photos: Photos, still: Path, taken: dt.datetime) -> None:
    content_id = str(uuid.uuid5(uuid.NAMESPACE_URL, 'phone-gate/live')).upper()
    photos.put(still, taken)
    clip = _film(still.with_suffix('.mov'), taken, size='640x480', seconds=4)
    with tempfile.TemporaryDirectory() as folder:
        note = Path(folder) / 'note.bin'
        note.write_bytes(apple_makernote(content_id))
        _tool(exiftool_still_args('exiftool', str(still), str(note)))
    _tool(exiftool_clip_args('exiftool', str(clip), content_id))
    _set_time(still, taken)
    _set_time(clip, taken)


def _motion_photos(photos: Photos, names: list[str], folder: Path, taken: dt.datetime) -> None:
    with tempfile.TemporaryDirectory() as scratch, ExifToolSession() as exif:
        tree = WorkTree(Path(scratch))
        clip = _film(tree.under('clip.mp4'), taken, size='640x480', seconds=2).read_bytes()
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            jpeg = photos.put(tree.under('stills', name), taken)
            made = write_motion_photo(tree, exif, jpeg, clip, name, None)
            shutil.move(made, folder / name)
            _set_time(folder / name, taken)


def _ios(photos: Photos, out: Path, now: dt.datetime, film_bytes: int) -> None:
    old = now - dt.timedelta(days=OLD_DAYS)
    first = out / 'ios_first'
    # IMG_000 is the oldest photo on the phone: the gate hearts and edits it.
    for number in range(IOS_PHOTOS):
        photos.put(first / f'IMG_{number:03}.jpg', old + dt.timedelta(minutes=number))
    _live_photo(photos, first / 'LIVE_0.jpg', old + dt.timedelta(days=30))
    _film(first / 'CLIP_1.mp4', old + dt.timedelta(days=31), size='640x360', seconds=30)
    _large_film(first / FILM_NAME, old + dt.timedelta(days=32), film_bytes)
    for number in range(2):
        photos.put(out / 'upgrade_later' / f'LATER_{number}.jpg', now - dt.timedelta(days=1))
    sys.path.insert(0, str(REPO / 'phone' / 'e2e'))
    import ios_gate

    ios_gate.check_seed(out)


def _android(photos: Photos, out: Path, now: dt.datetime, film_bytes: int) -> None:
    old = now - dt.timedelta(days=OLD_DAYS)
    trip, camera = out / 'first' / 'Trip', out / 'first' / 'Camera'
    for number in range(ANDROID_TRIP_PHOTOS):
        photos.put(trip / f'TRIP_{number:03}.jpg', old + dt.timedelta(minutes=number))
    _motion_photos(
        photos, ['MOTION_000MP.jpg', 'MOTION_001MP.jpg'], camera, old + dt.timedelta(days=1)
    )
    _large_film(camera / FILM_NAME, old + dt.timedelta(days=2), film_bytes)
    # the same name in the same album with another picture: the phone's photo was edited in place
    photos.put(out / 'edited' / 'Trip' / 'TRIP_004.jpg', old + dt.timedelta(days=3))
    # the only photos too new to be freed
    for number in range(3):
        photos.put(out / 'later' / 'Camera' / f'NEW_{number:03}.jpg', now)
    # the last release backs up these, this one then adds those (three: the reconnect step counts them)
    for number in range(3):
        photos.put(out / 'upgrade' / 'Upgrade' / f'OLD_{number:03}.jpg', old)
        photos.put(out / 'upgrade_later' / 'Upgrade' / f'LATER_{number:03}.jpg', old)


def make_seed(platform: str, source: Path, out: Path, film_bytes: int = FILM_BYTES) -> None:
    """The seed folder of one platform, made in ``out``, which must not hold anything."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'phone gate seed: {out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    maker = _ios if platform == 'ios' else _android
    maker(Photos(source), out, dt.datetime.now(dt.UTC).replace(microsecond=0), film_bytes)

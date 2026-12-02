"""Chapter 9's edited-copy and burst set: the one maker that reads video frames (OpenCV) and edits pictures (Pillow).

Kept apart from ``_eval_sets_ch9`` (the work tree, the manifest and the other makers), which the API and export
images carry for the set-V builder: those images hold neither OpenCV nor this module.

``make_edited`` writes ``<work>/edited/``: bursts cut from public clips, edited copies of single photos and edits of
burst frames, with the manifest truth of which file pairs or stacks with which.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_sets_ch9 import DEFAULT_SEED, Source, finish


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np

    from scripts.bench._eval_sets_ch9 import Exif, WorkTree

EDITED_BASE_PHOTOS = 1_000
EDITED_PAIRS = 150
BURST_EDITS = 30
BURST_LEN = 6
BURST_STRIDE = 2  # frames between two burst frames
BURST_FIRST_S = 2.0
BURST_EVERY_S = 3.0  # bursts of one clip start this far apart, so two bursts are never one scene
BURST_STEP_S = 0.4  # the capture-time gap of two burst frames (a burst of 6 spans 2 s)
FRAME_WIDTH = 960
JPEG_QUALITY = 90
MIN_GAP_S = 600  # the least time between two unrelated photos, so no two of them can pair by time
CAMERAS = (
    ('Canon', 'Canon EOS 80D'),
    ('NIKON CORPORATION', 'NIKON D750'),
    ('SONY', 'ILCE-7M3'),
    ('FUJIFILM', 'X-T3'),
)
CAMERA_SOFTWARE = 'Ver.1.00'  # the camera's own firmware string
EDITORS = (
    'Adobe Photoshop Lightroom Classic 13.2',
    'Snapseed 2.0',
    'GIMP 2.10.36',
    'darktable 4.6.1',
)
FIRST_CAPTURE = datetime(2021, 3, 1, 8, 0, 0, tzinfo=UTC)


@dataclass(frozen=True)
class VideoSource:
    """A public clip the bursts are cut from, and the name of its source in the manifest."""

    path: Path
    source: str


def burst_starts(frame_count: int, fps: float) -> list[int]:
    """First frames of the bursts of one clip: ``BURST_FIRST_S`` in, then every ``BURST_EVERY_S`` while a burst fits."""
    span = (BURST_LEN - 1) * BURST_STRIDE
    return list(range(round(BURST_FIRST_S * fps), frame_count - span, round(BURST_EVERY_S * fps)))


def probe_video(path: Path) -> tuple[int, float]:
    """The frame count and frame rate of a clip (OpenCV's ``VideoCapture``)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()


def grab_frames(path: Path, wanted: Sequence[int]) -> dict[int, np.ndarray]:
    """The frames at ``wanted`` indices, read in one pass from frame 0 (a seek can land on a key frame)."""
    import cv2

    want = set(wanted)
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(max(want) + 1):
            if not cap.grab():
                raise SystemExit(f'{path} ends before frame {i}')
            if i in want:
                _, frame = cap.retrieve()
                if frame.shape[1] > FRAME_WIDTH:
                    height = round(frame.shape[0] * FRAME_WIDTH / frame.shape[1])
                    frame = cv2.resize(frame, (FRAME_WIDTH, height), interpolation=cv2.INTER_AREA)
                out[i] = frame
    finally:
        cap.release()
    return out


def edit_image(src: Path, dest: Path, seed: int) -> None:
    """A copy as another app would leave it: cropped by 4 to 10 percent, lighter or darker, one mild filter (Pillow)."""
    from PIL import Image, ImageEnhance, ImageFilter

    rng = random.Random(seed)
    with Image.open(src) as opened:
        image = opened.convert('RGB')
    width, height = image.size
    cut = rng.uniform(0.04, 0.10)
    left, top = int(width * cut * rng.random()), int(height * cut * rng.random())
    image = image.crop(
        (left, top, width - int(width * cut) + left, height - int(height * cut) + top)
    )
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.2))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.15))
    image = [
        image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2)),
        ImageEnhance.Color(image).enhance(rng.uniform(1.15, 1.4)),
        ImageEnhance.Color(image).enhance(rng.uniform(0.6, 0.85)),
    ][rng.randrange(3)]
    image.save(dest, quality=JPEG_QUALITY)


def exif_time(moment: datetime) -> dict[str, str]:
    """``DateTimeOriginal`` and its sub-second part (milliseconds) for ``moment``."""
    return {
        'EXIF:DateTimeOriginal': moment.strftime('%Y:%m:%d %H:%M:%S'),
        'EXIF:SubSecTimeOriginal': f'{moment.microsecond // 1000:03d}',
    }


def make_edited(
    tree: WorkTree,
    photos: Sequence[Path],
    videos: Sequence[VideoSource],
    sources: Sequence[Source],
    exif: Exif,
    *,
    seed: int = DEFAULT_SEED,
    base_photos: int = EDITED_BASE_PHOTOS,
    pairs: int = EDITED_PAIRS,
    burst_edits: int = BURST_EDITS,
) -> dict[str, Any]:
    """``base_photos`` photos with bursts, ``pairs`` edited copies of single photos and edits of burst frames.

    A burst is ``BURST_LEN`` consecutive frames (every ``BURST_STRIDE``-th) of a public clip, written as JPEGs with
    one camera and software and capture times ``BURST_STEP_S`` apart. An edited copy has its original's capture
    time and camera and a different ``Software`` tag. ``burst_edits`` edits are of a burst frame ``k`` (never
    the first or last frame), so the one that must stack with frame ``k`` has frame ``k + 1`` beside it. The
    files get opaque names, so no order of names tells a pair from a burst.
    """
    rng = random.Random(seed)
    plan = []
    for video in videos:
        count, fps = probe_video(video.path)
        plan += [(video, start) for start in burst_starts(count, fps)]
    singles_n = base_photos - pairs - len(plan) * BURST_LEN
    if singles_n < 0 or len(photos) < pairs + singles_n:
        raise SystemExit(
            f'the edited set needs {pairs + max(singles_n, 0)} photos and {len(plan)} bursts fit '
            f'({len(photos)} photos given)'
        )
    pool = sorted(photos)
    rng.shuffle(pool)
    originals, singles = pool[:pairs], pool[pairs : pairs + singles_n]
    total = base_photos + pairs + burst_edits
    slots = list(range(total))
    rng.shuffle(slots)
    names = iter(f'IMG_{slot:05d}.jpg' for slot in slots)

    def put(name: str) -> Path:
        return tree.under('edited', 'photos', name)

    written: dict[str, dict[str, str]] = {}

    def tag(name: str, tags: dict[str, str]) -> None:
        written[name] = tags
        exif.set_tags(put(name), tags)

    moment = FIRST_CAPTURE

    def next_moment() -> datetime:
        nonlocal moment
        moment += timedelta(seconds=rng.randint(MIN_GAP_S, 6 * MIN_GAP_S))
        return moment

    truth: dict[str, Any] = {'pairs': [], 'bursts': [], 'burst_edits': [], 'singles': []}
    origin: dict[str, str] = {'': sources[0].name}
    for original in originals:
        name, edit_name = next(names), next(names)
        make, model = rng.choice(CAMERAS)
        when = {**exif_time(next_moment()), 'EXIF:Make': make, 'EXIF:Model': model}
        tree.copy(original, 'edited', 'photos', name)
        tag(name, {**when, 'EXIF:Software': CAMERA_SOFTWARE})
        editor = rng.choice(EDITORS)
        edit_image(put(name), put(edit_name), rng.randrange(2**31))
        tag(edit_name, {**when, 'EXIF:Software': editor})
        truth['pairs'].append({'original': name, 'edit': edit_name, 'editor': editor})
    for single in singles:
        name = next(names)
        make, model = rng.choice(CAMERAS)
        tree.copy(single, 'edited', 'photos', name)
        tag(
            name,
            {
                **exif_time(next_moment()),
                'EXIF:Make': make,
                'EXIF:Model': model,
                'EXIF:Software': CAMERA_SOFTWARE,
            },
        )
        truth['singles'].append(name)
    frames_of = {
        id(video): grab_frames(
            video.path,
            [s + i * BURST_STRIDE for v, s in plan if v is video for i in range(BURST_LEN)],
        )
        for video in videos
    }
    import cv2

    for number, (video, start) in enumerate(plan):
        make, model = rng.choice(CAMERAS)
        begin = next_moment()
        frames = []
        for i in range(BURST_LEN):
            name, index = next(names), start + i * BURST_STRIDE
            path = put(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(path), frames_of[id(video)][index], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            tag(
                name,
                {
                    **exif_time(begin + timedelta(seconds=i * BURST_STEP_S)),
                    'EXIF:Make': make,
                    'EXIF:Model': model,
                    'EXIF:Software': CAMERA_SOFTWARE,
                },
            )
            origin[f'photos/{name}'] = video.source
            frames.append({'file': name, 'frame_index': index, 'video': video.source})
        truth['bursts'].append(
            {'burst': number, 'video': video.source, 'start_frame': start, 'frames': frames}
        )
    inside = [(b['burst'], k) for b in truth['bursts'] for k in range(1, BURST_LEN - 1)]
    for number, k in sorted(rng.sample(inside, burst_edits)):
        frames = truth['bursts'][number]['frames']
        name = next(names)
        edit_image(put(frames[k]['file']), put(name), rng.randrange(2**31))
        tag(name, {**written[frames[k]['file']], 'EXIF:Software': rng.choice(EDITORS)})
        origin[f'photos/{name}'] = frames[k]['video']
        truth['burst_edits'].append(
            {
                'edit': name,
                'burst': number,
                'k': k,
                'frame': frames[k]['file'],
                'neighbour': frames[k + 1]['file'],
            }
        )
    return finish(tree, 'edited', seed=seed, sources=sources, origin=origin, truth=truth)

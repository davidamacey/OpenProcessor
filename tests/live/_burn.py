"""The video burn-in on the test stack's GPU (plan 15 section 4.11).

Each check burns a public clip of video set V (``scripts/datasets/video_set_v.py``, manifest
``manifests/video_set_v.json``, files under ``$VIDEO_SET_V_ROOT``) inside the ``media-transcode-worker`` container of
the ``-p`` test stack, where the image's own ffmpeg and ffprobe and the card's NVENC and NVDEC are
(``docker/test/compose.media-gpu.yml`` gives the worker ``OP_TEST_GPU_ID``, GPU 0 or 1, never 2; tier ``py-live-burn``
runs these modules, marker ``live_burn``, on the round's GPU stack with ``VIDEO_SET_V_ROOT`` set). The clip is copied
in with ``docker compose cp``; the driver (``_burn_driver.py``) runs the job's own steps on it with synthetic boxes, so no face or plate need be in the
picture, and prints one JSON report. A report is made once per clip and mode in a session and shared by the five
modules (they are serial, so they run on one worker). A missing clip, a stack without the worker or a driver that
fails is a failure, never a skip.
"""

from __future__ import annotations

import functools
import json
import os
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

from scripts.datasets._video_set_v_core import DATA_ROOT_ENV, MANIFEST_PATH
from tests.live._compose import compose


SERVICE: Final = 'media-transcode-worker'
WORK: Final = '/tmp/video-burn-live'  # nosec B108  a folder inside the disposable worker container
DRIVER: Final = Path(__file__).with_name('_burn_driver.py')
BURN_TIMEOUT_S: Final = 3600
INTERVAL_S: Final = 0.5
#: A face moving across a quarter of the frame over 2.5 s, from 2 s in: about 4.5 s of dirty frames with the held
#: ends and the pad, a small share of a 60 s clip.
SPAN: Final = {
    'span': [2.0, 4.5],
    'from_box': [0.30, 0.30, 0.40, 0.45],
    'to_box': [0.55, 0.35, 0.65, 0.50],
}
#: A second span far from the first: two burned runs, for the resume check.
LATE_SPAN: Final = {
    'span': [40.0, 41.0],
    'from_box': [0.6, 0.6, 0.7, 0.7],
    'to_box': [0.62, 0.6, 0.72, 0.7],
}


def clip(op: str) -> Path:
    """The first file (by id) the manifest derives with ``op``, under the data folder.

    Raises:
        AssertionError: the data folder is not named, or the manifest or the folder lacks the clip.
    """
    root = os.environ.get(DATA_ROOT_ENV)
    assert root, (
        f'name the video set V folder with ${DATA_ROOT_ENV} (scripts/datasets/video_set_v.py)'
    )
    files = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))['files']
    found = sorted(
        (f for f in files if f.get('derive', {}).get('op') == op), key=lambda f: str(f['id'])
    )
    assert found, (
        f'the video set V manifest holds no {op} clip: run the derive (video_set_v.py derive)'
    )
    path = Path(root) / found[0]['path']
    assert path.is_file(), f'{path} is missing: run the derive of video set V'
    return path


def _put(local: Path, remote: str) -> None:
    compose('cp', str(local), f'{SERVICE}:{remote}', timeout=600)


@functools.cache
def report(
    op: str, *, mode: str = 'run', kind: str = 'face', style: str = 'blur', two_runs: bool = False
) -> dict[str, Any]:
    """Burn the ``op`` clip in the worker and return the driver's report (cached for the session)."""
    name = f'{op}-{mode}-{kind}-{style}-{int(two_runs)}'
    work = f'{WORK}/{name}'
    compose('exec', '-T', SERVICE, 'mkdir', '-p', work, timeout=60)
    _put(clip(op), f'{work}/clip.mp4')
    request = {
        'clip': f'{work}/clip.mp4',
        'work': work,
        'mode': mode,
        'kind': kind,
        'style': style,
        'interval_s': INTERVAL_S,
        'tracks': [SPAN, LATE_SPAN] if two_runs else [SPAN],
    }
    with tempfile.TemporaryDirectory() as folder:
        local = Path(folder) / 'request.json'
        local.write_text(json.dumps(request), encoding='utf-8')
        _put(local, f'{work}/request.json')
    done = compose(
        'exec', '-T', '-w', '/app', SERVICE, 'python', '-', f'{work}/request.json',
        stdin=DRIVER.read_text(encoding='utf-8'), timeout=BURN_TIMEOUT_S,
    )  # fmt: skip
    lines = [line for line in done.stdout.splitlines() if line.startswith('{')]
    assert lines, f'the burn driver printed no report: {done.stdout[-2000:]} {done.stderr[-2000:]}'
    compose('exec', '-T', SERVICE, 'rm', '-rf', work, timeout=120)
    found: dict[str, Any] = json.loads(lines[-1])
    return found


def seconds(values: list[int], time_base: str) -> list[Fraction]:
    """Times in ticks of ``time_base`` (``'1/15360'``) as exact seconds."""
    tb = Fraction(time_base)
    return [v * tb for v in values]


def one_shift(source: list[Fraction], output: list[Fraction], tolerance: Fraction) -> bool:
    """Whether ``output`` is ``source`` moved by one constant, each within ``tolerance``."""
    if len(source) != len(output) or not source:
        return False
    shift = output[0] - source[0]
    return all(abs(o - s - shift) <= tolerance for s, o in zip(source, output, strict=True))


def copied_indexes(found: dict[str, Any]) -> list[int]:
    """The decode indexes of the packets of the copied parts."""
    return [i for p in found['parts'] if not p['burn'] for i in range(p['first'], p['end'])]

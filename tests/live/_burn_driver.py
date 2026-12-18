"""Inside the media-transcode worker: burn one clip with the product's own job steps and report what came out.

Sent on standard input to ``python -`` in the worker container of the test stack (``tests/live/_burn.py``), with the
path of a request file as its one argument; prints one JSON report on its last line. It runs the job's own
``_make`` (probe, plan, split, burn, join, check, commit) with the real ffmpeg engine of the image, against a store
folder and a scratch folder of its own, and then measures the copy with the same ffmpeg: the plan and the packets of
both files (ffprobe), the MD5 of every decoded frame (``-f framemd5``) and, over the frames that hold a box, the
pixels (``rawvideo`` ``yuv420p``, read with NumPy).

The request names the clip, the subject (``kind``, ``style``), synthetic tracks (each a box moving between two places
over a span, sampled every ``interval_s``) and ``mode``: ``run`` once, or ``resume`` (stopped at its second burned
part, so the first is staged and checkpointed, delivered again with the checkpoint, and compared with an
uninterrupted run).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime as dt
import json
import shutil
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from src.db.repos.outbound_copies import CopyRow
from src.domain.redaction import parse_styles
from src.domain.redaction_track import Sample, TrackSamples
from src.domain.video_burn import (
    BURN_RECIPE,
    CopyPlan,
    Edits,
    FullPlan,
    SegmentPlan,
    decide,
    frame_boxes,
    frame_order,
    output_size,
)
from src.domain.video_codec import VideoFacts
from src.services.library.video import ffmpeg
from src.services.privacy import outbound
from src.services.privacy.video_burn import job
from src.services.privacy.video_burn.probe import BurnRunError
from src.services.privacy.video_burn.run import FfmpegEngine


TIMEOUT_S = 3600.0
PROJECT_KEY = (
    1  # a real key is a positive ``projects.lock_key``; the driver's store folder is its own
)
AUDIO_STRINGS = {'aac': 'mp4a.40.2', 'opus': 'opus', 'flac': 'flac', 'mp3': 'mp4a.6B'}


class FolderStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def reserve_path(self, key: str) -> Path:
        return self._path(key)

    def commit(self, part_key: str, final_key: str) -> None:
        self._path(part_key).replace(self._path(final_key))

    def local_path_for(self, key: str, *, write: bool = False) -> Path:
        del write
        return self.root / key

    def exists(self, key: str) -> bool:
        return (self.root / key).is_file()

    def remote(self, _root: str) -> bool:
        return False

    def fetch(self, key: str, dest_file: Path) -> None:
        raise AssertionError(f'a folder store hands out paths: {key} {dest_file}')

    def delete_prefix(self, prefix: str) -> int:
        target = self.root / prefix
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
        return 0

    def write_atomic(self, key: str, data: bytes) -> None:
        self._path(key).write_bytes(data)

    def stat(self, key: str) -> Any:
        return SimpleNamespace(size=(self.root / key).stat().st_size)


class StopAtSecondBurn(FfmpegEngine):
    """The real engine, stopped (as a cancel would) when its second part starts: the first is staged and listed."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.burns = 0

    def burn(self, *args: Any, **kwargs: Any) -> Path:
        self.burns += 1
        if self.burns > 1:
            raise BurnRunError('cancelled')
        return super().burn(*args, **kwargs)


class CountingEngine(FfmpegEngine):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.burns = 0

    def burn(self, *args: Any, **kwargs: Any) -> Path:
        self.burns += 1
        return super().burn(*args, **kwargs)


def _facts(src: Path, engine: FfmpegEngine) -> VideoFacts:
    """The scan's columns the engine reads, from ffprobe (the test stack holds no scan row for the clip)."""
    loose = VideoFacts(
        'mp4', None, None, None, 8, 'sdr', None, None, 0, None, src.stat().st_size, None
    )
    probe = engine.probe(src, loose)
    f = probe.facts
    if f.codec == 'h264' and f.config is not None:
        string = f'{f.tag}.{f.config.profile_idc:02x}00{f.config.level_idc:02x}'
    elif f.codec == 'hevc':
        string = f'{f.tag}.1.6.L{f.level}.90'
    else:
        string = None
    streams = json.loads(
        ffmpeg.probe(
            ['-show_entries', 'stream=codec_type,codec_name', *ffmpeg.input_args('mp4', src)],
            timeout_s=TIMEOUT_S,
        ).stdout
    )['streams']
    audio = next((s['codec_name'] for s in streams if s['codec_type'] == 'audio'), None)
    return VideoFacts(
        'mp4', f.tag, string, None if audio is None else AUDIO_STRINGS.get(audio, audio), 8, 'sdr',
        f.width, f.height, f.rotation, None, src.stat().st_size, None,
    )  # fmt: skip


def _tracks(request: dict[str, Any]) -> tuple[TrackSamples, ...]:
    step = request['interval_s']
    tracks = []
    for number, spec in enumerate(request['tracks']):
        t0, t1 = spec['span']
        a, b = spec['from_box'], spec['to_box']
        count = round((t1 - t0) / step) + 1
        samples = []
        for n in range(count):
            f = n / max(1, count - 1)
            box = tuple(p + (q - p) * f for p, q in zip(a, b, strict=True))
            samples.append(Sample(t0 + n * step, box))
        tracks.append(TrackSamples(request['kind'], f'synthetic:{number}', tuple(samples)))
    return tuple(tracks)


def _copy(src: Path, facts: VideoFacts, key: outbound.VideoKey, styles: str) -> Any:
    row = CopyRow(
        1, uuid.UUID(int=1), 1, 'video', 1, styles, key.digest, BURN_RECIPE, 'pending', None, None, None,
        dt.datetime.now(dt.UTC), key.stamp, None,
    )  # fmt: skip
    video = {'path': str(src), 'source_state': 'present', 'start_offset_s': 0.0}
    return job._Copy(row, PROJECT_KEY, 'clip', video, facts, key)


def _ctx(resume: dict[str, Any] | None, seen: list[dict[str, Any]]) -> Any:
    async def checkpoint(cursor: dict[str, Any]) -> None:
        seen.append(json.loads(json.dumps(cursor)))

    return SimpleNamespace(
        checkpoint=checkpoint, resume_from=resume, job_id=uuid.uuid4(), cancelled=lambda: False
    )


def _patch(src: Path, scratch: Path) -> None:
    @contextlib.asynccontextmanager
    async def source_file(store: Any, path: str, source_state: str) -> AsyncIterator[Path]:
        yield src

    @contextlib.asynccontextmanager
    async def scratch_folder(kind: str) -> AsyncIterator[Path]:
        folder = scratch / uuid.uuid4().hex
        folder.mkdir(parents=True)
        try:
            yield folder
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    job.source_file = source_file
    job.scratch_folder = scratch_folder


def _make(
    engine: FfmpegEngine, store: FolderStore, copy: Any, resume: Any, seen: list[Any]
) -> tuple[Any, float]:
    started = time.monotonic()
    made = asyncio.run(job._make(_ctx(resume, seen), engine, store, copy))
    return made, time.monotonic() - started


def _packets(probe: Any) -> dict[str, Any]:
    def rows(packets: Any) -> list[list[Any]]:
        return [[p.pts, p.dts, p.duration, p.key, p.hash, list(p.units)] for p in packets]

    return {
        'video_tb': str(probe.facts.time_base),
        'audio_tb': None if probe.audio_tb is None else str(probe.audio_tb),
        'video': rows(probe.video),
        'audio': rows(probe.audio),
        'sets': [[s.hex() for s in p.sets] for p in probe.video],
        'config_sets': []
        if probe.facts.config is None
        else sorted(s.hex() for s in probe.facts.config.parameter_sets),
        'start_s': probe.start_s,
    }


def _framemd5(path: Path, work: Path, name: str) -> list[str]:
    out = work / f'{name}.framemd5'
    argv = ['-y', *ffmpeg.input_args('mp4', path), '-map', '0:v:0', '-f', 'framemd5', str(out)]
    if not ffmpeg.run(argv, timeout_s=TIMEOUT_S).ok:
        raise RuntimeError(f'framemd5 of {name} failed')
    return [
        line.rsplit(',', 1)[1].strip()
        for line in out.read_text().splitlines()
        if line and line[0] != '#'
    ]


def _frames(
    path: Path, work: Path, name: str, start_s: float, count: int, size: tuple[int, int]
) -> np.ndarray:
    out = work / f'{name}.yuv'
    argv = [
        '-y', '-ss', f'{max(0.0, start_s):.6f}', *ffmpeg.input_args('mp4', path), '-map', '0:v:0',
        '-frames:v', str(count), '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', str(out),
    ]  # fmt: skip
    if not ffmpeg.run(argv, timeout_s=TIMEOUT_S).ok:
        raise RuntimeError(f'raw frames of {name} failed')
    w, h = size
    data = np.fromfile(out, dtype=np.uint8)
    out.unlink()
    frame = w * h * 3 // 2
    return data[: (data.size // frame) * frame].reshape(-1, frame)[:, : w * h].reshape(-1, h, w)


def _laplacian_var(y: np.ndarray) -> float:
    f = y.astype(np.float64)
    lap = -4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
    return float(lap.var()) if lap.size else 0.0


def _pixels(
    src: Path, out: Path, work: Path, probe: Any, boxes: dict[int, list[Any]], burned: set[int]
) -> dict[str, Any]:
    """Over the frames from the first to the last that holds a box: the fill of a cover, the blur's kept detail,
    PSNR outside the boxes on re-encoded frames, and bit-equal frames elsewhere."""
    times = probe.times
    first, last = min(boxes), max(boxes)
    size = output_size(probe.facts)
    count = last - first + 1
    a = _frames(src, work, 'src', times[first], count, size)
    b = _frames(out, work, 'out', times[first], count, size)
    stats: dict[str, Any] = {'frames': [int(a.shape[0]), int(b.shape[0]), count], 'cover_max_dev': 0,
                             'blur_kept_max': 0.0, 'blur_unchanged': 0, 'psnr_min': None, 'copied_unequal': 0}  # fmt: skip
    for i in range(min(a.shape[0], b.shape[0])):
        index = first + i
        mask = np.zeros(a.shape[1:], dtype=bool)
        for found in boxes.get(index, []):
            r = found.rect
            mask[r.y1 : r.y2, r.x1 : r.x2] = True
            sa, sb = a[i, r.y1 : r.y2, r.x1 : r.x2], b[i, r.y1 : r.y2, r.x1 : r.x2]
            if r.style == 'cover':
                dev = np.abs(sb.astype(int) - 16)
                if int(dev.max()) > stats['cover_max_dev']:
                    y, x = np.unravel_index(int(dev.argmax()), dev.shape)
                    stats['cover_max_dev'] = int(dev.max())
                    stats['cover_worst'] = {
                        'frame': index,
                        'edge_px': int(min(x, y, dev.shape[1] - 1 - x, dev.shape[0] - 1 - y)),
                    }
            else:
                base = _laplacian_var(sa)
                kept = _laplacian_var(sb) / base if base > 0 else 0.0
                stats['blur_kept_max'] = max(stats['blur_kept_max'], kept)
                stats['blur_unchanged'] += int(np.array_equal(sa, sb))
        if index in burned:
            diff = (a[i].astype(np.float64) - b[i].astype(np.float64))[~mask]
            mse = float((diff**2).mean()) if diff.size else 0.0
            psnr = 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)
            stats['psnr_min'] = psnr if stats['psnr_min'] is None else min(stats['psnr_min'], psnr)
        elif not boxes.get(index) and not np.array_equal(a[i], b[i]):
            stats['copied_unequal'] += 1
    return stats


def main(request_path: str) -> None:
    request = json.loads(Path(request_path).read_text())
    src, work = Path(request['clip']), Path(request['work'])
    work.mkdir(parents=True, exist_ok=True)
    _patch(src, work / 'scratch')
    deadline = time.monotonic() + TIMEOUT_S
    engine = CountingEngine(nvdec=True, deadline=deadline, cancelled=lambda: False)
    facts = _facts(src, engine)
    styles = f'face={"hide" if request["style"] == "cover" else "blur"};plate=show'
    if request['kind'] == 'plate':
        styles = f'face=show;plate={"hide" if request["style"] == "cover" else "blur"}'
    tracks = _tracks(request)
    key = outbound.VideoKey('0' * 64, '0' * 64, tracks, request['interval_s'])
    copy = _copy(src, facts, key, styles)
    report: dict[str, Any] = {'clip': request['clip']}
    if request['mode'] == 'resume':
        stopped = StopAtSecondBurn(nvdec=True, deadline=deadline, cancelled=lambda: False)
        seen: list[Any] = []
        store = FolderStore(work / 'store_resume')
        with contextlib.suppress(BurnRunError):
            _make(stopped, store, copy, None, seen)
        report['checkpoint'] = seen[-1] if seen else None
        made, _ = _make(engine, store, copy, seen[-1] if seen else None, [])
        report['burns_after_resume'] = engine.burns
        resumed = (store.root / copy.final).read_bytes()
        whole_store = FolderStore(work / 'store_whole')
        whole = CountingEngine(nvdec=True, deadline=deadline, cancelled=lambda: False)
        _make(whole, whole_store, copy, None, [])
        report['burns_whole'] = whole.burns
        report['same_bytes'] = resumed == (whole_store.root / copy.final).read_bytes()
        report['method'] = made.method
        print(json.dumps(report))
        return
    store = FolderStore(work / 'store')
    made, seconds = _make(engine, store, copy, None, [])
    out = store.root / copy.final
    source, burned_probe = engine.probe(src, facts), engine.probe(out, facts)
    width, height = output_size(source.facts)
    boxes = frame_boxes(
        tracks, parse_styles(styles).by_kind(), key.interval_s, source.times, width, height
    )
    plan = decide(source.facts, source.video, Edits(0.0), frozenset(boxes))
    burned: set[int] = set(range(len(source.video)))
    if isinstance(plan, SegmentPlan):
        order = frame_order(source.video)
        frame_of = {packet: frame for frame, packet in enumerate(order)}
        burned = {frame_of[k] for p in plan.parts if p.burn for k in range(p.first, p.end)}
    elif isinstance(plan, CopyPlan):
        burned = set()
    copied = sorted(set(range(len(source.video))) - burned)
    md5_src, md5_out = _framemd5(src, work, 'src'), _framemd5(out, work, 'out')
    report.update(
        method=made.method, fallback=made.fallback, seconds=seconds, timings_s=made.timings_s,
        planned=None if not isinstance(plan, FullPlan) else plan.fallback,
        parts=[dataclasses.asdict(p) for p in plan.parts] if isinstance(plan, SegmentPlan) else [],
        source=_packets(source), output=_packets(burned_probe),
        frames=[len(md5_src), len(md5_out)],
        copied_md5_unequal=sum(1 for i in copied if i < len(md5_out) and md5_src[i] != md5_out[i]),
        pixels=_pixels(src, out, work, source, boxes, burned) if boxes else None,
    )  # fmt: skip
    print(json.dumps(report))


if __name__ == '__main__':
    main(sys.argv[1])

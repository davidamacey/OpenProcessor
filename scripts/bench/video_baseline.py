"""MS14: the baseline the video engine's speed bars are ratios to (chapter 14).

Four measurements on this host in one quiet window, three repetitions each:

* the photo engine's ingest-plan rate (``op-fe-loadgen engine`` at 32 photos in flight on
  ``coco_bench_2000``, the row of the native-engine comparison);
* ffmpeg's NVDEC decode-only rate per codec class of set V, all frames and key frames only;
* the same decode with **all NVDEC engines of one card at once**: ``NVDEC_ENGINES_PER_CARD`` ffmpeg
  processes on the card, the aggregate frames per second (the A6000 has two engines; this is the ceiling the
  video engine's share bar reads, per codec class and card);
* today's transcode speed on three files (the product's own argument list, ``hls_argv``).

Run by the coordinator under ``oplock.sh exclusive`` on GPU 2, never by a lane. Every ffmpeg run is
the product's jellyfin-ffmpeg (``/opt/ffmpeg/ffmpeg`` of the media image), never ``/usr/bin/ffmpeg``;
``ffmpeg -version`` is recorded in the JSON. A run whose load average (1 minute) is above 24 at
its start or end is marked void.

Docs read: ffmpeg.html (``-benchmark``: "Shows real, system and user time used and maximum memory
consumption", the ``bench:`` line; ``-hwaccel``, ``-stats``), ffmpeg-codecs.html (``skip_frame``:
``nokey`` discards all frames except keyframes), ffmpeg-formats.html (``null`` muxer), and the
FFmpeg HWAccelIntro wiki (NVDEC: ``-hwaccel cuda -hwaccel_output_format cuda``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from scripts.bench.host_pressure import pressure_io
from src.domain.video_codec import VideoFacts
from src.services.library.video import transcode


LOAD_VOID_ABOVE: Final = 24.0
REPETITIONS: Final = 3
IN_FLIGHT: Final = 32
PHOTO_SET: Final = 'coco_bench_2000'
NVDEC_ENGINES_PER_CARD: Final = 2
FORBIDDEN_GPU: Final = 1
DECODE_TIMEOUT_S: Final = 900.0
LOADGEN_TIMEOUT_S: Final = 600.0
#: The default log level keeps the stats line and the ``bench:`` lines on stderr.
_BASE: Final = ('-nostdin', '-hide_banner', '-benchmark')
_STATS: Final = re.compile(r'frame=\s*(\d+)\b.*?speed=\s*([0-9.]+)x')
_RTIME: Final = re.compile(r'bench: utime=\S+ stime=\S+ rtime=([0-9.]+)s')


@dataclass(frozen=True)
class FfmpegRun:
    """What one ffmpeg run reports: frames written, wall seconds (``rtime``) and ``speed=``."""

    frames: int
    wall_s: float
    speed: float


def parse_ffmpeg(stderr: str) -> FfmpegRun:
    """The last ``frame=`` stats line and the ``bench: ... rtime=`` line of ``-benchmark``.

    Raises:
        ValueError: no ``frame=`` line, or no ``rtime`` (ffmpeg did not finish).
    """
    stats = _STATS.findall(stderr.replace('\r', '\n'))
    if not stats:
        raise ValueError('ffmpeg wrote no frame= line')
    rtime = _RTIME.findall(stderr)
    if not rtime:
        raise ValueError('ffmpeg wrote no bench: rtime= line')
    return FfmpegRun(frames=int(stats[-1][0]), wall_s=float(rtime[-1]), speed=float(stats[-1][1]))


def load_void(start: float, end: float) -> bool:
    """A run measured while the 1-minute load was above 24 at either end proves nothing."""
    return max(start, end) > LOAD_VOID_ABOVE


def decode_argv(binary: str, src: Path, *, key_only: bool) -> list[str]:
    """NVDEC decode to the null muxer. ``skip_frame`` is a decoder option, so it precedes ``-i``."""
    skip = ['-skip_frame', 'nokey'] if key_only else []
    return [
        binary, *_BASE,
        '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
        *skip, '-i', str(src), '-f', 'null', '-',
    ]  # fmt: skip


def parallel_decode_runs(
    binary: str, src: Path, gpu: int, *, processes: int = NVDEC_ENGINES_PER_CARD
) -> list[tuple[dict[str, str], list[str]]]:
    """One ``(env, argv)`` per process: ``processes`` identical all-frame decodes pinned to one card.

    The card is chosen with ``CUDA_VISIBLE_DEVICES``, so every process sees it as device 0 and the
    driver spreads them over the card's NVDEC engines.

    Raises:
        ValueError: the card is GPU 1 (never used on this host), or ``processes`` is below one.
    """
    if gpu == FORBIDDEN_GPU:
        raise ValueError(f'GPU {FORBIDDEN_GPU} is never used for this measurement')
    if processes < 1:
        raise ValueError('at least one process')
    env = {'CUDA_VISIBLE_DEVICES': str(gpu)}
    return [(dict(env), decode_argv(binary, src, key_only=False)) for _ in range(processes)]


def transcode_argv(binary: str, facts: VideoFacts, src: Path, out_dir: Path) -> list[str]:
    """Today's transcode: the product's ``hls_argv`` with NVDEC proven, behind the bench flags."""
    return [binary, *_BASE, *transcode.hls_argv(facts, src, out_dir, True)]


def loadgen_argv(
    *,
    loadgen: str,
    url: str,
    list_file: Path,
    plan_file: Path,
    stats_url: str,
    gpu_bus_id: str,
    out: Path,
    warmup_s: float = 5.0,
    window_s: float = 20.0,
) -> list[str]:
    """The ``op-fe-loadgen engine`` row of the ledger's ingest-plan rows (flags as in
    ``scripts/bench/frame_engine_hold.sh``'s ``engine_row``)."""
    return [
        loadgen, 'engine', '--url', url, '--list', str(list_file), '--plan-file', str(plan_file),
        '--in-flight', str(IN_FLIGHT), '--warmup-s', str(warmup_s), '--window-s', str(window_s),
        '--label', f'ms14:ingest:{PHOTO_SET}:{IN_FLIGHT}', '--out', str(out),
        '--stats-url', stats_url, '--gpu-bus-id', gpu_bus_id,
    ]  # fmt: skip


def photo_rate(rows_jsonl: str) -> float:
    """``photos_per_s`` of the last row of the loadgen's ``--out`` file.

    Raises:
        ValueError: no row, or the row counted failed photos.
    """
    rows = [json.loads(line) for line in rows_jsonl.splitlines() if line.strip()]
    if not rows:
        raise ValueError('the load generator wrote no row')
    if rows[-1]['failed']:
        raise ValueError(f'the row had {rows[-1]["failed"]} failed photos')
    return float(rows[-1]['photos_per_s'])


def run_ffmpeg(argv: list[str], timeout_s: float = DECODE_TIMEOUT_S) -> FfmpegRun:
    """Run one bounded ffmpeg command and parse its stderr."""
    done = subprocess.run(  # nosec B603  fixed argv, no shell
        argv,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    if done.returncode:
        raise RuntimeError(f'ffmpeg exited {done.returncode}: {done.stderr[-300:]}')
    return parse_ffmpeg(done.stderr)


def run_parallel(
    runs: list[tuple[dict[str, str], list[str]]], timeout_s: float = DECODE_TIMEOUT_S
) -> float:
    """Start every command at once; the aggregate frames per second: all frames over the longest wall time.

    Raises:
        RuntimeError: a process exited non-zero (the others are waited for first, none is left running).
        subprocess.TimeoutExpired: a process outlived ``timeout_s`` (all are killed, then it is raised).
    """
    procs = [
        subprocess.Popen(  # nosec B603  fixed argv, no shell
            argv,
            env={**os.environ, **extra},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        for extra, argv in runs
    ]
    started = time.monotonic()
    results: list[tuple[int, str]] = []
    try:
        for proc in procs:
            _, err = proc.communicate(timeout=max(1.0, timeout_s - (time.monotonic() - started)))
            results.append((proc.returncode, err))
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    for code, err in results:
        if code:
            raise RuntimeError(f'ffmpeg exited {code}: {err[-300:]}')
    parsed = [parse_ffmpeg(err) for _, err in results]
    return sum(r.frames for r in parsed) / max(r.wall_s for r in parsed)


def ffmpeg_version(binary: str) -> str:
    """The first line of ``ffmpeg -version`` (recorded in the JSON)."""
    done = subprocess.run(  # nosec B603  fixed argv, no shell
        [binary, '-version'], capture_output=True, text=True, timeout=30, check=False
    )
    return done.stdout.splitlines()[0] if done.stdout else ''


def timed(measure: Any) -> dict[str, Any]:
    """One repetition: the 1-minute load before and after, void when above 24."""
    start = os.getloadavg()[0]
    result = measure()
    end = os.getloadavg()[0]
    return {'result': result, 'load_start': start, 'load_end': end, 'void': load_void(start, end)}


def summary(reps: list[dict[str, Any]]) -> dict[str, Any]:
    """The median of the repetitions that are not void, and how many of each there were."""
    good = sorted(r['result'] for r in reps if not r['void'])
    mid = good[len(good) // 2] if len(good) % 2 else None
    if good and mid is None:
        mid = (good[len(good) // 2 - 1] + good[len(good) // 2]) / 2
    return {'median': mid, 'runs': len(good), 'void': len(reps) - len(good)}


def clip_spec(text: str) -> tuple[str, Path]:
    """``CLASS=PATH``: a codec class of set V and one clip of it."""
    name, sep, path = text.partition('=')
    if not sep or not name or not path:
        raise ValueError(f'expected CLASS=PATH, got {text!r}')
    return name, Path(path)


def read_transcode_facts(path: Path) -> list[tuple[Path, VideoFacts]]:
    """A JSON list of ``{"path": ..., <the VideoFacts columns>}``: the scan's facts of each file."""
    out = []
    for entry in json.loads(path.read_text()):
        src = Path(entry.pop('path'))
        out.append((src, VideoFacts(**entry)))
    return out


def ledger_line(report: dict[str, Any]) -> str:
    """The one line for ``artifacts_local/LEDGER.md``."""
    parts = [f'MS14 baseline {report["date"]}:']
    voids = 0
    photo = report['photo']['ingest_photos_per_s']
    voids += photo['void']
    parts.append(f'ingest plan {photo["median"]} photos/s at {IN_FLIGHT} in flight on {PHOTO_SET};')
    for name, clips in report['decode'].items():
        for path, kinds in clips.items():
            voids += kinds['all']['void'] + kinds['key']['void']
            parts.append(
                f'{name} {Path(path).name} all {kinds["all"]["median"]} '
                f'key {kinds["key"]["median"]} frames/s;'
            )
    for path, speed in report['transcode'].items():
        voids += speed['void']
        parts.append(f'transcode {Path(path).name} {speed["median"]}x;')
    for name, clips in report.get('decode_parallel', {}).items():
        for path, cards in clips.items():
            for gpu, row in cards.items():
                voids += row['void']
                parts.append(
                    f'{name} {Path(path).name} gpu {gpu} x{NVDEC_ENGINES_PER_CARD} {row["median"]} frames/s;'
                )
    parts.append(f'{voids} void run(s).')
    return ' '.join(parts)


def _repeat(measure: Any) -> dict[str, Any]:
    reps = [timed(measure) for _ in range(REPETITIONS)]
    return {'reps': reps, **summary(reps)}


def _decode(binary: str, src: Path, *, key_only: bool) -> dict[str, Any]:
    def rate() -> float:
        run = run_ffmpeg(decode_argv(binary, src, key_only=key_only))
        return run.frames / run.wall_s

    return _repeat(rate)


def _decode_parallel(binary: str, src: Path, gpu: int) -> dict[str, Any]:
    runs = parallel_decode_runs(binary, src, gpu)
    return _repeat(lambda: run_parallel(runs))


def _transcode(binary: str, facts: VideoFacts, src: Path, workdir: Path) -> dict[str, Any]:
    def speed() -> float:
        with tempfile.TemporaryDirectory(dir=workdir) as out:
            return run_ffmpeg(transcode_argv(binary, facts, src, Path(out))).speed

    return _repeat(speed)


def _photo(args: argparse.Namespace, out: Path) -> dict[str, Any]:
    argv = loadgen_argv(
        loadgen=args.loadgen, url=args.engine_url, list_file=args.list, plan_file=args.plan_file,
        stats_url=args.stats_url, gpu_bus_id=args.gpu_bus_id, out=out,
    )  # fmt: skip

    def rate() -> float:
        subprocess.run(  # nosec B603  fixed argv, no shell
            argv, timeout=LOADGEN_TIMEOUT_S, check=True, stdin=subprocess.DEVNULL
        )
        return photo_rate(out.read_text())

    return {'ingest_photos_per_s': _repeat(rate)}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0] if __doc__ else None)
    p.add_argument('--ffmpeg', default='/opt/ffmpeg/ffmpeg', help="the product's jellyfin-ffmpeg")
    p.add_argument('--clip', action='append', default=[], type=str, metavar='CLASS=PATH',
                   help='one clip of a codec class of set V (repeat; several per class allowed)')  # fmt: skip
    p.add_argument('--transcode-facts', type=Path, required=True,
                   help='JSON list: path + VideoFacts columns of the three transcode files')  # fmt: skip
    p.add_argument('--loadgen', default='native/target/release/op-fe-loadgen')
    p.add_argument('--engine-url', default='127.0.0.1:4621')
    p.add_argument('--stats-url', default='127.0.0.1:4620')
    p.add_argument('--list', type=Path, required=True, help=f'the photo list of {PHOTO_SET}')
    p.add_argument('--plan-file', type=Path, required=True, help='the ingest plan JSON')
    p.add_argument('--gpu-bus-id', required=True)
    p.add_argument('--parallel-gpu', action='append', default=[], type=int, metavar='N',
                   help=f'also decode every --clip with {NVDEC_ENGINES_PER_CARD} processes at once on card N '
                        '(repeat per card; never 1)')  # fmt: skip
    p.add_argument('--workdir', type=Path, required=True, help='scratch folder (transcode output)')
    p.add_argument(
        '--out', type=Path, default=Path('artifacts_local/reports/ch14/ms14_baseline.json')
    )
    p.add_argument('--dry-run', action='store_true', help='print the commands, run nothing')
    return p


def _dry_run(
    args: argparse.Namespace, clips: list[tuple[str, Path]], files: list[tuple[Path, VideoFacts]]
) -> None:
    rows = [loadgen_argv(loadgen=args.loadgen, url=args.engine_url, list_file=args.list,
                         plan_file=args.plan_file, stats_url=args.stats_url,
                         gpu_bus_id=args.gpu_bus_id, out=args.workdir / 'loadgen.jsonl')]  # fmt: skip
    for _, src in clips:
        rows += [decode_argv(args.ffmpeg, src, key_only=k) for k in (False, True)]
    rows += [transcode_argv(args.ffmpeg, f, src, args.workdir / 'hls') for src, f in files]
    for _, src in clips:
        for gpu in args.parallel_gpu:
            rows += [
                [f'{k}={v}' for k, v in env.items()] + argv
                for env, argv in parallel_decode_runs(args.ffmpeg, src, gpu)
            ]
    for argv in rows:
        print(' '.join(argv))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if FORBIDDEN_GPU in args.parallel_gpu:
        raise SystemExit(f'--parallel-gpu: GPU {FORBIDDEN_GPU} is never used on this host')
    clips = [clip_spec(text) for text in args.clip]
    files = read_transcode_facts(args.transcode_facts)
    if args.dry_run:
        _dry_run(args, clips, files)
        return 0
    args.workdir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        'date': time.strftime('%Y-%m-%d'),
        'ffmpeg': {'binary': args.ffmpeg, 'version': ffmpeg_version(args.ffmpeg)},
        'host': {'load_avg': os.getloadavg(), 'cpus': os.cpu_count(), 'io_pressure_us': pressure_io()},
        'photo': _photo(args, args.workdir / 'loadgen.jsonl'),
        'decode': {},
        'decode_parallel': {},
        'transcode': {},
    }  # fmt: skip
    for name, src in clips:
        report['decode'].setdefault(name, {})[str(src)] = {
            'all': _decode(args.ffmpeg, src, key_only=False),
            'key': _decode(args.ffmpeg, src, key_only=True),
        }
    for name, src in clips:
        for gpu in args.parallel_gpu:
            report['decode_parallel'].setdefault(name, {}).setdefault(str(src), {})[str(gpu)] = (
                _decode_parallel(args.ffmpeg, src, gpu)
            )
    for src, facts in files:
        report['transcode'][str(src)] = {
            **_transcode(args.ffmpeg, facts, src, args.workdir),
            'facts': asdict(facts),
        }
    report['host']['io_pressure_us_end'] = pressure_io()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(ledger_line(report))
    return 0


if __name__ == '__main__':
    sys.exit(main())

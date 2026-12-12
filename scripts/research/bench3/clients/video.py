"""L4 client: video hours per wall hour through one ``op.video_engine.v1`` engine.

Runs the clips of a list through the engine at ``--url``, ``--slots`` at a time, each as one ``Analyse`` stream read to
its last window. The value is the summed duration of the clips that completed over the wall time of the whole run
(higher is better). A refusal, a stream error or a clip that never completed is an error, not a smaller number. The
same list, slot count and sampling flags go to B's DeepStream engine and to C's, so only the address differs. B's
figures are private (plan 05 section 5.6); the wrapper does not know that, ``rules.is_private`` does.

The clip list is a JSON array of ``{"path", "duration_s", "frame_rate", "rotation_deg"}`` with paths as the engines see
them (the ``/bench-data`` mount of the bed overlay).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from scripts.research.bench3.clients import common
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.clients.video_engine import VideoEngineClient, VideoEngineError, state_default_tasks


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

UNIT = 'video hours per wall hour'


class Analyser(Protocol):
    """The one call of ``VideoEngineClient`` this client uses (a fake has the same shape)."""

    def analyse(
        self, url: str, request: pb.AnalyseRequest, *, event_wait_s: float
    ) -> AsyncGenerator[pb.AnalyseEvent, None]: ...


EVENT_WAIT_S = 120.0


@dataclass(frozen=True)
class ClipResult:
    path: str
    duration_s: float
    windows: int
    frames_decoded: int


def request_for(clip: dict[str, Any], args: argparse.Namespace, ref: str) -> pb.AnalyseRequest:
    """The request for one clip. It states the default tasks (the object detector on every clip), which the Rust
    engine needs and the DeepStream engine's fixed set ignores, so both are asked for the same work."""
    request = pb.AnalyseRequest(
        video_ref=ref,
        path=clip['path'],
        duration_s=float(clip['duration_s']),
        frame_rate=float(clip.get('frame_rate', 0.0)),
        rotation_deg=int(clip.get('rotation_deg', 0)),
        sample_every_s=args.sample_every_s,
        max_stills=args.max_stills,
        want_faces=args.want_faces,
        classes=args.classes,
    )
    state_default_tasks(request)
    return request


async def analyse_clip(
    api: Analyser, url: str, clip: dict[str, Any], args: argparse.Namespace, ref: str
) -> ClipResult:
    windows = 0
    frames = 0
    done = False
    async with contextlib.aclosing(
        api.analyse(url, request_for(clip, args, ref), event_wait_s=EVENT_WAIT_S)
    ) as events:
        async for event in events:
            kind = event.WhichOneof('event')
            if kind == 'refusal':
                raise common.ClientError(f'{clip["path"]}: refused ({event.refusal.detail})')
            if kind == 'window_end':
                windows += 1
                frames += int(event.window_end.counters.frames_decoded)
                done = done or event.window_end.done
    if not done:
        raise common.ClientError(f'{clip["path"]}: the stream ended before its last window')
    return ClipResult(clip['path'], float(clip['duration_s']), windows, frames)


async def run_clips(
    api: Analyser,
    url: str,
    clips: list[dict[str, Any]],
    args: argparse.Namespace,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[float, list[ClipResult]]:
    """``(wall seconds, results)`` of every clip run ``args.slots`` at a time; the first error cancels the rest."""
    gate = asyncio.Semaphore(args.slots)
    results: list[ClipResult] = []

    async def one(i: int, clip: dict[str, Any]) -> None:
        async with gate:
            results.append(await analyse_clip(api, url, clip, args, f'b3-{i}'))

    started = clock()
    try:
        async with asyncio.TaskGroup() as group:
            for i, clip in enumerate(clips):
                group.create_task(one(i, clip))
    except* (common.ClientError, VideoEngineError) as eg:
        raise common.ClientError('; '.join(str(e) for e in eg.exceptions)) from None
    return clock() - started, results


def hours_per_hour(wall_s: float, results: list[ClipResult]) -> float:
    if wall_s <= 0 or not results:
        raise common.ClientError('no clip completed')
    return sum(r.duration_s for r in results) / wall_s


async def _main(args: argparse.Namespace) -> int:
    clips = json.loads(args.clips.read_text())
    api = VideoEngineClient((args.url,))
    try:
        wall, results = await run_clips(api, args.url, clips, args)
    except common.ClientError as exc:
        print(f'video client: {exc}', file=sys.stderr)
        return 1
    finally:
        await api.close()
    raw = {
        'clips': len(results),
        'slots': args.slots,
        'wall_s': wall,
        'video_s': sum(r.duration_s for r in results),
        'frames_decoded': sum(r.frames_decoded for r in results),
        'windows': sum(r.windows for r in results),
    }
    common.emit(hours_per_hour(wall, results), UNIT, raw)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--url', required=True, help='host:port of the engine')
    ap.add_argument('--clips', type=Path, required=True)
    ap.add_argument('--slots', type=int, required=True)
    ap.add_argument('--sample-every-s', type=float, default=1.0)
    ap.add_argument('--max-stills', type=int, default=0)
    ap.add_argument('--want-faces', action='store_true')
    ap.add_argument('--classes', nargs='*', default=[])
    args = ap.parse_args(argv)
    if args.slots < 1:
        print('video client: --slots must be at least 1', file=sys.stderr)
        return 2
    return asyncio.run(_main(args))


if __name__ == '__main__':
    raise SystemExit(main())

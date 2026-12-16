"""Run RV2: how often to sample video frames for moment search (chapter 14). Research script, ships no product code.

Question: what is the cheapest way to pick the frames of a video that finds a moment as well as the best way, for both
core encoders (PE and MobileCLIP)? Every frame of set V is extracted at 4 fps by the product ffmpeg, ingested as a
photo into one library per encoder, and the library's own text search ranks them. Each arm is a subset of those frames;
a subset ranks exactly as it would in a library that held only those frames (a frame's score does not depend on the
others), so one ingest per encoder scores every arm.

Subcommands, in order (the work folder is on the NAS; only a staged copy of the frames sits on the NVMe source root):

    extract    4 fps frames + key frame times per clip (product ffmpeg), durations
    shots      TransNetV2 shot boundaries per clip (a venv under the work folder; the model's own CLI)
    stage      copy the frames to the API's source root;  unstage  removes that copy
    ingest     create the library project, bulk-ingest the frames as photos, write the frame table
    collect    the 63 queries (deep ranked lists) and the similarity rows of the 2 s samples
    score      arms x metrics -> results JSON and the table
    poster-prepare / poster-score   the poster rule, 40 blind pairs judged by eye

Folders come from the environment (no default points at a real place): RV2_SET_V (set V), RV2_WORK (run folder; holds
`work/`, `venv/` for TransNetV2 and `shim/ffmpeg`), RV2_FFMPEG (the product ffmpeg), RV2_STAGE_HOST (a folder inside
the API's source root, seen there as /data/source/rv-sampling-frames).

Pure helpers (arms, ranking, metrics) use the standard library only and are unit-tested; the API and the ffmpeg
calls sit in the subcommands.

Docs read for this run: FFmpeg `fps`, `scale`, `metadata` filters and the `-skip_frame` decoder option (ffmpeg-filters,
ffmpeg-codecs, 8.1); the TransNetV2 paper (arXiv 2008.04838) and the `transnetv2-pytorch` 1.0.5 README (MIT, CLI);
the stack's OpenAPI (`/curation/projects`, `/ingest/bulk`, `/ingest/path_lookup`, `/library/search`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.config.curation import CURATION_PREFIX


SET_V: Final = Path(os.environ.get('RV2_SET_V', 'video_set_v'))
WORK: Final = Path(os.environ.get('RV2_WORK', 'rv2_work')) / 'work'
FFMPEG: Final = os.environ.get('RV2_FFMPEG', 'ffmpeg')
FFPROBE: Final = 'ffprobe'
API: Final = 'http://127.0.0.1:5303'
PREFIX: Final = CURATION_PREFIX.rstrip('/')
STAGE_HOST: Final = Path(os.environ.get('RV2_STAGE_HOST', 'rv-sampling-frames'))
STAGE_CONTAINER: Final = '/data/source/rv-sampling-frames'
LIBRARY_FOLDER: Final = 'source/source_root/rv-sampling-frames'  # how the library names that folder (photo detail `folder`)

FPS: Final = 4  # the densest grid; every arm is a subset of it
MAX_SIDE: Final = 448  # the encoders resize to 336 (PE) and 256 (MobileCLIP); never upscaled
JPEG_Q: Final = 6
SLACK_S: Final = 2.0  # time-in-span slack of the gate's moments row
TOP_VIDEOS: Final = 10
BASE_STEP_S: Final = 2.0  # uniform step under the scene arms
SCENE_SHARES: Final = (
    0.05,
    0.10,
    0.20,
)  # share of 2 s intervals the three scene thresholds fire on
CAPS: Final = (
    50,
    100,
    200,
    400,
)  # MAX_FRAMES_PER_VIDEO candidates, on the uniform arm the bar picks
CAP_BASE_S: Final = 4.0
UNIFORM_STEPS_S: Final = (0.5, 1.0, 2.0, 4.0)  # the card's arms
EXTRA_STEPS_S: Final = (8.0, 16.0)  # beyond the card: where the recall curve falls
OFFSET_STEPS_S: Final = (2.0, 4.0)  # sampled OFFSET_S late, off the judged grid
OFFSET_S: Final = (
    1.0  # off the judged 2 s grid, to test that the truth's grid does not favour the arm
)
SHOT_UNIFORM_S: Final = 4.0
SEED: Final = 14
FFMPEG_TIMEOUT_S: Final = 1800
FILMS: Final = {
    'sintel_1080p': 'films/Sintel.2010.1080p.mkv',
    'tos_720p': 'films/tears_of_steel_720p.mov',
    'netflix_chimera': 'netflix/Chimera_DCI4k2398p_HDR_P3PQ.mp4',
    'netflix_meridian': 'netflix/Meridian_UHD4k5994_HDR_P3PQ.mp4',
}
SCALE: Final = f"scale='trunc(min(1,{MAX_SIDE}/max(iw,ih))*iw/2)*2':'trunc(min(1,{MAX_SIDE}/max(iw,ih))*ih/2)*2'"


# --- clip registry and paths -----------------------------------------------------------------------------------


def clip_sources() -> dict[str, Path]:
    """Every clip of set V that has judged truth: the Commons clips and the four long films."""
    found = {p.name.split('.')[0]: p for p in sorted((SET_V / 'commons').iterdir())}
    found.update({name: SET_V / rel for name, rel in FILMS.items()})
    return found


def frames_dir(clip: str) -> Path:
    return WORK / 'frames' / clip


def frame_name(k: int) -> str:
    return f'{k:05d}.jpg'


def frame_time(k: int) -> float:
    return k / FPS


def run(
    cmd: list[str], *, timeout: int = FFMPEG_TIMEOUT_S, **kw: Any
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603  fixed argv, no shell
        cmd, check=True, capture_output=True, text=True, timeout=timeout, **kw
    )


# --- extract ---------------------------------------------------------------------------------------------------


def probe_duration(src: Path) -> float:
    out = run(
        [FFPROBE, '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(src)],
        timeout=60,
    )
    return float(out.stdout.strip())


def probe_keyframe_times(src: Path) -> list[float]:
    """Presentation times of the key frames (`-skip_frame nokey` decodes only those)."""
    out = run(
        [FFPROBE, '-v', 'error', '-skip_frame', 'nokey', '-select_streams', 'v:0', '-show_entries',
         'frame=pts_time', '-of', 'csv=p=0', str(src)],
        timeout=FFMPEG_TIMEOUT_S,
    )  # fmt: skip
    return sorted(float(x.split(',')[0]) for x in out.stdout.split() if x and x[0].isdigit())


def extract_clip(clip: str, src: Path) -> dict[str, Any]:
    out = frames_dir(clip)
    meta_path = out / 'meta.json'
    if meta_path.exists():
        cached: dict[str, Any] = json.loads(meta_path.read_text())
        return cached
    tmp = out.with_name(clip + '.part')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    run(
        ['nice', '-n', '19', FFMPEG, '-v', 'error', '-nostdin', '-i', str(src), '-an', '-sn', '-dn',
         '-vf', f'fps={FPS},{SCALE}', '-q:v', str(JPEG_Q), '-start_number', '0', str(tmp / '%05d.jpg')]
    )  # fmt: skip
    n = len(list(tmp.glob('*.jpg')))
    meta = {
        'clip': clip,
        'duration_s': probe_duration(src),
        'n_frames': n,
        'bytes': sum(p.stat().st_size for p in tmp.glob('*.jpg')),
    }
    (tmp / 'meta.json').write_text(json.dumps(meta))
    tmp.rename(out)
    return meta


def cmd_extract(args: argparse.Namespace) -> None:
    clips = clip_sources()
    (WORK / 'frames').mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_clip, c, s): c for c, s in clips.items()}
        for fut in futures:
            meta = fut.result()
            done += 1
            print(
                f'[{done}/{len(clips)}] {meta["clip"]}: {meta["n_frames"]} frames, '
                f'{time.time() - started:.0f}s',
                flush=True,
            )
    metas = {c: json.loads((frames_dir(c) / 'meta.json').read_text()) for c in clips}
    (WORK / 'clips.json').write_text(json.dumps(metas, indent=1))
    kf_path = WORK / 'keyframes.json'
    keyframes: dict[str, list[float]] = json.loads(kf_path.read_text()) if kf_path.exists() else {}
    todo = [c for c in clips if c not in keyframes]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        keyframes.update(
            zip(todo, pool.map(lambda c: probe_keyframe_times(clips[c]), todo), strict=True)
        )
    kf_path.write_text(json.dumps(keyframes))
    total = sum(m['n_frames'] for m in metas.values())
    print(
        f'{len(metas)} clips, {total} frames, {sum(m["bytes"] for m in metas.values()) / 1e6:.0f} MB'
    )


# --- arms (pure: frame indices of a clip on the 4 fps grid) ------------------------------------------------------


def uniform_frames(n: int, step_s: float, offset_s: float = 0.0) -> set[int]:
    step = max(1, round(step_s * FPS))
    return set(range(round(offset_s * FPS), n, step))


def capped_uniform_frames(n: int, duration_s: float, step_s: float, cap: int) -> set[int]:
    """The uniform arm with the interval widened so a long video holds at most `cap` frames."""
    return uniform_frames(n, max(step_s, duration_s / cap))


def keyframe_frames(times: list[float], n: int) -> set[int]:
    """Key frames snapped to the nearest 4 fps frame (at most 0.125 s off)."""
    return {min(n - 1, max(0, round(t * FPS))) for t in times} if n else set()


def shot_frames(shots: list[tuple[float, float]], n: int, uniform_s: float) -> set[int]:
    """The middle frame of every shot, plus the uniform arm."""
    mids = {min(n - 1, max(0, round((a + b) / 2 * FPS))) for a, b in shots}
    return mids | uniform_frames(n, uniform_s)


def scene_frames(
    n: int, rows: dict[int, dict[int, float]], tau: float, mode: str, bound: dict[int, float]
) -> set[int]:
    """Uniform 2 s plus one extra frame in each interval whose end sample differs from its start sample.

    `rows[k][j]` is the cosine between sample frame k and frame j of its next interval; a missing j is bounded above
    by `bound[k]` (the lowest score the search returned for k), so it counts as a change only when `1 - bound > tau`.
    mode `mid`: the extra frame is the middle of the interval (all the engine can know from two samples);
    mode `first`: the first frame whose distance to the start sample exceeds `tau` (needs a cheap per-frame signal).
    """
    step = max(1, round(BASE_STEP_S * FPS))
    out = uniform_frames(n, BASE_STEP_S)
    for k in sorted(out):
        end = k + step
        if end >= n:
            continue
        row = rows.get(k, {})

        def dist(j: int, row: dict[int, float] = row, k: int = k) -> float:
            return 1.0 - row.get(j, bound.get(k, 1.0))

        if dist(end) <= tau:
            continue
        if mode == 'mid':
            out.add(k + step // 2)
        else:
            out.add(next((j for j in range(k + 1, end) if dist(j) > tau), k + step // 2))
    return out


def quantile_threshold(distances: list[float], top_share: float) -> float:
    """The distance exceeded by the `top_share` largest consecutive-sample distances."""
    ordered = sorted(distances)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(len(ordered) * (1 - top_share)) - 1))]


# --- ranking and metrics (pure) --------------------------------------------------------------------------------

Hit = tuple[str, int, float]  # clip, frame index, score


def best_per_video(hits: list[Hit], arm: dict[str, set[int]]) -> list[Hit]:
    """The best frame of each video among the arm's frames, best video first (ties by clip then frame)."""
    best: dict[str, Hit] = {}
    for clip, k, score in hits:
        if k in arm.get(clip, ()) and (clip not in best or score > best[clip][2]):
            best[clip] = (clip, k, score)
    return sorted(best.values(), key=lambda h: (-h[2], h[0], h[1]))


def in_span(t: float, spans: list[tuple[float, float]], slack: float = SLACK_S) -> bool:
    return any(a - slack <= t <= b + slack for a, b in spans)


def judge_query(
    top: list[Hit], spans: dict[str, list[tuple[float, float]]], slack: float = SLACK_S
) -> dict[str, float]:
    """Recall at 10 (correct moments over the relevant videos, at most 10), precision and time-in-span."""
    top = top[:TOP_VIDEOS]
    relevant = [h for h in top if h[0] in spans]
    correct = [h for h in relevant if in_span(frame_time(h[1]), spans[h[0]], slack)]
    return {
        'recall': len(correct) / min(TOP_VIDEOS, len(spans)),
        'precision': len(correct) / max(1, len(top)),
        'time_in_span': len(correct) / len(relevant) if relevant else 0.0,
    }


def span_coverage(
    frames: dict[str, set[int]], spans: dict[str, list[tuple[float, float]]], slack: float = SLACK_S
) -> float:
    """Share of truth spans that hold at least one sampled frame (within the slack): the arm's ceiling."""
    total = covered = 0
    for clip, clip_spans in spans.items():
        for a, b in clip_spans:
            total += 1
            covered += any(a - slack <= frame_time(k) <= b + slack for k in frames.get(clip, ()))
    return covered / total if total else 0.0


def paired_bootstrap(
    a: list[float], b: list[float], n_boot: int = 2000, seed: int = SEED
) -> tuple[float, float]:
    """95% interval of mean(a - b) over queries (resampling queries)."""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def load_queries() -> list[dict[str, Any]]:
    """DV14's moment queries: text, and the judged spans per clip (queries without a span cannot be scored)."""
    raw = json.loads((SET_V / 'truth' / 'moment_truth.json').read_text())['queries']
    out = []
    for q in raw:
        spans: dict[str, list[tuple[float, float]]] = {}
        for sp in q['spans']:
            spans.setdefault(sp['subject'], []).append((float(sp['start_s']), float(sp['end_s'])))
        out.append({'id': q['query_id'], 'text': q['text'], 'spans': spans})
    return out


def poster_pick(qualities: list[float]) -> int:
    """Index of the best quality among the first third's frames (the earliest on a tie)."""
    return max(range(len(qualities)), key=lambda i: (qualities[i], -i))


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def fill_missing(
    hits: list[Hit], present: dict[str, set[int]], n_frames: dict[str, int]
) -> list[Hit]:
    """Frames the library stored as duplicates of a byte-identical file have no photo of their own: they take the
    score of the nearest earlier frame of the same clip that has one (the later one if none is earlier)."""
    score = {(clip, k): sc for clip, k, sc in hits}
    out = list(hits)
    for clip, have in present.items():
        ordered = sorted(have)
        for k in range(n_frames[clip]):
            if k in have or not ordered:
                continue
            earlier = [j for j in ordered if j < k]
            src = earlier[-1] if earlier else ordered[0]
            if (clip, src) in score:
                out.append((clip, k, score[(clip, src)]))
    return out


# --- shots (TransNetV2) ----------------------------------------------------------------------------------------

SHOT_THRESHOLD: Final = 0.5  # the model's published default
VENV_BIN: Final = WORK.parent / 'venv' / 'bin'
FFMPEG_SHIM: Final = WORK.parent / 'shim'  # a folder holding only `ffmpeg` -> the product binary


def parse_shots(scenes: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """(start_s, end_s) of each shot from the CLI's JSON (`start_time`, `end_time` in seconds, possibly as text)."""
    return [(float(sc['start_time']), float(sc['end_time'])) for sc in scenes]


def shots_clip(clip: str, src: Path) -> int:
    out = WORK / 'shots' / f'{clip}.json'
    if out.exists():
        return len(json.loads(out.read_text()))
    env = {
        **os.environ,
        'PATH': f'{FFMPEG_SHIM}:{os.environ["PATH"]}',
        'OMP_NUM_THREADS': '4',
        'CUDA_VISIBLE_DEVICES': '',
    }
    tmp = out.with_suffix('.part')
    run(
        ['nice', '-n', '19', str(VENV_BIN / 'transnetv2_pytorch'), str(src), '--device', 'cpu', '--format', 'json',
         '--output', str(tmp), '--threshold', str(SHOT_THRESHOLD), '--no-progress-bar', '-q'],
        env=env,
    )  # fmt: skip
    tmp.rename(out)
    return len(json.loads(out.read_text()))


def cmd_shots(args: argparse.Namespace) -> None:
    (WORK / 'shots').mkdir(parents=True, exist_ok=True)
    clips = {c: p for c, p in clip_sources().items() if not args.only or c in args.only}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (clip, n) in enumerate(
            zip(clips, pool.map(lambda c: shots_clip(c, clips[c]), clips), strict=True), 1
        ):
            print(f'[{i}/{len(clips)}] {clip}: {n} shots', flush=True)


# --- stage and ingest ------------------------------------------------------------------------------------------


def cmd_stage(_args: argparse.Namespace) -> None:
    """Copy the frames under the API's source root (the stack mounts only the NVMe `op-data`)."""
    STAGE_HOST.mkdir(parents=True, exist_ok=True)
    for clip in clip_sources():
        dst = STAGE_HOST / clip
        if not dst.exists():
            shutil.copytree(frames_dir(clip), dst, ignore=shutil.ignore_patterns('meta.json'))
    print(f'staged {sum(1 for _ in STAGE_HOST.rglob("*.jpg"))} frames at {STAGE_HOST}')


def cmd_unstage(_args: argparse.Namespace) -> None:
    shutil.rmtree(STAGE_HOST, ignore_errors=True)
    print(f'removed {STAGE_HOST}')


def client() -> Any:
    import httpx

    from scripts.lib import api_auth

    return httpx.Client(base_url=API, timeout=120.0, headers=api_auth.headers_for(API))


def ensure_library(c: Any, slug: str) -> None:
    r = c.get(f'{PREFIX}/projects/{slug}')
    if r.status_code == 200:
        return
    c.post(
        f'{PREFIX}/projects', json={'slug': slug, 'display_name': slug, 'kind': 'library'}
    ).raise_for_status()


def ingest_folder(c: Any, slug: str, deadline_s: float) -> dict[str, Any]:
    body = {'folder': STAGE_CONTAINER, 'source': 'rv2_frames', 'extensions': ['.jpg'], 'batch_size': 32,
            'concurrency': 16}  # fmt: skip
    r = c.post(f'{PREFIX}/projects/{slug}/ingest/bulk', json=body)
    if r.status_code == 409 and r.json()['detail'].get('error') == 'bulk_ingest_busy':
        run_id = r.json()['detail']['run_id']  # attach to the run that is already going
    else:
        r.raise_for_status()
        run_id = r.json()['run_id']
    end = time.time() + deadline_s
    last = 0.0
    while time.time() < end:
        st = c.get(f'{PREFIX}/projects/{slug}/ingest/bulk/{run_id}').json()
        if time.time() - last > 60:
            print(f'  {st["status"]} {st["progress"]}', flush=True)
            last = time.time()
        if st['status'] not in ('queued', 'running', 'cancelling'):
            return dict(st)
        time.sleep(float(st.get('poll_after_s') or 5.0))
    raise TimeoutError(f'bulk ingest {run_id} did not finish in {deadline_s:.0f}s')


def frame_table(c: Any, slug: str) -> dict[str, list[Any]]:
    """image_id -> [clip, k]: the folder search lists each clip's photos, the photo detail names the file."""
    clips = json.loads((WORK / 'clips.json').read_text())

    def one(args: tuple[str, str]) -> tuple[str, list[Any]]:
        clip, image_id = args
        d = c.get(f'{PREFIX}/projects/{slug}/library/photos/{image_id}').json()
        return image_id, [clip, int(Path(d['file_name']).stem)]

    table: dict[str, list[Any]] = {}
    for clip in clips:
        tiles = search_pages(c, slug, {'folder': f'{LIBRARY_FOLDER}/{clip}'}, 10**6)
        with ThreadPoolExecutor(max_workers=8) as pool:
            table.update(pool.map(one, [(clip, t['image_id']) for t in tiles]))
    return table


def cmd_ingest(args: argparse.Namespace) -> None:
    c = client()
    ensure_library(c, args.project)
    started = time.time()
    if not args.table_only:
        st = ingest_folder(c, args.project, args.deadline_s)
        print(f'ingest {st["status"]} in {time.time() - started:.0f}s: {st["progress"]}')
    table = frame_table(c, args.project)
    out = WORK / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / 'frames.json').write_text(json.dumps(table))
    expected = sum(m['n_frames'] for m in json.loads((WORK / 'clips.json').read_text()).values())
    print(f'{len(table)} of {expected} frames are in {args.project}')


# --- collect (the library's own search, per encoder) -----------------------------------------------------------

MAX_HITS: Final = (
    20000  # frames kept per query; the search drops frames under the encoder's floor first
)
PAGE: Final = 500


def search_pages(c: Any, slug: str, params: dict[str, Any], cap: int) -> list[dict[str, Any]]:
    """All tiles of one library search, following the cursor (at most `cap`)."""
    tiles: list[dict[str, Any]] = []
    cursor = None
    while len(tiles) < cap:
        q = {
            **params,
            'limit': PAGE,
            'collapse_stacks': 'false',
            **({'cursor': cursor} if cursor else {}),
        }
        r = c.get(f'{PREFIX}/projects/{slug}/library/search', params=q)
        r.raise_for_status()
        body = r.json()
        tiles += body['photos']
        cursor = body['next_cursor']
        if not cursor:
            break
    return tiles


def cmd_collect(args: argparse.Namespace) -> None:
    """Writes `queries.json` ({query id: [[clip, k, score]]}) and `rows.json` (the 2 s samples' similarity rows)."""
    c = client()
    out = WORK / args.tag
    table: dict[str, list[Any]] = json.loads((out / 'frames.json').read_text())
    clips = json.loads((WORK / 'clips.json').read_text())
    present: dict[str, set[int]] = {}
    for clip, k in table.values():
        present.setdefault(clip, set()).add(k)
    n_frames = {c_: m['n_frames'] for c_, m in clips.items()}
    if args.part in ('queries', 'both'):
        # The library search answers at most 500 frames per query (no cursor), and 4 fps neighbours of the best
        # frames would fill them; so each clip is searched on its own (folder filter) and every clip keeps its
        # own top frames: the best frame of a video is the same, whatever the arm.
        def one(job: tuple[str, str]) -> tuple[str, str, list[dict[str, Any]]]:
            qid, clip = job
            text = next(q['text'] for q in all_queries if q['id'] == qid)
            return (
                qid,
                clip,
                search_pages(
                    c, args.project, {'q': text, 'folder': f'{LIBRARY_FOLDER}/{clip}'}, MAX_HITS
                ),
            )

        all_queries = load_queries()
        hits_by_q: dict[str, list[Hit]] = {q['id']: [] for q in all_queries}
        jobs = [(q['id'], clip) for q in all_queries for clip in clips]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n, (qid, _clip, tiles) in enumerate(pool.map(one, jobs), 1):
                hits_by_q[qid] += [
                    (*table[t['image_id']], t['score']) for t in tiles if t['image_id'] in table
                ]
                if n % 500 == 0:
                    print(f'queries {n}/{len(jobs)}', flush=True)
        queries = {
            qid: [list(h) for h in fill_missing(h, present, n_frames)]
            for qid, h in hits_by_q.items()
        }
        (out / 'queries.json').write_text(json.dumps(queries))
    if args.part == 'queries':
        return
    by_frame = {(clip, k): image_id for image_id, (clip, k) in table.items()}
    step = round(BASE_STEP_S * FPS)
    rows: dict[str, dict[str, dict[str, float]]] = {}
    bound: dict[str, dict[str, float]] = {}
    for clip, meta in clips.items():
        for k in range(0, meta['n_frames'] - step, step):
            earlier = [j for j in present.get(clip, ()) if j <= k]
            example = by_frame.get((clip, max(earlier) if earlier else min(present[clip])))
            if example is None:
                continue
            tiles = search_pages(
                c,
                args.project,
                {'example_image_id': example, 'folder': f'{LIBRARY_FOLDER}/{clip}'},
                args.row_cap,
            )
            near = {}
            for t in tiles:
                hit = table.get(t['image_id'])
                if hit and hit[0] == clip and k < hit[1] <= k + step:
                    near[str(hit[1])] = t['score']
            for j in range(
                k + 1, k + step + 1
            ):  # a duplicate frame is identical to the one before it
                if (clip, j) not in by_frame:
                    src = max((x for x in present.get(clip, ()) if k <= x < j), default=k)
                    near[str(j)] = 1.0 if src == k else near.get(str(src), 1.0)
            rows.setdefault(clip, {})[str(k)] = near
            bound.setdefault(clip, {})[str(k)] = min((t['score'] for t in tiles), default=0.0)
        print(f'rows {clip}', flush=True)
    (out / 'rows.json').write_text(json.dumps({'rows': rows, 'bound': bound}))


# --- score -----------------------------------------------------------------------------------------------------


def build_arms(tag: str) -> tuple[dict[str, dict[str, set[int]]], dict[str, float]]:
    """Every arm as {clip: frame indices}, and the scene thresholds in distance units."""
    clips = json.loads((WORK / 'clips.json').read_text())
    keyframes = json.loads((WORK / 'keyframes.json').read_text())
    raw = json.loads((WORK / tag / 'rows.json').read_text())
    rows = {
        c: {int(k): {int(j): v for j, v in r.items()} for k, r in cr.items()}
        for c, cr in raw['rows'].items()
    }
    bound = {c: {int(k): v for k, v in cb.items()} for c, cb in raw['bound'].items()}
    step = round(BASE_STEP_S * FPS)
    gaps = [1.0 - rows[c][k].get(k + step, bound[c][k]) for c in rows for k in rows[c]]
    taus = {f'top{round(p * 100)}': quantile_threshold(gaps, p) for p in SCENE_SHARES}
    shots = {
        c: parse_shots(json.loads((WORK / 'shots' / f'{c}.json').read_text()))
        for c in clips
        if (WORK / 'shots' / f'{c}.json').exists()
    }
    arms: dict[str, dict[str, set[int]]] = {
        'all 4 fps (reference)': {c: set(range(m['n_frames'])) for c, m in clips.items()}
    }
    for st in UNIFORM_STEPS_S:
        arms[f'uniform {st:g} s'] = {c: uniform_frames(m['n_frames'], st) for c, m in clips.items()}
    for st in EXTRA_STEPS_S:
        arms[f'uniform {st:g} s (extra)'] = {
            c: uniform_frames(m['n_frames'], st) for c, m in clips.items()
        }
    for st in OFFSET_STEPS_S:
        arms[f'uniform {st:g} s, offset {OFFSET_S:g} s (extra)'] = {
            c: uniform_frames(m['n_frames'], st, OFFSET_S) for c, m in clips.items()
        }
    arms['key frames'] = {c: keyframe_frames(keyframes[c], m['n_frames']) for c, m in clips.items()}
    for name, tau in taus.items():
        for mode in ('mid', 'first'):
            arms[f'uniform 2 s + scene {name} ({mode})'] = {
                c: scene_frames(m['n_frames'], rows.get(c, {}), tau, mode, bound.get(c, {}))
                for c, m in clips.items()
            }
    if len(shots) == len(clips):
        arms['TransNetV2 shots + uniform 4 s'] = {
            c: shot_frames(shots[c], m['n_frames'], SHOT_UNIFORM_S) for c, m in clips.items()
        }
    else:
        print(f'TransNetV2 arm skipped: shots for {len(shots)} of {len(clips)} clips', flush=True)
    for cap in CAPS:
        arms[f'uniform {CAP_BASE_S:g} s, cap {cap}'] = {
            c: capped_uniform_frames(m['n_frames'], m['duration_s'], CAP_BASE_S, cap)
            for c, m in clips.items()
        }
    return arms, taus


def cmd_score(args: argparse.Namespace) -> None:
    clips = json.loads((WORK / 'clips.json').read_text())
    arms, taus = build_arms(args.tag)
    queries = [q for q in load_queries() if q['spans']]
    ranked = {
        q['id']: [
            tuple(h) for h in json.loads((WORK / args.tag / 'queries.json').read_text())[q['id']]
        ]
        for q in queries
    }
    minutes = sum(m['duration_s'] for m in clips.values()) / 60
    ref = 'all 4 fps (reference)'
    per_query: dict[str, dict[str, list[float]]] = {}
    table = []
    for name, arm in arms.items():
        ms = [judge_query(best_per_video(ranked[q['id']], arm), q['spans']) for q in queries]
        per_query[name] = {k: [m[k] for m in ms] for k in ('recall', 'precision', 'time_in_span')}
        frames = sum(len(v) for v in arm.values())
        coverage = sum(span_coverage(arm, q['spans']) for q in queries) / len(queries)
        table.append({'arm': name, 'frames_per_min': frames / minutes, 'frames': frames, 'span_coverage': coverage,
                      **{k: sum(v) / len(v) for k, v in per_query[name].items()}})  # fmt: skip
    candidates = [
        r for r in table if r['arm'] != ref and 'cap' not in r['arm'] and '(extra)' not in r['arm']
    ]
    best = max(candidates, key=lambda r: r['recall'])
    for r in table:
        r['recall_ratio_to_reference'] = r['recall'] / next(
            x['recall'] for x in table if x['arm'] == ref
        )
        lo, hi = paired_bootstrap(per_query[r['arm']]['recall'], per_query[best['arm']]['recall'])
        r['recall_minus_best_ci95'] = [lo, hi]
    result = {
        'tag': args.tag,
        'queries_scored': len(queries),
        'thresholds': taus,
        'best_arm': best['arm'],
        'arms': table,
    }
    (WORK / args.tag / 'results.json').write_text(json.dumps(result, indent=1))
    print(f'best card arm: {best["arm"]}; thresholds {taus}')
    print(
        f'{"arm":42} {"fr/min":>7} {"R@10":>6} {"P@10":>6} {"tis":>6} {"cover":>6} {"vs ref":>6}  diff to best, 95% CI'
    )
    for r in table:
        print(f'{r["arm"]:42} {r["frames_per_min"]:7.1f} {r["recall"]:6.3f} {r["precision"]:6.3f} '
              f'{r["time_in_span"]:6.3f} {r["span_coverage"]:6.3f} {r["recall_ratio_to_reference"]:6.3f}  '
              f'[{r["recall_minus_best_ci95"][0]:+.3f}, {r["recall_minus_best_ci95"][1]:+.3f}]')  # fmt: skip


# --- poster rule (blind pairs, judged by eye) ------------------------------------------------------------------

POSTER_CLIPS: Final = 40
POSTER_PER_SHEET: Final = 4
TILE: Final = (320, 240)


def frame_quality(c: Any, slug: str, image_id: str) -> float:
    """The library's photo quality (`sharpness_quality`, no culling profile so the default blur limit)."""
    from src.domain.memory_scoring import sharpness_quality

    sig = c.get(f'{PREFIX}/projects/{slug}/library/photos/{image_id}').json()['signals']
    sharp = (sig.get('sharpness') or {}).get('value')
    clipped = (sig.get('exposure') or {}).get('value')
    return float(sharpness_quality(sharp, None, clipped))


def cmd_poster_prepare(args: argparse.Namespace) -> None:
    """Pick 40 clips, the first frame against the best-quality frame of the first third, as blind sheets."""
    c = client()
    out = WORK / args.tag / 'poster'
    out.mkdir(parents=True, exist_ok=True)
    clips = json.loads((WORK / 'clips.json').read_text())
    by_frame = {
        (clip, k): iid
        for iid, (clip, k) in json.loads((WORK / args.tag / 'frames.json').read_text()).items()
    }
    rng = random.Random(SEED)
    eligible = sorted(n for n, m in clips.items() if n.startswith('cv_') and m['duration_s'] >= 9.0)
    chosen = rng.sample(eligible, POSTER_CLIPS)
    pairs = []
    for clip in chosen:
        last = clips[clip]['n_frames'] // 3
        ks = [k for k in range(last + 1) if (clip, k) in by_frame]
        with ThreadPoolExecutor(max_workers=4) as pool:
            q = list(
                pool.map(
                    lambda k, clip=clip: frame_quality(c, args.project, by_frame[(clip, k)]), ks
                )
            )
        best = ks[poster_pick(q)]
        pairs.append({'clip': clip, 'first': 0, 'best': best, 'q_first': q[0], 'q_best': max(q), 'same': best == 0,
                      'best_on_left': rng.random() < 0.5})  # fmt: skip
    judged = [p for p in pairs if not p['same']]
    (out / 'key.json').write_text(
        json.dumps({'pairs': pairs, 'judged': [p['clip'] for p in judged]}, indent=1)
    )
    for n, chunk in enumerate(range(0, len(judged), POSTER_PER_SHEET), 1):
        group = judged[chunk : chunk + POSTER_PER_SHEET]
        inputs: list[str] = []
        for p in group:
            left, right = (p['best'], p['first']) if p['best_on_left'] else (p['first'], p['best'])
            inputs += [
                '-i',
                str(frames_dir(p['clip']) / frame_name(left)),
                '-i',
                str(frames_dir(p['clip']) / frame_name(right)),
            ]
        w, h = TILE
        fit = ''.join(
            f'[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2[t{i}];'
            for i in range(len(group) * 2)
        )
        layout = '|'.join(f'{(i % 2) * w}_{(i // 2) * h}' for i in range(len(group) * 2))
        tiles = ''.join(f'[t{i}]' for i in range(len(group) * 2))
        run([FFMPEG, '-v', 'error', '-nostdin', *inputs, '-filter_complex', f'{fit}{tiles}xstack=inputs={len(group) * 2}:layout={layout}', '-frames:v', '1', '-y', str(out / f'sheet_{n:02d}.jpg')])  # fmt: skip
    print(
        f'{len(judged)} pairs to judge on {n} sheets in {out}; {len(pairs) - len(judged)} clips keep their first frame'
    )


def cmd_poster_score(args: argparse.Namespace) -> None:
    """`answers.json` maps pair number (1-based, sheet order) to L, R or tie: which poster looks better."""
    out = WORK / args.tag / 'poster'
    key = json.loads((out / 'key.json').read_text())
    answers = json.loads((out / 'answers.json').read_text())
    pairs = [p for p in key['pairs'] if not p['same']]
    wins = losses = ties = 0
    for i, p in enumerate(pairs, 1):
        a = answers[str(i)]
        if a == 'tie':
            ties += 1
        elif (a == 'L') == p['best_on_left']:
            wins += 1
        else:
            losses += 1
    res = {'pairs_judged': len(pairs), 'same_frame': len(key['pairs']) - len(pairs), 'quality_rule_wins': wins,
           'first_frame_wins': losses, 'ties': ties, 'sign_test_p': sign_test_p(wins, losses)}  # fmt: skip
    (out / 'results.json').write_text(json.dumps(res, indent=1))
    print(res)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('extract', help='4 fps frames, key frame times and durations per clip')
    ex.add_argument('--workers', type=int, default=3)
    ex.set_defaults(fn=cmd_extract)
    sh = sub.add_parser('shots', help='TransNetV2 shot boundaries per clip')
    sh.add_argument('--workers', type=int, default=2)
    sh.add_argument('--only', nargs='*', default=[], help='clip names (default: all)')
    sh.set_defaults(fn=cmd_shots)
    sub.add_parser('stage', help='copy the frames under the API source root').set_defaults(
        fn=cmd_stage
    )
    sub.add_parser('unstage', help='remove that copy').set_defaults(fn=cmd_unstage)
    ing = sub.add_parser(
        'ingest', help='bulk-ingest the frames into a library, write the frame table'
    )
    ing.add_argument('--tag', required=True, help='encoder tag: pe or mc (work sub-folder)')
    ing.add_argument('--project', required=True, help='library slug, rv- prefix')
    ing.add_argument('--deadline-s', type=float, default=4 * 3600)
    ing.add_argument('--table-only', action='store_true')
    ing.set_defaults(fn=cmd_ingest)
    col = sub.add_parser(
        'collect', help='the queries and the similarity rows from the library search'
    )
    col.add_argument('--tag', required=True)
    col.add_argument('--project', required=True)
    col.add_argument('--part', choices=('queries', 'rows', 'both'), default='both')
    col.add_argument('--workers', type=int, default=4)
    col.add_argument(
        '--row-cap',
        type=int,
        default=500,
        help='nearest frames kept per similarity row query (one page)',
    )
    col.set_defaults(fn=cmd_collect)
    sc = sub.add_parser('score', help='arms x metrics, written to <tag>/results.json')
    sc.add_argument('--tag', required=True)
    sc.set_defaults(fn=cmd_score)
    pp = sub.add_parser(
        'poster-prepare', help='40 blind pairs: first frame against the best of the first third'
    )
    pp.add_argument('--tag', required=True)
    pp.add_argument('--project', required=True)
    pp.set_defaults(fn=cmd_poster_prepare)
    ps = sub.add_parser('poster-score', help='fold the answers of the blind judging')
    ps.add_argument('--tag', required=True)
    ps.set_defaults(fn=cmd_poster_score)
    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())

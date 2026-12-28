"""Tier ``transcript-real``: video sound works end to end with the person's own OpenTranscribe (round_transcript.sh).

``clips`` writes the two clips into the folder the fresh install mounts: the shortest public speech clip of video set V,
whose manifest holds what is said in it, and a copy of it with no sound stream. ``check`` then reads the library that
holds the two: the talking clip ends with a transcript that has a cue, and a word said in it is found by search; the
silent clip is skipped, not failed; after an erase OpenTranscribe answers 404 for the file.

The token is read from its file and only ever travels in the Authorization header. ``OP_API_KEY`` is the owner key of
the install. Exit codes: 0 everything holds, 1 something does not, 8 a state the check needs is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.bench._eval_api import HttpApi, post_when_free
from scripts.bench._video_eval_ctx import Ctx, HttpFetcher, HttpOt
from scripts.bench._video_eval_names import ROUTE_ANALYSE, ROUTE_CAPTION, ROUTE_VIDEO
from scripts.bench._video_eval_rows_engine import (
    OT_FILE,
    OT_NOT_FOUND,
    erase_video,
    set_transcript_switch,
    speech_track,
)
from scripts.bench._video_eval_rows_search import (
    CAPTION_PROBE_MIN_LENGTH,
    MOMENT_RECALL_K,
    in_span,
    search_tiles,
    vtt_cues,
)


ROOT = Path(__file__).resolve().parents[3]
ROUTE_VIDEOS = '/library/videos'
TALKING = 'talking.mp4'
SILENT = 'silent.mp4'
WORD_SLACK_S = 2.0  # the found moment may sit this far outside the cue that says the word
PROBES = 5  # said words searched for before the search counts as finding none
ERASE_WAIT_S = 900.0  # OpenTranscribe queues a purge; the product's sweep asks every two minutes


class CheckFailedError(Exception):
    """One sentence that says what does not hold; it never carries the token."""


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']+", text.lower()) if len(w) >= CAPTION_PROBE_MIN_LENGTH}


def read_token(path: Path) -> str:
    try:
        token = path.read_text(encoding='ascii').strip()
    except (OSError, UnicodeDecodeError):
        raise CheckFailedError('the token file cannot be read') from None
    # checked here so that no HTTP client ever refuses the header and quotes it in its message
    if not re.fullmatch(r'[!-~]+', token):
        raise CheckFailedError('the token file must hold a single token and nothing else')
    return token


# --- clips ----------------------------------------------------------------------------------------------------------


def make_clips(set_v: Path, manifest: Path, out: Path, truth: Path) -> None:
    files = json.loads(manifest.read_text())['files']
    speech = [
        f
        for f in files
        if f.get('derive', {}).get('op') == 'speech'
        and f.get('transcript')
        and (set_v / f['path']).is_file()
    ]
    if not speech:
        raise CheckFailedError('OP_VIDEO_SET_V holds no speech clip of the set V manifest')
    clip = min(speech, key=lambda f: float(f['facts']['duration_s']))
    source = set_v / clip['path']
    if hashlib.sha256(source.read_bytes()).hexdigest() != clip['sha256']:
        raise CheckFailedError(f'{clip["path"]} is not the file of the manifest (sha256 differs)')
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, out / TALKING)
    subprocess.run(  # nosec B603 B607  a fixed argv: the host's ffmpeg on this run's own paths
        [
            'ffmpeg', '-nostdin', '-y', '-loglevel', 'error', '-i', str(out / TALKING),
            '-map', '0:v:0', '-c:v', 'copy', '-an', str(out / SILENT),
        ],
        check=True, timeout=300,
    )  # fmt: skip
    truth.parent.mkdir(parents=True, exist_ok=True)
    truth.write_text(json.dumps({'source': clip['path'], 'transcript': clip['transcript']}))
    print(f'clips: {TALKING} is {clip["path"]}; {SILENT} is its picture alone')


# --- check ----------------------------------------------------------------------------------------------------------


def until[T](read: Callable[[], T], done: Callable[[T], bool], timeout: float, poll: float) -> T:
    """``read`` again every ``poll`` seconds until ``done`` likes the answer or ``timeout`` has passed; the last one."""
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if done(value) or time.monotonic() >= deadline:
            return value
        time.sleep(poll)


def link_state(api_url: str) -> str:
    try:
        body = httpx.get(f'{api_url}/ready', timeout=30.0).json()
        return str(body['services']['opentranscribe']['state'])
    except (httpx.HTTPError, ValueError, KeyError):
        return 'unknown'


def wait_state(
    ctx: Ctx, image_id: str, want: str, never: set[str], who: str, args: argparse.Namespace
) -> dict[str, Any]:
    """The video's detail once its transcript state is ``want``; a state of ``never`` fails at once."""
    detail: dict[str, Any] = until(
        lambda: ctx.api.get(ROUTE_VIDEO.format(image_id)),
        lambda d: d['transcript']['state'] in {want, *never},
        args.timeout,
        args.poll,
    )
    state = detail['transcript']['state']
    if state != want:
        raise CheckFailedError(
            f"the {who} clip's transcript is {state!r}, wanted {want!r} "
            f'(analysis {detail["analysis"]["state"]}: {detail["transcript"]["words"]})'
        )
    return detail


def found_word(ctx: Ctx, image_id: str, spoken: dict[str, list[tuple[float, float]]]) -> str | None:
    """A said word whose search lists the video for its caption, at a moment the word is in a cue."""
    for word, spans in list(spoken.items())[:PROBES]:
        for tile in search_tiles(ctx.api, word)[:MOMENT_RECALL_K]:
            moment = tile.get('moment') or {}
            if (
                tile['image_id'] == image_id
                and moment.get('why') == 'caption'
                and in_span(moment['t_s'], spans, WORD_SLACK_S)
            ):
                return word
    return None


def docker(*words_of: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603 B607  a fixed argv: the host's docker, the round's own project name
        ['docker', *words_of],
        capture_output=True, text=True, check=False, timeout=120,
    )  # fmt: skip


def recording_id(compose_project: str, image_id: str) -> str:
    """OpenTranscribe's id of the video's recording. No route serves it, so it is read where the product keeps it."""
    if not re.fullmatch(r'[0-9a-f]{32}', image_id):
        raise CheckFailedError('the API served an image id that is not one')
    sql = (
        'SELECT c.external_ref FROM video_captions c JOIN photos ph ON ph.photo_key = c.photo_key '  # nosec B608
        f"WHERE ph.image_id = '{image_id}' AND c.source = 'speech'"
    )
    found = docker(
        'ps', '-q',
        '--filter', f'label=com.docker.compose.project={compose_project}',
        '--filter', 'label=com.docker.compose.service=postgres',
    )  # fmt: skip
    container = found.stdout.split()
    if not container:
        raise CheckFailedError(f'no postgres container of {compose_project} runs')
    answer = docker(
        'exec', container[0], 'psql', '-U', 'op_super', '-d', 'openprocessor', '-At', '-c', sql
    )
    try:
        return str(uuid.UUID(answer.stdout.strip()))
    except ValueError:
        raise CheckFailedError(
            f'the database names no recording for the talking clip (psql exit {answer.returncode})'
        ) from None


def check(args: argparse.Namespace) -> None:
    token = read_token(args.token_file)
    said = words(json.loads(args.truth.read_text())['transcript'])
    key = os.environ.get('OP_API_KEY')
    if not key:
        raise CheckFailedError('OP_API_KEY is not set: the owner key of the install')
    headers = {'Authorization': f'Bearer {key}'}
    api = HttpApi(args.api, args.library, headers=headers)
    fetch = HttpFetcher(args.api, args.library, headers=headers)
    ctx = Ctx(api=api, fetch=fetch, set_v=None, work=args.work)
    ot = HttpOt(args.transcribe_url.rstrip('/'), token)

    state = until(lambda: link_state(args.api), lambda s: s == 'connected', args.timeout, args.poll)
    if state != 'connected':
        raise CheckFailedError(f'OpenTranscribe is not connected (state {state!r})')
    print('ok: the install is connected to OpenTranscribe')

    ids = {
        api.get(ROUTE_VIDEO.format(v['image_id']))['file_name']: v['image_id']
        for v in api.get(ROUTE_VIDEOS)['videos']
    }
    if set(ids) != {TALKING, SILENT}:
        raise CheckFailedError(f'the library holds {sorted(ids)}, not the two clips')
    talking, silent = ids[TALKING], ids[SILENT]
    # the switch before the analysis: the job that follows the analysis reads it
    set_transcript_switch(ctx, True)
    post_when_free(
        api, ROUTE_ANALYSE, {'selection': {'image_ids': [talking, silent]}}, args.timeout
    )

    detail = wait_state(ctx, talking, 'done', {'failed', 'off', 'no_audio'}, 'talking', args)
    track = speech_track(detail)
    if not track:
        raise CheckFailedError('the talking clip is done and has no speech caption track')
    cues = vtt_cues(fetch.get_text(ROUTE_CAPTION.format(talking, track['caption_id'])))
    if not cues:
        raise CheckFailedError('the transcript of the talking clip has no cue')
    spoken = {
        word: spans
        for word in sorted(said, key=lambda w: (-len(w), w))
        if (spans := [(start, end) for start, end, text in cues if word in words(text)])
    }
    if not spoken:
        raise CheckFailedError(f'the {len(cues)} cues hold no word that was said in the clip')
    print(f'ok: the talking clip has {len(cues)} cues with {len(spoken)} words that were said')

    word = until(
        lambda: found_word(ctx, talking, spoken),
        bool,
        min(args.timeout, ERASE_WAIT_S),
        args.poll,
    )
    if word is None:
        raise CheckFailedError(
            'search finds none of the said words in the talking clip by its caption'
        )
    print(f'ok: search finds {word!r} in the talking clip')

    detail = wait_state(ctx, silent, 'no_audio', {'failed', 'done', 'off'}, 'silent', args)
    if speech_track(detail):
        raise CheckFailedError('the silent clip has a speech track')
    print('ok: the silent clip is skipped for having no sound')

    path = OT_FILE.format(recording_id(args.compose_project, talking))
    status, _ = ot.get(path)
    if status != 200:
        # without this a wrong id would read as an erase that worked
        raise CheckFailedError(
            f'OpenTranscribe does not hold the file before the erase (HTTP {status})'
        )
    erase_video(ctx, talking)
    status = until(
        lambda: ot.get(path)[0],
        lambda s: s == OT_NOT_FOUND,
        min(args.timeout, ERASE_WAIT_S),
        args.poll,
    )
    if status != OT_NOT_FOUND:
        raise CheckFailedError(
            f'after the erase OpenTranscribe still answers {status} for the file'
        )
    print('ok: after the erase OpenTranscribe answers 404 for the file')


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    clips = commands.add_parser('clips', help='write the talking and the silent clip')
    clips.add_argument('--set-v', type=Path, required=True, help='the data folder of video set V')
    clips.add_argument(
        '--manifest', type=Path, default=ROOT / 'scripts/datasets/manifests/video_set_v.json'
    )
    clips.add_argument('--out', type=Path, required=True)
    clips.add_argument('--truth', type=Path, required=True, help='what is said, for check')
    run = commands.add_parser('check', help='the transcript, the search and the erase')
    run.add_argument('--api', required=True)
    run.add_argument('--library', required=True, help='the slug of the library of the two clips')
    run.add_argument('--compose-project', required=True)
    run.add_argument('--transcribe-url', required=True)
    run.add_argument('--token-file', type=Path, required=True)
    run.add_argument('--truth', type=Path, required=True)
    run.add_argument('--work', type=Path, required=True)
    run.add_argument('--timeout', type=float, default=1800.0, help='the bound of each wait (s)')
    run.add_argument('--poll', type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == 'clips':
            make_clips(args.set_v, args.manifest, args.out, args.truth)
        else:
            check(args)
    except CheckFailedError as failed:
        print(f'FAIL: {failed}', file=sys.stderr)
        return 1
    except (httpx.HTTPError, subprocess.SubprocessError) as failed:
        print(f'FAIL: {type(failed).__name__}: {failed}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

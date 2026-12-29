"""Check the encoder of the core routes end to end, and switching it.

    core_encoder_check.py record --api URL --dataset DIR --out FILE
    core_encoder_check.py run    --api URL --dataset DIR --encoder pe|mobileclip [--baseline FILE]
    core_encoder_check.py switch --to pe|mobileclip --compose-project NAME --api URL --dataset DIR

``--dataset`` holds ``coco_gt.json`` and the photos it names (the 944 public photos of
``cluster_eval/ce3000``; a photo is found at ``<dir>/<file_name>`` or ``<dir>/images/<file_name>``).
The truth is the COCO categories of each photo; no model of ours makes it.

* ``record`` runs on today's stack, which names no encoder: it ingests the photos through
  ``/ingest/batch``, reads the width of ``/embed/image`` and ``/embed/text`` and the mean precision
  at 10 of ``/search/text`` "a photo of a <category>" over every category with at least 20 photos,
  and writes them to ``--out``. That file is the baseline.
* ``run`` does the same on a stack that serves an encoder: it first checks that the service
  information (``GET /``, ``models.core_encoder``) names ``--encoder``, that both embed answers
  have that encoder's width and carry the same ``encoder`` value, then prints the precision and,
  with ``--baseline``, the difference. Exit 1 when a check fails.
* ``switch`` ingests 20 photos, runs the ``db-migrate`` one-shot under ``docker compose -p NAME``
  with the new value of ``OP_CORE_ENCODER`` and expects it to refuse (``core`` holds photos of the
  other encoder; ``api-py`` itself never exits on that, it serves ``/ready`` 503), erases those
  photos through ``DELETE /query/image/{image_id}``, runs ``db-migrate`` again (now it aligns the
  empty core), recreates ``frame-engine``, ``api-py`` and the workers with
  ``up --wait --wait-timeout`` (the services that read the setting, ``ENCODER_SERVICES``), ingests the 20 photos and
  checks ``GET /`` names the new encoder. Every wait has a deadline (``--step-timeout``, default
  600 s). When a step fails or times out the script prints one ``STATE`` line per service (container
  state and the encoder it runs with), leaves the stack as it is and exits 1.

The script talks HTTP and the docker command line only and imports nothing from ``src/``.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.lib import api_auth


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    Run = Callable[[Sequence[str], Mapping[str, str], float], subprocess.CompletedProcess[str]]
    # A docker command: its argv, the environment it adds and its time limit in seconds.

TIMEOUT_S = 600.0
BATCH = 16
MIN_PHOTOS_PER_CATEGORY = 20
TOP_K = 10
SWITCH_PHOTOS = 20
WIDTHS = {'pe': 1024, 'mobileclip': 512}
REFUSAL = 'holds vectors of'
READY_DEADLINE_S = 300.0
STEP_TIMEOUT_S = 600.0
"""Per docker step: the ``db-migrate`` run, and compose's own ``--wait-timeout`` for the recreate."""
GRACE_S = 60.0
"""Added to the recreate's own limit before this script gives up on the command."""
STATE_TIMEOUT_S = 60.0
MIGRATE_SERVICE = 'db-migrate'
ENCODER_SERVICES = (
    'frame-engine',
    'api-py',
    'jobs-worker',
    'periodic-worker',
    'library-worker',
    'library-scan-worker',
    'media-analyse-worker',
    'phone-ingest-worker',
)
"""The services whose environment reads ``OP_CORE_ENCODER`` besides ``db-migrate`` (docker-compose.yml)."""


class CheckError(Exception):
    """A check of the encoder failed; the message says which."""


def load_truth(coco_gt: Path) -> dict[str, set[str]]:
    """Photo file name -> the COCO category names on it (crowd boxes ignored)."""
    gt = json.loads(coco_gt.read_text())
    names = {c['id']: c['name'] for c in gt['categories']}
    by_id = {i['id']: PurePosixPath(i['file_name']).name for i in gt['images']}
    truth: dict[str, set[str]] = {n: set() for n in by_id.values()}
    for a in gt['annotations']:
        if not a.get('iscrowd'):
            truth[by_id[a['image_id']]].add(names[a['category_id']])
    return truth


def eligible_categories(truth: Mapping[str, set[str]]) -> list[str]:
    """The categories with at least ``MIN_PHOTOS_PER_CATEGORY`` photos, sorted."""
    counts: dict[str, int] = defaultdict(int)
    for cats in truth.values():
        for c in cats:
            counts[c] += 1
    return sorted(c for c, n in counts.items() if n >= MIN_PHOTOS_PER_CATEGORY)


def precision_at_k(returned: Sequence[str], relevant: set[str], k: int = TOP_K) -> float:
    """Share of the first ``k`` returned photo names that are relevant; 0 for no results."""
    top = [PurePosixPath(r).name for r in returned[:k]]
    return sum(1 for r in top if r in relevant) / len(top) if top else 0.0


def mean_precision(
    search: Callable[[str], list[str]], truth: Mapping[str, set[str]]
) -> tuple[float, dict[str, float]]:
    """Mean precision at 10 over the eligible categories; ``search`` maps a query to photo names."""
    per: dict[str, float] = {}
    for category in eligible_categories(truth):
        relevant = {n for n, cats in truth.items() if category in cats}
        per[category] = precision_at_k(search(f'a photo of a {category}'), relevant)
    return (sum(per.values()) / len(per) if per else 0.0), per


def photo_path(dataset: Path, name: str) -> Path:
    for candidate in (dataset / name, dataset / 'images' / name):
        if candidate.is_file():
            return candidate
    msg = f'{name} is in coco_gt.json but not under {dataset}'
    raise CheckError(msg)


def ingest(
    client: httpx.Client,
    dataset: Path,
    names: Sequence[str],
    image_ids: list[str] | None = None,
) -> int:
    """Ingest the named photos through ``/ingest/batch``; returns how many it stored or knew as
    duplicates, and appends the ids of those photos to ``image_ids``.

    The answer (``batch_answer``, ``engine/crates/op_ingest/src/upload/core.rs``) carries counts
    (``processed``, ``duplicates``) and the ids of failures only, so each photo is sent with its
    file name as its own ``image_id`` and a photo not in ``error_details`` has that id."""
    done = 0
    for i in range(0, len(names), BATCH):
        group = names[i : i + BATCH]
        files = [
            (
                'images',
                (
                    n,
                    photo_path(dataset, n).read_bytes(),
                    mimetypes.guess_type(n)[0] or 'image/jpeg',
                ),
            )
            for n in group
        ]
        resp = client.post(
            '/ingest/batch',
            files=files,
            data={
                'image_paths': json.dumps(list(group)),
                'image_ids': json.dumps(list(group)),
                'skip_duplicates': 'true',
            },
        )
        if resp.is_error:
            msg = f'/ingest/batch {resp.status_code}: {resp.text[:500]}'
            raise RuntimeError(msg)
        body = resp.json()
        done += int(body['processed']) + int(body['duplicates'])
        if image_ids is not None:
            failed = {e['image_id'] for e in body.get('error_details') or []}
            image_ids.extend(n for n in group if n not in failed)
    return done


def embed_probe(client: httpx.Client, dataset: Path, name: str) -> dict[str, Any]:
    """The width and ``encoder`` of the image and text embed answers."""
    path = photo_path(dataset, name)
    image = client.post('/embed/image', files={'image': (name, path.read_bytes(), 'image/jpeg')})
    image.raise_for_status()
    text = client.post('/embed/text', json={'text': 'a photo of a dog'})
    text.raise_for_status()
    img, txt = image.json(), text.json()
    return {
        'image_width': len(img['embedding']),
        'text_width': len(txt['embedding']),
        'image_encoder': img.get('encoder'),
        'text_encoder': txt.get('encoder'),
    }


def search_names(client: httpx.Client, query: str) -> list[str]:
    resp = client.post('/search/text', params={'text': query, 'top_k': TOP_K})
    resp.raise_for_status()
    return [r['image_path'] for r in resp.json()['results']]


def measure(client: httpx.Client, dataset: Path) -> dict[str, Any]:
    """Ingest the whole truth set, then probe the embeds and measure the search."""
    truth = load_truth(dataset / 'coco_gt.json')
    names = sorted(truth)
    ingest(client, dataset, names)
    mean, per = mean_precision(lambda q: search_names(client, q), truth)
    return {
        'photos': len(names),
        'categories': len(per),
        **embed_probe(client, dataset, names[0]),
        'precision_at_10': mean,
        'per_category': per,
    }


def core_encoder_named(client: httpx.Client) -> str | None:
    """What the service information says the core routes use (``None`` on a stack with no field)."""
    resp = client.get('/')
    resp.raise_for_status()
    named: str | None = resp.json().get('models', {}).get('core_encoder')
    return named


def require_served_encoder(client: httpx.Client, encoder: str) -> None:
    """Refuse to measure when the service names another encoder: its number would be wrong."""
    named = core_encoder_named(client)
    if named != encoder:
        msg = f'GET / names core_encoder {named!r}, expected {encoder!r}: nothing measured'
        raise CheckError(msg)


def check_run(client: httpx.Client, result: dict[str, Any], encoder: str) -> list[str]:
    """The failed checks of a run against one encoder (empty = all hold)."""
    failed: list[str] = []
    named = core_encoder_named(client)
    if named != encoder:
        failed.append(f'GET / names core_encoder {named!r}, expected {encoder!r}')
    failed.extend(
        f'/embed/{what} width {result[f"{what}_width"]}, expected {WIDTHS[encoder]}'
        for what in ('image', 'text')
        if result[f'{what}_width'] != WIDTHS[encoder]
    )
    if not result['image_encoder'] or result['image_encoder'] != result['text_encoder']:
        failed.append(
            f'encoder of /embed/image {result["image_encoder"]!r} and /embed/text '
            f'{result["text_encoder"]!r} must be one non-empty value'
        )
    return failed


def diff_report(result: Mapping[str, Any], baseline: Mapping[str, Any]) -> str:
    delta = result['precision_at_10'] - baseline['precision_at_10']
    return (
        f'precision at 10: {result["precision_at_10"]:.4f} '
        f'(baseline {baseline["precision_at_10"]:.4f}, difference {delta:+.4f})'
    )


class StepTimeoutError(CheckError):
    """A docker command did not finish in time; the stack may be half-switched."""


def _docker(
    args: Sequence[str], env: Mapping[str, str], timeout_s: float
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # nosec B603 - a docker argv built from this script's own arguments
            list(args),
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f'`{" ".join(args)}` did not finish within {timeout_s:.0f} s'
        raise StepTimeoutError(msg) from exc


def migrate_argv(compose: Sequence[str]) -> list[str]:
    """The ``db-migrate`` one-shot: it aligns the spaces of ``core`` with ``OP_CORE_ENCODER`` and
    refuses (exit 1, ``REFUSAL`` in its output) while ``core`` holds photos of the other encoder.
    ``api-py`` never refuses: its start only logs the problem and ``/ready`` answers 503, so a
    restart loop cannot hide it (``src/app/lifespan.py``)."""
    return [*compose, 'run', '--rm', '--no-deps', '-T', MIGRATE_SERVICE]


def recreate_argv(compose: Sequence[str], wait_timeout_s: float) -> list[str]:
    """Recreate the services that read ``OP_CORE_ENCODER`` and wait for them to be running and
    healthy, bounded by compose itself (``up --wait --wait-timeout``, which implies ``-d``)."""
    return [
        *compose,
        'up',
        '--no-deps',
        '--force-recreate',
        '--wait',
        '--wait-timeout',
        str(round(wait_timeout_s)),
        *ENCODER_SERVICES,
    ]


def _probe(run: Run, argv: Sequence[str]) -> str | None:
    """The trimmed output of a read-only docker command, ``None`` when it fails or is too slow."""
    try:
        done = run(argv, {}, STATE_TIMEOUT_S)
    except StepTimeoutError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def stack_state(run: Run, compose: Sequence[str]) -> list[str]:
    """One line per service that reads ``OP_CORE_ENCODER``: its container state and the encoder it
    runs with, so a half-switched stack is named, not guessed."""
    lines = []
    for service in ENCODER_SERVICES:
        state = _probe(run, [*compose, 'ps', '-a', '--format', '{{.State}} ({{.Status}})', service])
        encoder = _probe(run, [*compose, 'exec', '-T', service, 'printenv', 'OP_CORE_ENCODER'])
        if encoder is None:
            shown = 'unknown (no running container answered)'
        else:
            shown = encoder or 'unset (pe)'
        lines.append(f'{service}: {state or "no container"}, OP_CORE_ENCODER={shown}')
    return lines


def switch(
    client: httpx.Client,
    dataset: Path,
    *,
    to: str,
    compose: Sequence[str],
    step_timeout_s: float = STEP_TIMEOUT_S,
    run: Run = _docker,
    wait_ready: Callable[[httpx.Client], None] | None = None,
    report: Callable[[str], None] = print,
) -> list[str]:
    """Switch the stack to ``to``; returns the failed checks (empty = the switch behaved).

    Order: ``db-migrate`` with the new value must refuse (core holds the other encoder's photos);
    the photos are erased through the API; ``db-migrate`` aligns the empty core; ``api-py`` and the
    two workers that read the setting are recreated together. When a step after the first fails or
    times out, ``report`` gets one line per service with its state and encoder: the stack is left
    as it is and the caller sees exactly what runs what."""
    wait = wait_ready or _wait_ready
    failed: list[str] = []
    names = sorted(load_truth(dataset / 'coco_gt.json'))[:SWITCH_PHOTOS]
    ids: list[str] = []
    ingest(client, dataset, names, ids)
    env = {'OP_CORE_ENCODER': to}
    migrate = migrate_argv(compose)

    def stopped(reason: str) -> list[str]:
        failed.append(reason)
        for line in stack_state(run, compose):
            report(line)
        return failed

    try:
        refused = run(migrate, env, step_timeout_s)
        if refused.returncode == 0 or REFUSAL not in refused.stdout + refused.stderr:
            failed.append(
                'db-migrate did not refuse to align core with photos of the other encoder'
            )
        for image_id in ids:
            client.delete(f'/query/image/{image_id}').raise_for_status()
        aligned = run(migrate, env, step_timeout_s)
        if aligned.returncode != 0:
            return stopped(
                f'db-migrate did not align core with {to}: {aligned.stderr.strip()[-300:]}'
            )
        up = run(recreate_argv(compose, step_timeout_s), env, step_timeout_s + GRACE_S)
        if up.returncode != 0:
            return stopped(
                f'{", ".join(ENCODER_SERVICES)} did not start: {up.stderr.strip()[-300:]}'
            )
        wait(client)
    except CheckError as exc:  # a step timed out, or /ready never answered
        return stopped(str(exc))
    ingest(client, dataset, names)
    named = core_encoder_named(client)
    if named != to:
        failed.append(f'GET / names core_encoder {named!r} after the switch, expected {to!r}')
    return failed


def _wait_ready(client: httpx.Client) -> None:
    deadline = time.monotonic() + READY_DEADLINE_S
    while time.monotonic() < deadline:
        try:
            if client.get('/ready').status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2.0)
    msg = f'/ready did not answer 200 within {READY_DEADLINE_S:.0f} s'
    raise CheckError(msg)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    for name in ('record', 'run', 'switch'):
        s = sub.add_parser(name)
        s.add_argument('--api', default='http://127.0.0.1:4603')
        api_auth.add_api_key_argument(s)
        s.add_argument('--dataset', type=Path, required=True)
    sub.choices['record'].add_argument('--out', type=Path, required=True)
    sub.choices['run'].add_argument('--encoder', choices=sorted(WIDTHS), required=True)
    sub.choices['run'].add_argument('--baseline', type=Path)
    sub.choices['switch'].add_argument('--to', choices=sorted(WIDTHS), required=True)
    sub.choices['switch'].add_argument('--compose-project', required=True)
    sub.choices['switch'].add_argument('--compose-file', action='append', default=[])
    sub.choices['switch'].add_argument(
        '--step-timeout',
        type=float,
        default=STEP_TIMEOUT_S,
        help='seconds a docker step may take: the db-migrate run, and the recreate (compose '
        '--wait-timeout; this script allows 60 s more before it gives up). Default %(default)s',
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    with httpx.Client(
        headers=api_auth.headers_for(args.api, args), base_url=args.api, timeout=TIMEOUT_S
    ) as client:
        if args.mode == 'record':
            result = measure(client, args.dataset)
            args.out.write_text(json.dumps(result, indent=2))
            print(
                f'recorded: precision at 10 {result["precision_at_10"]:.4f}, widths {result["image_width"]}/{result["text_width"]}'
            )
            return 0
        if args.mode == 'run':
            try:
                require_served_encoder(client, args.encoder)
            except CheckError as exc:
                print(f'FAIL {exc}')
                return 1
            result = measure(client, args.dataset)
            failed = check_run(client, result, args.encoder)
            print(
                f'precision at 10: {result["precision_at_10"]:.4f} over {result["categories"]} categories'
            )
            if args.baseline:
                print(diff_report(result, json.loads(args.baseline.read_text())))
        else:
            compose = ['docker', 'compose', '-p', args.compose_project]
            for f in args.compose_file:
                compose += ['-f', f]
            failed = switch(
                client,
                args.dataset,
                to=args.to,
                compose=compose,
                step_timeout_s=args.step_timeout,
                report=lambda line: print(f'STATE {line}'),
            )
    for line in failed:
        print(f'FAIL {line}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())

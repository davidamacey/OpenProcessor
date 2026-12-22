#!/usr/bin/env python3
"""Throwaway fixtures for the docs screenshots that need a write.

The capture script (`capture_docs_screenshots.py`) is read-only by
construction. A few slots show a state that only exists after a write
(a combine job, a paused project, a bulk run). Those writes happen here,
and ONLY against projects whose slug starts with `cwlife-` (every write
asserts the prefix first; a combine may only read `default` or `cwlife-`
sources and writes a `cwlife-` target). `teardown` deletes every `cwlife-`
project and waits for the asynchronous delete to finish. `setup`, `bulk` and
`life` print the `export` lines the capture reads, and all may run again.

    python3 frontend/scripts/docs_screenshot_fixtures.py setup    --base-url http://localhost:5184
    python3 frontend/scripts/docs_screenshot_fixtures.py teardown --base-url http://localhost:5184

The one exception to the prefix is `config`: it makes the two public projects
of the config-editor and VLM-off slots, `coco-editors` and `coco-vlm-off`
(docs_screenshots/seed.py), when the backend does not hold them. `slugs` only
reads: it prints the project slugs that match a pattern, for `--public-projects`.

`bulk` and `life` upload PUBLIC images to their own projects over the API; the
images are read here, from `--images` (default: data/samples/coco_va/images, what
`make sample-coco` fetches). `bulk` leaves a folder run going and a finished run with two
missing files, for the large-folder ingest guide. `life` makes the project of the
ingest policy, open-vocabulary, source and embedding slots: a wheel region
profile, a policy that embeds cars and trucks only, an open-vocabulary set and
one scanned folder source.

    python3 frontend/scripts/docs_screenshot_fixtures.py bulk --base-url http://localhost:5184
    python3 frontend/scripts/docs_screenshot_fixtures.py life --base-url http://localhost:5184
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

from docs_screenshots import seed, signin
from docs_screenshots.ctx import EDITORS_PROJECT, VLM_OFF_PROJECT


PREFIX = 'cwlife-'
API = '/curation'

# slug -> why it exists
SRC = 'cwlife-src'  # empty combine source
PAUSED = 'cwlife-paused'  # shows the paused chip on /projects
MERGED = 'cwlife-merged'  # combine targets: cwlife-merged-<epoch>

PUBLIC_IMAGES = seed.DEFAULT_SAMPLES / 'coco_va' / 'images'
BULK_IMAGES = 200  # the run is still going when it is pictured, and an upload stays under 50 MB
LIFE_IMAGES = 60
OPEN_VOCAB_SET = {
    'display_name': 'Vehicle parts',
    'targets': [
        {'prompt': prompt, 'class_name': prompt, 'min_score': 0.5}
        for prompt in ('wheel', 'side mirror', 'headlight')
    ],
}


def call(
    base: str, method: str, path: str, body: dict | None = None, upload: bytes | None = None
) -> tuple[int, dict]:
    """One API call: a JSON ``body``, or ``upload`` as the ``file`` of a form."""
    data = json.dumps(body).encode() if body is not None else None
    content_type = 'application/json'
    if upload is not None:
        boundary = uuid.uuid4().hex
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="images.zip"\r\n'
            'Content-Type: application/zip\r\n\r\n'
        )
        data = head.encode() + upload + f'\r\n--{boundary}--\r\n'.encode()
        content_type = f'multipart/form-data; boundary={boundary}'
    req = urllib.request.Request(
        base.rstrip('/') + API + path,
        data=data,
        method=method,
        headers={
            **signin.live_auth.sign_in_headers(base.rstrip('/')),
            **({'content-type': content_type} if data else {}),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {'raw': raw.decode(errors='replace')[:300]}


def assert_cwlife(slug: str) -> None:
    if not slug.startswith(PREFIX):
        sys.exit(f'refusing to write to non-{PREFIX} project {slug!r}')


def write(base: str, method: str, slug: str, path: str, body: dict | None = None) -> dict:
    """A write scoped to one project; asserts the throwaway prefix first."""
    assert_cwlife(slug)
    status, out = call(base, method, f'/projects/{slug}{path}', body)
    print(f'  {method} /projects/{slug}{path} -> {status}')
    if status >= 300:
        sys.exit(f'failed: {out}')
    return out


def create_project(base: str, slug: str, name: str) -> None:
    assert_cwlife(slug)
    status, out = call(
        base,
        'POST',
        '/projects',
        {'slug': slug, 'display_name': name, 'description': 'Docs screenshot fixture'},
    )
    print(f'  POST /projects {slug} -> {status}')
    if status >= 300:
        sys.exit(f'failed: {out}')


def wait_active(base: str, slug: str) -> None:
    for _ in range(60):
        status, out = call(base, 'GET', f'/projects/{slug}')
        if status == 200 and out.get('project', out).get('status') in (None, 'active', 'paused'):
            return
        time.sleep(1)


def setup(base: str) -> None:
    for slug in (SRC, PAUSED):
        _ensure(base, slug)
    status, out = call(base, 'GET', f'/projects/{PAUSED}')
    if out.get('project', out).get('status') != 'paused':
        write(base, 'POST', PAUSED, '/pause', {})
    # Combine only `default` / `cwlife-` sources into a new `cwlife-` target.
    merged = f'{MERGED}-{int(time.time())}'
    sources = [{'project': 'default'}, {'project': SRC}]
    assert all(s['project'] == 'default' or s['project'].startswith(PREFIX) for s in sources)
    assert_cwlife(merged)
    body = {'sources': sources, 'target': {'slug': merged, 'display_name': merged}}
    status, prev = call(base, 'POST', '/projects/combine/preview', body)  # read-only
    if status >= 300 or not prev.get('ok'):
        sys.exit(f'combine preview refused: {json.dumps(prev)[:300]}')
    status, out = call(
        base, 'POST', '/projects/combine', {**body, 'expected_preview_sha': prev['preview_sha']}
    )
    print(f'  POST /projects/combine -> {status} {json.dumps(out)[:200]}')
    if status >= 300:
        sys.exit('combine failed')
    print(f'export COMBINE_JOB_ID={out["job_id"]}')


def config(base: str) -> None:
    """The two public projects of the config-editor and VLM-off slots, when missing."""
    calls = seed.make_call(base)
    for slug, make in ((EDITORS_PROJECT, seed.seed_editors), (VLM_OFF_PROJECT, seed.seed_vlm_off)):
        status, _ = call(base, 'GET', f'/projects/{slug}')
        if status == 404:
            make(calls)


def slugs(base: str, pattern: str) -> None:
    status, out = call(base, 'GET', '/projects?include_archived=true')
    if status >= 300:
        sys.exit(f'failed: {out}')
    match = re.compile(pattern)
    print(','.join(p['slug'] for p in out['projects'] if match.fullmatch(p['slug'])))


def _ensure(base: str, slug: str) -> None:
    assert_cwlife(slug)
    status, _ = call(base, 'GET', f'/projects/{slug}')
    if status == 404:
        create_project(base, slug, slug)
    wait_active(base, slug)


def public_images(folder: Path, count: int) -> list[Path]:
    found = sorted(p for p in folder.glob('*.jpg'))[:count]
    if not found:
        sys.exit(f'no .jpg images in {folder}: fetch the public sample (make sample-coco)')
    return found


def upload_files(base: str, slug: str, files: dict[str, bytes]) -> str:
    """Put files in the project's own upload folder; returns the server folder they are in."""
    assert_cwlife(slug)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as z:
        for name, data in files.items():
            z.writestr(name, data)
    status, out = call(
        base, 'POST', f'/projects/{slug}/datasets/uploads', upload=archive.getvalue()
    )
    print(f'  POST /projects/{slug}/datasets/uploads ({len(files)} files) -> {status}')
    if status >= 300:
        sys.exit(f'failed: {out}')
    for _ in range(300):
        _, job = call(base, 'GET', f'/projects/{slug}/jobs/{out["job_id"]}')
        path = (job.get('result') or {}).get('dataset_path')
        if path:
            return path
        if job.get('error'):
            break
        time.sleep(1)
    sys.exit(f'the upload was not extracted: {json.dumps(job)[:300]}')


def bulk(base: str, images: Path) -> None:
    """Start a folder run (left running for the screenshot) and a manifest run
    with two missing paths (so the failures list has rows). Both go to fresh
    projects (a deleted slug is retired for good, and re-ingesting stored images
    is all duplicates and ends in a second). Run the capture right after: the
    folder run takes about half a minute."""
    many = public_images(images, BULK_IMAGES)
    few = many[:10]
    stamp = int(time.time())
    run, fail = f'cwlife-bulk-run-{stamp}', f'cwlife-bulk-fail-{stamp}'
    _ensure(base, fail)
    folder = upload_files(base, fail, {p.name: p.read_bytes() for p in few})
    lines = [f'{folder}/{n}' for n in (*(p.name for p in few), 'missing_1.jpg', 'missing_2.jpg')]
    manifest = upload_files(base, fail, {'manifest.txt': '\n'.join(lines).encode()})
    write(base, 'POST', fail, '/ingest/bulk', {'manifest': f'{manifest}/manifest.txt'})
    _ensure(base, run)
    folder = upload_files(base, run, {p.name: p.read_bytes() for p in many})
    write(
        base,
        'POST',
        run,
        '/ingest/bulk',
        {'folder': folder, 'batch_size': 1, 'concurrency': 1},
    )  # slow enough to catch mid-run
    print(f'export BULK_RUN_PROJECT={run} BULK_FAIL_PROJECT={fail}')


def life(base: str, images: Path) -> None:
    """The project of the ingest-policy, open-vocabulary, source and embedding slots."""
    photos = public_images(images, LIFE_IMAGES)
    slug = f'cwlife-{int(time.time())}-x'
    _ensure(base, slug)
    write(base, 'POST', slug, '/classes/seed_from_detector', {'dry_run': False})
    seed.create_wheel_profile(seed.make_call(base), slug, 'wheels', activate=True)
    policy = {'embedding': {'mode': 'selected', 'classes': ['car', 'truck']}}
    write(base, 'PUT', slug, '/ingest/policy', {**policy, 'expected_revision': 0})
    write(base, 'POST', slug, '/open_vocab', {'name': 'vehicle_parts', 'body': OPEN_VOCAB_SET})
    folder = upload_files(base, slug, {p.name: p.read_bytes() for p in photos})
    made = write(
        base,
        'POST',
        slug,
        '/ingest/sources',
        {'name': 'Sample photos', 'backend': 'folder', 'folder': folder},
    )
    source = f'/projects/{slug}/ingest/sources/{made["source_id"]}'
    time.sleep(10)  # a scan leaves out a file written in the last seconds
    write(base, 'POST', slug, f'/ingest/sources/{made["source_id"]}/run', {})
    for _ in range(300):
        counts = call(base, 'GET', source)[1].get('counts', {})
        if counts.get('done', 0) + counts.get('failed', 0) + counts.get('dead', 0) >= len(photos):
            break
        time.sleep(1)
    else:
        sys.exit(f'the source did not finish: {counts}')
    print(f'export LIFE_PROJECT={slug}')


def teardown(base: str) -> None:
    status, out = call(base, 'GET', '/projects?include_archived=true')
    slugs = [p['slug'] for p in out.get('projects', []) if p['slug'].startswith(PREFIX)]
    for slug in slugs:
        assert_cwlife(slug)
        # A paused project may need resuming? Deleting is guarded by a typed
        # confirmation equal to the slug.
        status, out = call(base, 'DELETE', f'/projects/{slug}?confirm={slug}')
        print(
            f'  DELETE /projects/{slug} -> {status} {"" if status < 300 else json.dumps(out)[:300]}'
        )
    for _ in range(120):
        status, out = call(base, 'GET', '/projects?include_archived=true')
        left = [p['slug'] for p in out.get('projects', []) if p['slug'].startswith(PREFIX)]
        if not left:
            print('no cwlife-* project remains')
            return
        time.sleep(2)
    sys.exit(f'still present after waiting: {left}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['setup', 'teardown', 'bulk', 'life', 'config', 'slugs'])
    ap.add_argument('--base-url', required=True)
    ap.add_argument(
        '--images', type=Path, default=PUBLIC_IMAGES, help='bulk, life: a folder of public images'
    )
    ap.add_argument('--match', help='slugs: a regular expression a whole slug must match')
    a = ap.parse_args()
    if a.command in ('bulk', 'life'):
        {'bulk': bulk, 'life': life}[a.command](a.base_url, a.images)
    elif a.command == 'slugs':
        if not a.match:
            sys.exit('slugs needs --match')
        slugs(a.base_url, a.match)
    else:
        {'setup': setup, 'teardown': teardown, 'config': config}[a.command](a.base_url)


if __name__ == '__main__':
    main()

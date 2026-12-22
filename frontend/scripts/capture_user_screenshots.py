#!/usr/bin/env python3
"""Screenshots of the signed-in app for the docs-site user pages.

Signs in as a DEMO account (never the install owner: the script refuses an owner session) on an
install that holds public sample data only, and writes WebP files into a folder of the docs site.
Run it on an install you prepared for the purpose: a demo user, one library with public photos,
one workspace with COCO photos. A project is opened only by its members, so the account must own
both. `--round-install` is for a release round's own throwaway install on this host, whose owner
is a generated account and owns the seeded projects: there the owner session is accepted.

A run takes no picture when the account cannot open both projects, and fails when a shot's id is
not listed by the library. Every PNG-sized look of the result must be checked by eye before it is
committed (names in switchers, lists and the admin user list).

Usage:
    frontend/e2e/.venv/bin/python frontend/scripts/capture_user_screenshots.py \\
        --base-url https://host:5185 --email demo@example.test --password-file PATH \\
        --library family-photos --workspace coco-demo --out docs-site/static/img/screenshots/app \\
        [--only photos search ...] [--insecure]

Each shot is a name, a path template and optional steps. `{p}` is the library, `{w}` the workspace;
`{photo}`, `{person}`, `{memory}`, `{album}`, `{smart}`, `{video}`, `{print}` and `{event}` are the first
of their kind the API lists. A shot with `phone: true` is also taken at 430 px wide.
"""

from __future__ import annotations

import argparse
import io
import string
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import Page, sync_playwright


@dataclass
class Shot:
    name: str
    path: str
    steps: list[tuple[str, ...]] = field(default_factory=list)
    phone: bool = False
    workspace: bool = False
    clip_height: int | None = None


L = '/p/{p}/library'
W = '/p/{w}'
SHOTS: list[Shot] = [
    Shot('library-photos', L, phone=True),
    Shot('library-ingest', '/p/{p}/ingest'),
    Shot('library-photo', L + '/photo/{photo}', phone=True),
    Shot(
        'library-search',
        L + '/search',
        [('fill', 'input[type=search], input[type=text]', 'dog'), ('press', 'Enter')],
    ),
    Shot('library-people', L + '/people'),
    Shot('library-person', L + '/people/{person}'),
    Shot('library-places', L + '/places'),
    Shot('library-map', L + '/places', [('click', 'text=Map')]),
    Shot('library-memories', L + '/memories'),
    Shot('library-memory', L + '/memories/{memory}'),
    Shot('library-events', L + '/events', [('click', 'text=Every day')]),
    Shot('library-albums', L + '/albums'),
    Shot('library-album', L + '/albums/{album}'),
    Shot('library-share-dialog', L + '/albums/{album}', [('click', 'button:has-text("Share")')]),
    Shot('library-smart-albums', L + '/smart-albums'),
    Shot('library-sharing', L + '/sharing'),
    Shot('library-videos', L + '/videos'),
    Shot('library-video', L + '/videos/{video}'),
    Shot('library-folders', L + '/folders'),
    Shot('library-keywords', L + '/keywords'),
    Shot('library-vehicles', L + '/vehicles'),
    Shot('library-stacks', L + '/stacks', [('click', 'text=Find near copies'), ('wait', '9000')]),
    Shot(
        'library-duplicates',
        L + '/duplicates',
        [('click', 'text=Find duplicates'), ('wait', '6000')],
    ),
    Shot('library-cleanup', L + '/cleanup'),
    Shot('library-exclusions', L + '/exclusions'),
    Shot('library-trash', L + '/trash'),
    Shot('library-hidden', L + '/hidden'),
    Shot('library-locked', L + '/locked'),
    Shot('library-imports', L + '/imports'),
    Shot('library-metadata', L + '/metadata'),
    Shot('library-rules', L + '/rules'),
    Shot('library-statistics', L + '/statistics'),
    Shot('library-health', L + '/health'),
    Shot('library-backup', L + '/backup', clip_height=572),
    Shot('library-jobs', L + '/jobs'),
    Shot('library-phones', L + '/phones'),
    Shot('library-outbound', L + '/outbound'),
    Shot('library-settings', L + '/settings'),
    Shot('library-prints', L + '/prints'),
    Shot('library-print', L + '/prints/{print}', [('wheel', '620')]),
    Shot('library-calendars', L + '/calendars'),
    Shot('library-music', L + '/music'),
    Shot('account', '/account', phone=True),
    Shot('account-sign-in', '/account?tab=sign-in'),
    Shot('account-sessions', '/account?tab=sessions', [('mask_addresses',)]),
    Shot('account-api-keys', '/account?tab=api-keys'),
    Shot('admin-users', '/admin/users'),
    Shot('admin-add-user', '/admin/users', [('click', 'button:has-text("Add a user")')]),
    Shot('admin-audit', '/admin/audit', [('mask_addresses',)]),
    Shot('connect-phone', '/connect/phone', phone=True),
    Shot('workspace-dashboard', W + '/dashboard', workspace=True),
    Shot('workspace-ingest', W + '/ingest', workspace=True),
    Shot('workspace-clusters', W + '/workspace', workspace=True),
    Shot(
        'workspace-review',
        W + '/workspace?view=review',
        [('click', 'text=Check machine labels'), ('wait', '2500')],
        workspace=True,
    ),
    Shot('workspace-gallery', W + '/workspace?view=gallery', workspace=True),
    Shot('workspace-classes', W + '/classes', workspace=True),
    Shot('workspace-train', W + '/train', workspace=True),
    Shot('workspace-export', W + '/export', workspace=True),
    Shot('workspace-models', W + '/models', workspace=True),
    Shot('workspace-settings', W + '/settings', workspace=True),
    Shot('workspace-quality', W + '/quality/ready', workspace=True),
]


MASK_ADDRESSES = """() => {
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = w.nextNode(); n; n = w.nextNode()) {
    n.nodeValue = n.nodeValue.replace(/\\b\\d{1,3}(\\.\\d{1,3}){3}\\b/g, '192.0.2.10');
  }
}"""


def first(page: Page, url: str, key: str) -> str | None:
    """The first id of a list route, or None when the list is empty."""
    r = page.request.get(url)
    if not r.ok:
        return None
    body = r.json()
    for v in body.values():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return str(v[0].get(key))
    return None


def resolve(page: Page, base: str, lib: str) -> dict[str, str | None]:
    api = f'{base}/curation/projects/{lib}/library'
    ids: dict[str, str | None] = {}
    buckets = page.request.get(f'{api}/timeline/buckets').json().get('buckets', [])
    ids['photo'] = None
    if buckets:
        got = page.request.get(f'{api}/timeline/photos?bucket={buckets[0]["key"]}').json()
        ids['photo'] = got['photos'][0]['image_id'] if got.get('photos') else None
    ids['person'] = first(page, f'{api}/people', 'person_id')
    ids['memory'] = first(page, f'{api}/memories', 'memory_id')
    albums = page.request.get(f'{api}/albums').json().get('albums', [])
    ids['album'] = next(
        (a['album_id'] for a in albums if a.get('title') != 'Favorites' and a.get('album_id')), None
    )
    ids['smart'] = first(page, f'{api}/smart_albums', 'smart_album_id')
    ids['video'] = first(page, f'{api}/videos', 'image_id')
    ids['print'] = first(page, f'{api}/prints', 'print_id')
    ids['event'] = first(page, f'{api}/events?kind=event', 'event_id')
    return ids


def missing_ids(template: str, ids: dict[str, str | None]) -> list[str]:
    """The ids a path template names that the library lists none of."""
    named = [name for _, name, _, _ in string.Formatter().parse(template) if name]
    return [name for name in named if name not in ('p', 'w') and not ids.get(name)]


def run_steps(page: Page, steps: list[tuple[str, ...]]) -> None:
    for step in steps:
        if step[0] == 'click':
            page.locator(step[1]).first.click()
        elif step[0] == 'fill':
            page.locator(step[1]).first.fill(step[2])
        elif step[0] == 'press':
            page.keyboard.press(step[1])
        elif step[0] == 'wheel':
            page.mouse.move(700, 500)
            page.mouse.wheel(0, int(step[1]))
        elif step[0] == 'wait':
            page.wait_for_timeout(int(step[1]))
        elif step[0] == 'mask_addresses':
            page.evaluate(MASK_ADDRESSES)
        page.wait_for_timeout(1500)


def save_webp(png: bytes, dest: Path, clip_height: int | None = None) -> None:
    img = Image.open(io.BytesIO(png)).convert('RGB')
    if clip_height:
        img = img.crop((0, 0, img.width, min(clip_height, img.height)))
    img.save(dest, 'WEBP', quality=84, method=6)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--email', required=True)
    ap.add_argument('--password-file', required=True)
    ap.add_argument('--library', required=True)
    ap.add_argument('--workspace', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*', default=[])
    ap.add_argument(
        '--insecure', action='store_true', help='accept a certificate the browser does not trust'
    )
    ap.add_argument(
        '--round-install',
        action='store_true',
        help="a release round's own install on this host: accept its generated owner account",
    )
    a = ap.parse_args()
    if a.round_install and urlsplit(a.base_url).hostname not in ('localhost', '127.0.0.1'):
        ap.error('--round-install names an install on this host (localhost)')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    password = Path(a.password_file).read_text().strip()
    taken = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            args=[
                '--use-angle=swiftshader',
                '--enable-unsafe-swiftshader',
                '--ignore-gpu-blocklist',
            ]
        )
        ctx = browser.new_context(
            viewport={'width': 1440, 'height': 900}, ignore_https_errors=a.insecure
        )
        page = ctx.new_page()
        page.goto(a.base_url + '/login')
        page.wait_for_load_state('networkidle')
        for width, height in ((1440, 900), (430, 932)):
            if not a.only or 'login' in a.only:
                page.set_viewport_size({'width': width, 'height': height})
                page.wait_for_timeout(600)
                save_webp(page.screenshot(), out / f'login-{width}.webp')
                taken += 1
        page.set_viewport_size({'width': 1440, 'height': 900})
        page.fill('input[type=email]', a.email)
        page.fill('input[type=password]', password)
        page.keyboard.press('Enter')
        page.wait_for_url(lambda u: '/login' not in u, timeout=20000)
        session = page.request.get(a.base_url + '/curation/auth/session').json()
        if session['user']['is_owner'] and not a.round_install:
            print('refusing: this is the install owner; use a demo account', file=sys.stderr)
            return 2
        for slug in (a.library, a.workspace):
            if not page.request.get(f'{a.base_url}/curation/projects/{slug}').ok:
                print(f'refusing: this account cannot open project {slug}', file=sys.stderr)
                return 2
        ids = resolve(page, a.base_url, a.library)
        missed: list[str] = []
        for shot in SHOTS:
            if a.only and shot.name not in a.only:
                continue
            if missing := missing_ids(shot.path, ids):
                print(f'not captured: {shot.name}: the library lists no {missing}', file=sys.stderr)
                missed.append(shot.name)
                continue
            path = shot.path.format(p=a.library, w=a.workspace, **ids)
            widths = [(1440, 900)] + ([(430, 932)] if shot.phone else [])
            for width, height in widths:
                page.set_viewport_size({'width': width, 'height': height})
                page.goto(a.base_url + path)
                page.wait_for_load_state('networkidle')
                page.wait_for_timeout(1500)
                run_steps(page, shot.steps)
                save_webp(page.screenshot(), out / f'{shot.name}-{width}.webp', shot.clip_height)
                taken += 1
        browser.close()
    print('captured', taken)
    if missed:
        print(f'FAILED shots: {missed}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

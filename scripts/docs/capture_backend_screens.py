#!/usr/bin/env python3
"""Capture the docs-site "backend in action" screenshots.

Two subcommands, both against a stack holding public sample data only:

``traffic``
    Read-only inference load against the API (``/detect``, ``/embed/*``,
    ``/ocr/predict``, ``/faces/*``, ``/analyze``) with public COCO val2017
    images, so the Grafana and Prometheus panels have live data. Nothing is
    ingested, labeled, indexed or deleted.

``capture``
    1600-px-wide PNGs of every tool the stack ships:

    * ``swagger.png``: the Swagger UI endpoint groups at ``/docs``;
    * ``prometheus-targets.png``: Prometheus scrape targets;
    * ``grafana-<uid>.png``: each provisioned Grafana dashboard (dark theme,
      kiosk mode, last 5 minutes by default);
    * ``mlflow-experiments.png``, ``mlflow-run.png``, ``mlflow-compare.png``.

    Grafana needs a viewer login. The script never reads a ``.env`` file:
    it takes ``DOCS_GRAFANA_TOKEN`` (a service-account token) or
    ``DOCS_GRAFANA_USER`` + ``DOCS_GRAFANA_PASSWORD`` from the environment,
    sends them only to the Grafana origin, and never prints them. Without
    either, the Grafana captures are skipped.

Every URL is refused if its port is in 4600-4799 (ports reserved for
non-public stacks). ``--round-install-base PORT`` names a release round's own
install instead: then every URL must be one of its 20 ports on this host.
Needs Playwright with Chromium inside a venv.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import itertools
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_hero_frames import _guard_api, _multipart

from scripts.lib import api_auth


if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page


WIDTH = 1600
MANIFEST = Path(__file__).resolve().parents[1] / 'datasets/manifests/coco_va_200.json'
COCO_HOST = 'http://images.cocodataset.org'
# The default stack's ports, and the size of the block a release round gives one install
# (scripts/test/lib/round_preflight.sh).
DEFAULT_STACK_PORTS = range(4600, 4620)
INSTALL_PORTS = 20
# Read-only routes only; /embed/image is read-only.
TRAFFIC_ROUTES = [
    '/detect',
    '/embed/image',
    '/ocr/predict',
    '/faces/detect',
    '/faces/recognize',
    '/analyze',
]
TEXT_QUERIES = ['a person riding a bicycle', 'a red bus on a city street', 'a dog on a sofa']


def _public_images(cache: Path, n: int) -> list[tuple[str, bytes]]:
    """``n`` Attribution-licensed COCO val2017 images from the manifest."""
    cache.mkdir(parents=True, exist_ok=True)
    rows = [
        r for r in json.loads(MANIFEST.read_text()) if r['license_name'] == 'Attribution License'
    ]
    rows.sort(key=lambda r: r['image_id'])
    out = []
    for row in rows[:: max(1, len(rows) // n)][:n]:
        path = cache / row['file_name']
        if not path.exists():
            urllib.request.urlretrieve(f'{COCO_HOST}/{row["split"]}/{row["file_name"]}', path)  # nosec B310  URL is the local API or the public COCO host
        out.append((row['file_name'], path.read_bytes()))
    return out


def _post(url: str, body: bytes, ctype: str, auth: dict[str, str]) -> int:
    req = urllib.request.Request(
        url, data=body, method='POST', headers={'Content-Type': ctype, **auth}
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:  # nosec B310  URL is the local API or the public COCO host
            resp.read()
            status: int = resp.status
            return status
    except urllib.error.HTTPError as exc:
        return exc.code


def traffic(api: str, seconds: int, workers: int, cache: Path, auth: dict[str, str]) -> None:
    images = _public_images(cache, 24)
    deadline = time.monotonic() + seconds
    jobs = itertools.cycle(
        [(route, img) for img in images for route in TRAFFIC_ROUTES] + [('/embed/text', None)]
    )
    counts: dict[str, int] = {}

    def one(job: tuple[str, tuple[str, bytes] | None]) -> tuple[str, int]:
        route, img = job
        if img is None:
            body = json.dumps({'text': random.choice(TEXT_QUERIES)}).encode()
            return route, _post(f'{api}{route}', body, 'application/json', auth)
        body, ctype = _multipart('image', img[0], img[1])
        return route, _post(f'{api}{route}', body, ctype, auth)

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        pending = {pool.submit(one, next(jobs)) for _ in range(workers)}
        while pending:
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                route, status = fut.result()
                key = f'{route} {status}'
                counts[key] = counts.get(key, 0) + 1
                if time.monotonic() < deadline:
                    pending.add(pool.submit(one, next(jobs)))
    for key in sorted(counts):
        print(f'{counts[key]:6d}  {key}')


def _get_json(
    url: str, headers: dict[str, str] | None = None, body: dict[str, Any] | None = None
) -> Any:  # a JSON document: object or array depending on the endpoint
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {'Content-Type': 'application/json', **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method='POST' if data else 'GET')
    with urllib.request.urlopen(req, timeout=60) as resp:  # nosec B310  URL is the local API or the public COCO host
        return json.loads(resp.read())


def _grafana_auth() -> dict | None:
    token = os.environ.get('DOCS_GRAFANA_TOKEN')
    if token:
        return {'Authorization': f'Bearer {token}'}
    user, pw = os.environ.get('DOCS_GRAFANA_USER'), os.environ.get('DOCS_GRAFANA_PASSWORD')
    if user and pw:
        return {'Authorization': 'Basic ' + base64.b64encode(f'{user}:{pw}'.encode()).decode()}
    return None


def _shot(page: Page, path: Path, full_page: bool = False) -> None:
    page.screenshot(path=str(path), full_page=full_page)
    print(f'wrote {path}')


def capture_swagger(page: Page, api: str, out: Path) -> None:
    # `/docs` answers a signed-in caller only, and a browser has no session here
    page.set_extra_http_headers(api_auth.headers_for(api))
    page.goto(f'{api}/docs', wait_until='networkidle')
    page.wait_for_selector('.opblock-tag')
    page.wait_for_timeout(4000)
    # Collapse every group so the page shows the group list, not one route.
    # Swagger UI virtualizes the tag list: collapsing one group renders the
    # next, so collapse until no open group is left.
    for _ in range(200):
        open_tag = page.locator('h3.opblock-tag[data-is-open="true"]').first
        if open_tag.count() == 0:
            break
        open_tag.click()
        page.wait_for_timeout(150)
    page.evaluate('window.scrollTo(0, 0)')
    page.wait_for_timeout(1000)
    _shot(page, out / 'swagger.png')


def capture_prometheus(page: Page, prom: str, out: Path) -> None:
    page.add_init_script("localStorage.setItem('mantine-color-scheme-value', 'dark')")
    page.goto(f'{prom}/targets', wait_until='load')
    page.wait_for_timeout(5000)
    _shot(page, out / 'prometheus-targets.png')


# Anything Grafana shows while a panel is still querying or drawing.
GRAFANA_LOADING = (
    '.panel-loading, [aria-label="Panel loading bar"], '
    '[data-testid="data-testid panel-loading-bar"], [data-testid="Spinner"]'
)


# Per dashboard, the panel title where a 1600x1000 "focus" crop starts:
# the most informative region for the docs and the hero GIF.
GRAFANA_FOCUS = {'engine-unified': 'Model Track Throughput Comparison'}


def _wait_for_panels(page: Page, timeout_s: float = 90.0, settle_ms: int = 4000) -> None:
    """Wait until no panel has shown a loading indicator for ~3 s, then settle."""
    deadline = time.monotonic() + timeout_s
    quiet = 0
    while time.monotonic() < deadline and quiet < 6:
        quiet = quiet + 1 if page.locator(GRAFANA_LOADING).count() == 0 else 0
        page.wait_for_timeout(500)
    page.wait_for_timeout(settle_ms)


def capture_grafana(browser: Browser, grafana: str, out: Path, minutes: int) -> None:
    auth = _grafana_auth()
    if auth is None:
        print('skipping Grafana: set DOCS_GRAFANA_TOKEN or DOCS_GRAFANA_USER/DOCS_GRAFANA_PASSWORD')
        return
    dashboards = _get_json(f'{grafana}/api/search?type=dash-db', headers=auth)
    ctx = browser.new_context(viewport={'width': WIDTH, 'height': 1000}, extra_http_headers=auth)
    page = ctx.new_page()
    for dash in dashboards:
        url = (
            f'{grafana}/d/{dash["uid"]}?orgId=1&theme=dark&kiosk'
            f'&from=now-{minutes}m&to=now&refresh=off'
        )
        page.set_viewport_size({'width': WIDTH, 'height': 1000})
        page.goto(url, wait_until='load')
        _wait_for_panels(page)
        # Grafana only queries panels inside the viewport: grow the viewport
        # to the whole dashboard so every panel renders, then wait again.
        height = page.evaluate(
            """() => Math.max(...[...document.querySelectorAll('*')]
                 .filter(el => el.scrollHeight > el.clientHeight + 10)
                 .map(el => el.scrollHeight), document.body.scrollHeight)"""
        )
        page.set_viewport_size({'width': WIDTH, 'height': min(max(height, 1000), 6000)})
        _wait_for_panels(page)
        empty = page.get_by_text('No data', exact=True).count()
        if empty:
            print(f'warning: {dash["uid"]} has {empty} panel(s) showing "No data"')
        _shot(page, out / f'grafana-{dash["uid"]}.png')
        title = GRAFANA_FOCUS.get(dash['uid'])
        box = page.get_by_text(title, exact=True).first.bounding_box() if title else None
        if box:
            top = max(0, box['y'] - 24)
            page.screenshot(
                path=str(out / f'grafana-{dash["uid"]}-focus.png'),
                clip={'x': 0, 'y': top, 'width': WIDTH, 'height': 1000},
            )
            print(f'wrote {out / f"grafana-{dash['uid']}-focus.png"}')
    ctx.close()


def capture_mlflow(page: Page, mlflow: str, out: Path) -> None:
    exps = _get_json(f'{mlflow}/api/2.0/mlflow/experiments/search', body={'max_results': 100})
    ids = [e['experiment_id'] for e in exps.get('experiments', [])]
    runs = _get_json(
        f'{mlflow}/api/2.0/mlflow/runs/search',
        body={
            'experiment_ids': ids,
            'max_results': 100,
            'order_by': ['attributes.start_time DESC'],
        },
    ).get('runs', [])
    if not runs:
        print('skipping MLflow: no runs')
        return
    # The training runs: the ones that log the most metrics and params.
    runs.sort(
        key=lambda r: (len(r['data'].get('metrics', [])), len(r['data'].get('params', []))),
        reverse=True,
    )
    best = runs[0]
    exp = best['info']['experiment_id']
    pair = [r for r in runs if r['info']['experiment_id'] == exp][:2]
    run_url = f'{mlflow}/#/experiments/{exp}/runs/{best["info"]["run_id"]}'

    page.add_init_script("localStorage.setItem('_mlflow_dark_mode_toggle_enabled', 'true')")
    page.goto(f'{mlflow}/#/experiments/{exp}', wait_until='load')
    page.wait_for_timeout(3000)
    _shot(page, out / 'mlflow-experiments.png')

    page.goto(run_url, wait_until='load')
    page.wait_for_timeout(3000)
    _shot(page, out / 'mlflow-run.png')

    page.goto(f'{run_url}/model-metrics', wait_until='load')
    page.wait_for_timeout(5000)
    _shot(page, out / 'mlflow-run-metrics.png')

    if len(pair) == 2:
        run_ids = json.dumps([r['info']['run_id'] for r in pair])
        q = urllib.parse.urlencode({'runs': run_ids, 'experiments': json.dumps([exp])})
        page.goto(f'{mlflow}/#/compare-runs?{q}', wait_until='load')
        page.wait_for_timeout(4000)
        # The per-run parameter and metric tables, with only the differences.
        # The switches include MLflow's header theme toggle, which flips this
        # page to light: its compare tables only half-apply the dark theme.
        page.get_by_text('Visualizations', exact=True).click()
        page.get_by_text('Run details', exact=True).click()
        for toggle in page.get_by_role('switch').all():
            toggle.click()
        page.evaluate('window.scrollTo(0, 0)')
        page.wait_for_timeout(1000)
        _shot(page, out / 'mlflow-compare.png')


def capture(args: argparse.Namespace) -> None:
    from playwright.sync_api import sync_playwright

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        # Software rendering: a host GPU busy with inference can make headless
        # Chromium's GPU compositor refuse screenshots.
        browser = p.chromium.launch(args=['--disable-gpu'])

        def fresh() -> Page:
            return browser.new_context(
                viewport={'width': WIDTH, 'height': 1000}, color_scheme='dark'
            ).new_page()

        capture_swagger(fresh(), args.api, out)
        if args.prometheus:
            capture_prometheus(fresh(), args.prometheus, out)
        if args.grafana:
            capture_grafana(browser, args.grafana, out, args.minutes)
        if args.mlflow:
            capture_mlflow(fresh(), args.mlflow, out)
        browser.close()


def _guard(url: str, round_base: int | None) -> None:
    """Refuse a stack that may hold data that is not public."""
    if round_base is None:
        _guard_api(url)
        return
    block = range(round_base, round_base + INSTALL_PORTS)
    if block.start < DEFAULT_STACK_PORTS.stop and DEFAULT_STACK_PORTS.start < block.stop:
        sys.exit(
            f'refusing --round-install-base {round_base}: it covers ports of the default stack'
        )
    parts = urllib.parse.urlsplit(url)
    if parts.hostname not in ('localhost', '127.0.0.1') or parts.port not in block:
        sys.exit(
            f'refusing to capture from {url}: not a port of the round install at {round_base} '
            'on this host'
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('traffic', help='read-only inference load')
    t.add_argument('--api', required=True)
    api_auth.add_api_key_argument(t)
    t.add_argument('--seconds', type=int, default=240)
    t.add_argument('--workers', type=int, default=6)
    t.add_argument('--cache', type=Path, default=Path('cache/docs-hero'))
    c = sub.add_parser('capture', help='screenshot every tool')
    c.add_argument('--api', required=True)
    c.add_argument('--prometheus')
    c.add_argument('--grafana')
    c.add_argument('--mlflow')
    c.add_argument('--minutes', type=int, default=5, help='Grafana time range, in minutes')
    c.add_argument('--out', type=Path, required=True)
    for command in (t, c):
        command.add_argument(
            '--round-install-base',
            type=int,
            metavar='PORT',
            help='capture the release-round install whose ports start at PORT, on this host only',
        )
    args = ap.parse_args(argv)

    for name in ('api', 'prometheus', 'grafana', 'mlflow'):
        url = getattr(args, name, None)
        if url:
            url = url.rstrip('/')
            _guard(url, args.round_install_base)
            setattr(args, name, url)
    if args.cmd == 'traffic':
        traffic(
            args.api,
            args.seconds,
            args.workers,
            args.cache,
            api_auth.headers_for(args.api, args),
        )
    else:
        capture(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

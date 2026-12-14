"""Measures what a screen of tiles costs at the smallest, middle and largest tile size: tiles and
images in the page, the stored rendition each picture asks for and the bytes of a screen, at a
screen of 1 and of 2 device pixels per CSS pixel. A manual measurement, not a test: it asserts nothing and lives here so no e2e run mistakes it for one.
It borrows the e2e harness (the `stub`, `page` and `app_url` fixtures), so run it from the repo root:

    TILE_PERF_PHOTOS=<folder of COCO val2017 JPEGs> TILE_PERF_REPORT=<folder for the table> \\
    PYTHONPATH=frontend/e2e:frontend/e2e/stubbed/library \\
      frontend/e2e/.venv/bin/python -m pytest -c frontend/e2e/pytest.ini -p conftest \\
      scripts/bench/tile_size_perf.py -q -s

The pictures are real JPEGs: public COCO val2017 photos cut to the long side of each stored
rendition at its quality (`RENDITIONS`, `src/domain/derived_keys.py`: 360 at 80, 720 and 1600 at
85). COCO photos are at most 640 px, so the 720 and 1600 files are enlarged copies and their bytes
are a lower bound of a real photo's. The table is written to `TILE_PERF_REPORT` with a screenshot of each size at 1,440 and 430 px.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from PIL import Image
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import serve_search


__all__ = ['test_measure_every_size']  # the one entry pytest runs by name

# `TILE_PERF_PHOTOS`: a folder of COCO val2017 JPEGs; `TILE_PERF_REPORT`: where the table and the shots go
COCO = Path(os.environ.get('TILE_PERF_PHOTOS', ''))
REPORT = Path(os.environ.get('TILE_PERF_REPORT', ''))
QUALITY = {360: 80, 720: 85, 1600: 85}
RUNGS = {0: 'S', 2: 'M', 4: 'L'}
SCREENS = {'1440': {'width': 1440, 'height': 900}, '430': {'width': 430, 'height': 900}}
ROWS: list[str] = []
FAMILIES = ('timeline', 'search')


def _renditions() -> list[dict[int, bytes]]:
    out = []
    for path in sorted(COCO.glob('*.jpg'))[:40]:
        source = Image.open(path).convert('RGB')
        by_side = {}
        for side, quality in QUALITY.items():
            copy = source.copy()
            scale = side / max(copy.size)
            copy = copy.resize((round(copy.width * scale), round(copy.height * scale)))
            buffer = io.BytesIO()
            copy.save(buffer, 'JPEG', quality=quality)
            by_side[side] = buffer.getvalue()
        out.append(by_side)
    return out


FILES = _renditions() if COCO.is_dir() else []


def _serve_jpegs(stub: Any, served: list[tuple[str, int, int]]) -> None:
    def thumbnail(request: Any, match: Any) -> tuple[int, bytes, str]:
        size = int(parse_qs(urlparse(request.url).query).get('size', ['256'])[0])
        side = 360 if size <= 360 else 720 if size <= 720 else 1600
        body = FILES[sum(map(ord, match.group(1))) % len(FILES)][side]
        served.append((request.url, side, len(body)))
        return (200, body, 'image/jpeg')

    stub.on('GET', r'/images/([^/]+)/thumbnail', thumbnail)


def _measure(
    stub: Any, page: Any, app_url: str, family: str, rung: int, dpr: int, screen: str
) -> None:
    stub.ui_preferences['tile_size'][family] = rung
    served: list[tuple[str, int, int]] = []
    _serve_jpegs(stub, served)
    viewport = SCREENS[screen]
    if family == 'timeline':
        serve_library(stub, total=1_000, n_months=20)
        url = f'{app_url}{LIBRARY_URL}'
    else:
        serve_library(stub, total=1_000, n_months=20)
        serve_search(stub)
        url = f'{app_url}{LIBRARY_URL}/search?q=beach'
    page.set_viewport_size(viewport)
    session = page.context.new_cdp_session(page)
    session.send(
        'Emulation.setDeviceMetricsOverride',
        {**viewport, 'deviceScaleFactor': dpr, 'mobile': screen == '430'},
    )
    page.goto(url)
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_load_state('networkidle')
    page.wait_for_timeout(1500)  # the idle warm of the next screen runs after the first screen
    shown = page.evaluate(
        "() => [...document.querySelectorAll('[data-testid=photo-tile] img')].map(i => i.currentSrc)"
    )
    tiles = page.get_by_test_id('photo-tile').count()
    on_screen = {u for u in shown if u}
    screen_bytes = sum(b for u, _s, b in served if u in on_screen or u.split('/')[-1] in on_screen)
    sides: dict[int | None, int] = {}
    for u in on_screen:
        side = next((s for url, s, _b in served if url == u), None)
        sides[side] = sides.get(side, 0) + 1
    warmed = [e for e in served if e[0] not in on_screen]
    tag = f'{family}-{RUNGS[rung]}-{screen}-dpr{dpr}'
    if dpr == 1:
        session.send('Emulation.clearDeviceMetricsOverride')
        page.set_viewport_size(viewport)
        page.wait_for_timeout(500)
        REPORT.mkdir(parents=True, exist_ok=True)
        (REPORT / 'shots').mkdir(exist_ok=True)
        page.screenshot(path=str(REPORT / 'shots' / f'{tag}.png'))
    sizes = ', '.join(f'{s}px x{n}' for s, n in sorted(sides.items(), key=lambda kv: str(kv[0])))
    ROWS.append(
        f'| {family} | {RUNGS[rung]} | {screen} | {dpr} | {tiles} | {len(on_screen)} | {sizes} | '
        f'{screen_bytes / 1024:.0f} KB | {len(warmed)} ({sum(b for *_x, b in warmed) / 1024:.0f} KB) |'
    )


def test_measure_every_size(stub: Any, page: Any, app_url: str) -> None:
    if not FILES or not REPORT.parts:
        pytest.skip('set TILE_PERF_PHOTOS and TILE_PERF_REPORT')
    for family in FAMILIES:
        for screen in SCREENS:
            for dpr in (1, 2):
                for rung in RUNGS:
                    _measure(stub, page, app_url, family, rung, dpr, screen)
    header = (
        '| family | size | screen | DPR | tiles in the page | pictures on screen | renditions asked | '
        'bytes of the screen | warmed ahead |\n|---|---|---|---|---|---|---|---|---|\n'
    )
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / 'perf_rows.md').write_text(header + '\n'.join(ROWS) + '\n')
    print('\n' + header + '\n'.join(ROWS))

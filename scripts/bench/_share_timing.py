"""``--timing``: the measurements of the chapter's section 6, on public data, recorded and never judged (lane EK15)."""

from __future__ import annotations

import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import (
    _share_planted as planted,
    _share_prepare as prep,
    _share_wire as w,
    _share_world as sw,
)


if TYPE_CHECKING:
    from scripts.bench._share_http import Caller
    from scripts.bench._share_run import Run

FIRST_PAGE: Final = 50
ROUNDS: Final = (
    3  # of 20 visitors each, a minute apart: the open route allows 30 an address a minute
)
ROUND_GAP_S: Final = 62.0
PARTNER_PAGES: Final = 20
TIMING_SLUG: Final = 'ek15-timing'


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1)


def album_of_2000(run: Run) -> dict[str, Any]:
    """The link of a shared album of ``TIMING_ALBUM_PHOTOS`` public photos (the library is made once and kept)."""
    owner = run.person('owner')
    run.world.projects['timing'] = TIMING_SLUG
    sw.make_project(owner, TIMING_SLUG)
    folder = run.work / 'timing'
    folder.mkdir(exist_ok=True)
    names = []
    for n, source in enumerate(
        planted.Sources.load(run.options['data_root']).coco[: w.TIMING_ALBUM_PHOTOS]
    ):
        names.append(f'timing-{n:04d}.jpg')
        shutil.copyfile(source, folder / names[-1])
    ids = sw.upload(owner, TIMING_SLUG, folder, names)
    lib = run.world.lib('timing')
    sw.wait_processed(owner, lib, sw.photo_count(ids))
    album = prep.create_album(owner, lib, 'ek15 timing', list(ids.values()))
    return prep.make_link(owner, lib, {'target': 'album', 'album_id': album})


def first_thumbnails(run: Run) -> dict[str, Any]:
    link = album_of_2000(run)
    visitor = run.open_link(link)
    began = time.perf_counter()
    page = visitor.send('GET', f'{w.V}/{link["link_id"]}/photos?limit={FIRST_PAGE}').json() or {}
    got = [
        visitor.send('GET', p['thumbnail_url']).status for p in page.get('photos', [])[:FIRST_PAGE]
    ]
    return {
        'seconds': round(time.perf_counter() - began, 2),
        'thumbnails': len(got),
        'ok': got.count(200),
    }


def password_open(run: Run) -> dict[str, Any]:
    link = run.world.links['password']
    samples: list[float] = []

    def one(_: int) -> float:
        began = time.perf_counter()
        run.open_link(link)
        return (time.perf_counter() - began) * 1000

    for n in range(ROUNDS):
        if n:
            time.sleep(ROUND_GAP_S)
        with ThreadPoolExecutor(max_workers=w.TIMING_PASSWORD_VISITORS) as pool:
            samples += list(pool.map(one, range(w.TIMING_PASSWORD_VISITORS)))
    return {
        'visitors': w.TIMING_PASSWORD_VISITORS,
        'n': len(samples),
        'p50_ms': percentile(samples, 0.5),
        'p95_ms': percentile(samples, 0.95),
    }


def partner_page(run: Run) -> dict[str, Any]:
    p: Caller = run.person('partner')
    base = f'{w.R}/partners/{run.world.ids["partner_id"]}/photos?limit={FIRST_PAGE}'
    ms = []
    for _ in range(PARTNER_PAGES):
        began = time.perf_counter()
        p.send('GET', base)
        ms.append((time.perf_counter() - began) * 1000)
    return {
        'pages': len(ms),
        'median_ms': round(statistics.median(ms), 1),
        'p95_ms': percentile(ms, 0.95),
    }


def timing(run: Run) -> dict[str, Any]:
    """Every measurement of section 6 the kit can take; the rest is named with the file that holds it."""
    out = {
        'first_50_thumbnails_of_2000': first_thumbnails(run),
        'open_with_password': password_open(run),
        'partner_page': partner_page(run),
        'not_measured_here': {
            'partner page at 500,000 photos': 'tests/db/test_sharing_plans.py timing',
            'emails per minute, outbox delay': "the tick's log",
            'bytes copied by a contributor copy of 500 photos': 'job timings of share_copy',
        },
    }
    run.dump('timing', out)
    return out

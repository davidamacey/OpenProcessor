"""Row ``hdr`` of the chapter 17 gate (lane EK17): HDR is read right on the public HDR set and 200 SDR photos.

The scripted phone uploads the pinned public HDR samples (``_phone_hdr_set``), the three SDR controls and 200 SDR
photos of chapter 16's public set over tus 1.0, waits until the server has read every file, then compares what the
photo's info (``GET {L}/photos/{image_id}``: ``hdr_kind``, ``hdr_label``) and the phone feed (``photo.v2`` lines) serve
with the kind the reader's rule gives each file (0 misses, 0 false HDR). The "re-read after the parser version
changes" half of the gate row is the database test of lane L-HDR (``tests/library/test_capture_hdr.py``), not this row.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx

from scripts.bench import _phone_hdr_set as hdr_set
from scripts.bench._phone_api import request_body
from scripts.bench._phone_kit import Kit, SetupError, new_phone, not_measured, score
from scripts.bench._phone_rows_upload import TOLERATED_RESULTS, file_facts, request_headers
from scripts.bench._phone_upload import tus_upload


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Bar
    from scripts.bench._phone_api import PhoneHttp

SDR_PHOTOS: Final = 200
FEED_KIND: Final = 'photo.v2'
COMPLETE_LINE: Final = 'sync.complete.v1'
POLL_SECONDS: Final = 3.0
READ_WAIT_SECONDS: Final = (
    900.0  # one bound for the server to read every file (the capture read is a job)
)
NOT_READ: Final = None


@dataclass(frozen=True)
class Served:
    """What the server serves for one file: the info's kind and word, and the feed's kind."""

    info_kind: str | None
    info_label: str | None
    feed_kind: str | None


@dataclass(frozen=True)
class HdrCounts:
    """The five counts of the row, each with the number it was judged on."""

    misses: tuple[int, int]
    false_hdr: tuple[int, int]
    unread: tuple[int, int]
    feed_differs: tuple[int, int]
    label_missing: tuple[int, int]


def hdr_counts(expected: Mapping[str, str], served: Mapping[str, Served]) -> HdrCounts:
    """Judge ``served`` against ``expected`` (both keyed by one id per file).

    * ``misses``: an HDR file whose info kind is read but is not its expected kind (including ``none``).
    * ``false_hdr``: a file expected ``none`` whose info kind is read and is not ``none``.
    * ``unread``: a file with no info kind at all (not ingested, or not read yet when the wait ended).
    * ``feed_differs``: a read file whose feed kind is not its info kind (a missing feed line counts).
    * ``label_missing``: a read file with no served word, or a word that differs from the other files of its kind.
    """
    hdr = [k for k, want in expected.items() if want in hdr_set.HDR_KINDS]
    sdr = [k for k, want in expected.items() if want == hdr_set.SDR_KIND]
    read = [k for k in expected if served[k].info_kind is not NOT_READ]
    misses = sum(1 for k in hdr if served[k].info_kind not in (NOT_READ, expected[k]))
    false_hdr = sum(1 for k in sdr if served[k].info_kind not in (NOT_READ, hdr_set.SDR_KIND))
    unread = sum(1 for k in expected if served[k].info_kind is NOT_READ)
    differs = sum(1 for k in read if served[k].feed_kind != served[k].info_kind)
    return HdrCounts(
        (misses, len(hdr)),
        (false_hdr, len(sdr)),
        (unread, len(expected)),
        (differs, len(read)),
        (label_missing(served, read), len(read)),
    )


def label_missing(served: Mapping[str, Served], read: Sequence[str]) -> int:
    """Files with no served word, or whose word is not the one most files of the same kind carry."""
    by_kind: dict[str | None, Counter[str]] = {}
    for k in read:
        word = served[k].info_label
        if word:
            by_kind.setdefault(served[k].info_kind, Counter())[word] += 1
    bad = 0
    for k in read:
        word = served[k].info_label
        common = by_kind.get(served[k].info_kind)
        bad += int(not word or not common or word != common.most_common(1)[0][0])
    return bad


def score_hdr(bars: Mapping[str, Bar], counts: HdrCounts) -> list[dict[str, Any]]:
    return [
        score(bars, 'hdr_misses', *counts.misses),
        score(bars, 'hdr_false', *counts.false_hdr),
        score(bars, 'hdr_unread', *counts.unread),
        score(bars, 'hdr_feed_differs', *counts.feed_differs),
        score(bars, 'hdr_label_missing', *counts.label_missing),
    ]


def served_upload_url(kit: Kit) -> str:
    """``--upload-url``, else ``upload_base_url`` of ``GET {L}/phone/config`` (the name ``PhoneConfig`` has)."""
    given = kit.option('upload_url')
    if given:
        return str(given)
    url = kit.http.get('/phone/config').get('upload_base_url')
    if not url:
        raise SetupError('no --upload-url and GET /phone/config serves no upload_base_url')
    return str(url)


def sdr_photos(kit: Kit, count: int = SDR_PHOTOS) -> list[Path]:
    """``count`` public SDR photos of chapter 16's pool (COCO val), the same ones for the same seed."""
    from scripts.bench.library_eval_completeness import Inputs

    data_root = kit.option('data_root')
    if not data_root:
        raise SetupError('needs --data-root (the folder of the public sets) for the 200 SDR photos')
    pool = Inputs(Path(data_root)).val_pool()
    if len(pool) < count:
        raise SetupError(f'the public pool has {len(pool)} photos, the row needs {count}')
    return sorted(kit.rng.sample(pool, count))


def info_of(http: PhoneHttp, image_id: str) -> tuple[str | None, str | None]:
    """``(hdr_kind, hdr_label)`` of the photo's info; ``(None, None)`` for a photo not held or not read yet."""
    answer = http.send('GET', f'/photos/{image_id}')
    if answer.status_code == httpx.codes.NOT_FOUND:
        return NOT_READ, None
    answer.raise_for_status()
    body = answer.json()
    return body.get('hdr_kind'), body.get('hdr_label')


def wait_read(
    http: PhoneHttp, image_ids: Sequence[str], seconds: float = READ_WAIT_SECONDS
) -> dict[str, tuple[str | None, str | None]]:
    """Read each photo's info until its kind is set; stops at the bound with what is still unread as ``None``."""
    out: dict[str, tuple[str | None, str | None]] = {}
    pending = list(image_ids)
    deadline = time.monotonic() + seconds
    while pending:
        for image_id in pending:
            out[image_id] = info_of(http, image_id)
        pending = [i for i in pending if out[i][0] is NOT_READ]
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(POLL_SECONDS)
    return out


def feed_rows(http: PhoneHttp, device_id: str) -> dict[str, dict[str, Any]]:
    """Every ``photo.v2`` row of one stream by image id (no acks are posted: the device is the row's own)."""
    out: dict[str, dict[str, Any]] = {}
    for line in http.lines(request_body(device_id, (FEED_KIND,))):
        if line['type'] == FEED_KIND:
            out[line['data']['image_id']] = line['data']
        elif line['type'] == COMPLETE_LINE:
            break
    return out


def feed_kinds(http: PhoneHttp, device_id: str) -> dict[str, str | None]:
    """``hdr_kind`` of every ``photo.v2`` row."""
    return {i: row.get('hdr_kind') for i, row in feed_rows(http, device_id).items()}


def upload_all(
    kit: Kit, device: str, files: Sequence[tuple[Path, str]], base: str
) -> dict[str, str]:
    """Send each file over tus 1.0, uncut; ``{file id: image id}`` of the ones the server kept."""
    key = kit.option('key')
    kept: dict[str, str] = {}
    for index, (path, file_id) in enumerate(files):
        facts = file_facts(path)
        outcome = tus_upload(base, path, request_headers(kit, device, facts, index, key=key), [])
        if outcome.ok and outcome.result in TOLERATED_RESULTS:
            kept[file_id] = facts['image_id']
    return kept


def row_hdr(kit: Kit, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Upload the HDR set, the controls and 200 SDR photos; judge what the info and the feed serve."""
    folder = Path(kit.option('hdr_dir') or kit.work.under('hdr_set'))
    try:
        hdr_set.require_verified(folder, hdr_set.SAMPLES)
        base = served_upload_url(kit)
        sdr = sdr_photos(kit)
    except (hdr_set.SampleError, SetupError) as exc:
        return [not_measured(bars, 'hdr_misses', str(exc))]
    expected = hdr_set.expected_kinds() | {p.name: hdr_set.SDR_KIND for p in sdr}
    files = [(folder / s.name, s.name) for s in hdr_set.SAMPLES] + [(p, p.name) for p in sdr]
    _, device = new_phone(kit.http, 'EK17 scripted phone (hdr)')
    kept = upload_all(kit, device, files, base)
    info = wait_read(kit.http, list(kept.values()))
    feed = feed_kinds(kit.http, device)
    served = {
        name: (
            Served(*info.get(kept[name], (NOT_READ, None)), feed.get(kept[name]))
            if name in kept
            else Served(NOT_READ, None, None)
        )
        for name in expected
    }
    return score_hdr(bars, hdr_counts(expected, served))

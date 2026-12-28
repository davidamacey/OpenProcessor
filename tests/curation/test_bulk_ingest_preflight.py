"""Bulk-ingest preflight: what a folder, manifest or S3 prefix holds and what ingesting it
would cost, with no ingestion. The walk is bounded and cancellable, an unreadable root
refuses, and every estimate figure is a measured one from docs/PERFORMANCE.md."""

from __future__ import annotations

import asyncio
import dataclasses
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from _content_fake import PhotoFront
from _fake_object_store import FakeObjectStore
from PIL import Image

from src.services.curation import image_serving
from src.services.curation.bulk_ingest import preflight, preflight_rates, walk as walk_module
from src.services.curation.bulk_ingest.object_store import S3Config, S3NotAllowedError
from src.services.curation.bulk_ingest.source import BulkSource, InvalidSourceError, validate_source
from src.services.curation.bulk_ingest.walk import WalkStats, iter_image_paths


if TYPE_CHECKING:
    from collections.abc import Sequence

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        image_serving,
        '_configured_roots',
        lambda config=None: (tmp_path.resolve(),),
    )


@pytest.fixture(autouse=True)
def front(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PhotoFront:
    """The photo front over ``tmp_path``: the sampled sizes come from its ``fingerprint``."""
    from src.clients import photo_path
    from src.config import curation_accessors

    monkeypatch.setenv('OP_SOURCE_ROOT', str(tmp_path))
    curation_accessors.base_curation_config.cache_clear()
    fake = PhotoFront(tmp_path)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: fake)
    return fake


def _img(path: Path, size: tuple[int, int] = (64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size, (10, 20, 30)).save(path, format='JPEG')


def _folder(tmp_path: Path) -> Path:
    root = tmp_path / 'photos'
    for i in range(3):
        _img(root / f'a{i}.jpg')
    _img(root / 'sub' / 'b.JPG')
    Image.new('RGB', (8, 8)).save(root / 'sub' / 'c.png')
    (root / 'notes.txt').write_text('x')
    return root


def _preview(source: BulkSource, **kw: Any) -> preflight.PreviewResult:
    return asyncio.run(preflight.preview_source(source, **kw))


def test_folder_counts_bytes_and_extensions(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    result = _preview(BulkSource('folder', str(root)))
    assert result.files == 5
    assert result.total_bytes == sum(
        p.stat().st_size for p in root.rglob('*') if p.suffix.lower() in {'.jpg', '.png'}
    )
    assert {e: v.files for e, v in result.by_extension.items()} == {'.jpg': 4, '.png': 1}
    assert result.partial is False
    assert result.stop_reason is None


def test_symlinks_and_unreadable_directories_are_reported_not_hidden(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    (root / 'link.jpg').symlink_to(root / 'a0.jpg')
    locked = root / 'locked'
    _img(locked / 'x.jpg')
    locked.chmod(0)
    try:
        result = _preview(BulkSource('folder', str(root)))
    finally:
        locked.chmod(0o755)
    assert result.files == 5
    assert result.symlinks_skipped == 1
    assert result.unreadable_dirs == 1
    assert result.unreadable_samples == [str(locked)]


def test_unreadable_root_refuses(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    root.chmod(0)
    try:
        with pytest.raises(InvalidSourceError, match='not readable'):
            _preview(BulkSource('folder', str(root)))
        with pytest.raises(InvalidSourceError, match='not readable'):
            validate_source(BulkSource('folder', str(root)))
    finally:
        root.chmod(0o755)


def test_a_root_outside_the_source_roots_refuses(tmp_path: Path) -> None:
    with pytest.raises(InvalidSourceError, match='source root'):
        _preview(BulkSource('folder', '/etc'))


def test_the_file_cap_stops_the_walk_and_says_partial(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    result = _preview(BulkSource('folder', str(root)), limits=preflight.PreviewLimits(max_files=2))
    assert result.files == 2
    assert (result.partial, result.stop_reason) == (True, 'file_cap')


def test_the_time_cap_stops_the_walk(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    ticks = iter(range(0, 1000, 10))
    result = _preview(
        BulkSource('folder', str(root)),
        limits=preflight.PreviewLimits(max_seconds=25),
        clock=lambda: float(next(ticks)),
    )
    assert (result.partial, result.stop_reason) == (True, 'time_cap')
    assert result.files < 5


def test_a_cancel_stops_the_walk(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    result = _preview(BulkSource('folder', str(root)), should_stop=lambda: True)
    assert (result.partial, result.stop_reason) == (True, 'cancelled')


@pytest.mark.parametrize('cancels_queued', [True, False], ids=['pool_cancel', 'stop_flag_alone'])
def test_closing_the_walk_early_does_not_scan_the_rest_of_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancels_queued: bool
) -> None:
    root = tmp_path / 'wide'
    for i in range(40):
        _img(root / f'd{i}' / 'x.jpg')
    scanned: list[str] = []
    workers: set[threading.Thread] = set()
    gate = threading.Event()
    real = os.scandir

    def counting(path: str | os.PathLike[str]) -> object:
        scanned.append(str(path))
        workers.add(threading.current_thread())
        if len(scanned) > 2:  # hold the walk after the root and one folder until it is closed
            gate.wait(10)
        return real(path)

    class _KeepsQueued(ThreadPoolExecutor):
        # The pool's own cancel would hide a walk that lost its stop flag: the queued folders
        # still run here, so only the flag keeps them from being listed.
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            super().shutdown(wait=wait)

    if not cancels_queued:
        monkeypatch.setattr(walk_module, 'ThreadPoolExecutor', _KeepsQueued)
    monkeypatch.setattr(os, 'scandir', counting)
    walk = iter_image_paths(root, frozenset({'.jpg'}), workers=1)
    try:
        next(walk)
        walk.close()
    finally:
        gate.set()
    for worker in workers:
        worker.join(10)
        assert not worker.is_alive()
    assert len(scanned) <= 3


def test_a_stalled_directory_listing_cannot_hold_a_stopped_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _folder(tmp_path)
    gate = threading.Event()
    real = os.scandir

    def stalled(path: str | os.PathLike[str]) -> object:
        gate.wait(30)
        return real(path)

    monkeypatch.setattr(os, 'scandir', stalled)
    started = time.monotonic()
    try:
        found = list(iter_image_paths(root, frozenset({'.jpg'}), 1, should_stop=lambda: True))
        assert found == []
        assert time.monotonic() - started < 15  # midway to the 30 s the listing stalls
    finally:
        gate.set()


def test_walk_stats_count_what_the_walk_skips(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    (root / 'l.jpg').symlink_to(root / 'a0.jpg')
    stats = WalkStats()
    list(iter_image_paths(root, frozenset({'.jpg'}), workers=2, stats=stats))
    assert stats.symlinks == 1
    assert stats.unreadable_dirs == 0


def test_the_megapixel_sample_buckets_headers_without_decoding(tmp_path: Path) -> None:
    root = tmp_path / 'mix'
    for i in range(4):
        _img(root / f'small{i}.jpg', (100, 100))  # 0.01 MP
    for i in range(2):
        _img(root / f'big{i}.jpg', (2400, 1600))  # 3.84 MP, a large photo
    result = _preview(BulkSource('folder', str(root)))
    sample = result.megapixels
    assert sample.sampled == 6
    assert sample.unreadable == 0
    assert {f.name for f in dataclasses.fields(sample)} == {'sampled', 'unreadable', 'histogram'}
    rates = {r.route: r.images_per_s for r in preflight_rates.RATES}
    assert result.estimate.duration_s_min == pytest.approx(
        4 / rates['cpu_small'] + 2 / rates['gpu_large']
    )
    from src.routers.curation._ingest_bulk_preview_models import (
        BulkPreviewConfig,
        PreviewMegapixelsWire,
    )

    gone = {'gate_megapixels', 'share_at_or_above_gate', 'gpu_min_megapixels'}
    assert not gone & set(PreviewMegapixelsWire.model_fields)
    assert not gone & set(BulkPreviewConfig.model_fields)
    assert sum(sample.histogram.values()) == 6


def test_sizes_are_the_fronts_answers_in_batched_fingerprint_calls(
    tmp_path: Path, front: PhotoFront, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses as dc

    root = tmp_path / 'many'
    for i in range(120):
        _img(root / f'{i}.jpg', (200, 100))  # 0.02 MP on disk
    real = front.fingerprint

    async def twelve_megapixels(keys: Sequence[str], **kwargs: Any) -> list[object]:
        return [dc.replace(a, width=4000, height=3000) for a in await real(keys, **kwargs)]

    monkeypatch.setattr(front, 'fingerprint', twelve_megapixels)

    result = _preview(BulkSource('folder', str(root)))

    assert (result.megapixels.sampled, result.megapixels.unreadable) == (120, 0)
    assert result.megapixels.histogram == {'8-16': 120}
    calls = [keys for call, keys in front.calls if call == 'fingerprint']
    assert [len(keys) for keys in calls] == [50, 50, 20]
    assert front.sized == calls  # the preview needs the sizes: every call asks for them


def test_a_file_the_front_cannot_read_is_counted_unreadable(
    tmp_path: Path, front: PhotoFront, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.clients.photo_path_errors import PhotoPathError

    root = _folder(tmp_path)
    real = front.fingerprint

    async def one_unreadable(keys: Sequence[str], **kwargs: Any) -> list[object]:
        answers = await real(keys, **kwargs)
        answers[0] = PhotoPathError(keys[0], 'not_readable', 'bad header')
        return answers

    monkeypatch.setattr(front, 'fingerprint', one_unreadable)

    result = _preview(BulkSource('folder', str(root)))

    assert (result.megapixels.sampled, result.megapixels.unreadable) == (4, 1)


def test_a_front_that_cannot_answer_fails_the_preview_it_guesses_no_sizes(
    tmp_path: Path, front: PhotoFront, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.clients.photo_path_errors import PhotoPathUnavailableError
    from src.core.exceptions import EngineUnavailableError

    root = _folder(tmp_path)

    async def down(_keys: Sequence[str], **_kwargs: Any) -> list[object]:
        raise PhotoPathUnavailableError('front is down')

    monkeypatch.setattr(front, 'fingerprint', down)

    with pytest.raises(EngineUnavailableError):
        _preview(BulkSource('folder', str(root)))


def test_the_sample_is_bounded(tmp_path: Path) -> None:
    root = tmp_path / 'many'
    for i in range(30):
        _img(root / f'{i}.jpg')
    limits = preflight.PreviewLimits(header_sample=10)
    first = _preview(BulkSource('folder', str(root)), limits=limits)
    second = _preview(BulkSource('folder', str(root)), limits=limits)
    assert first.megapixels.sampled == 10
    assert first.megapixels == second.megapixels


def test_estimate_uses_the_measured_rates_and_footprint_only(tmp_path: Path) -> None:
    root = tmp_path / 'm'
    for i in range(4):
        _img(root / f's{i}.jpg', (100, 100))
    rates = {r.route: r for r in preflight_rates.RATES}
    result = _preview(BulkSource('folder', str(root)))
    est = result.estimate
    assert est.basis == 'megapixel_sample'
    assert (
        est.duration_s_min
        == est.duration_s_max
        == pytest.approx(4 / rates['cpu_small'].images_per_s)
    )
    assert est.vectors == pytest.approx(4 * preflight_rates.EMBEDDINGS_PER_IMAGE.value)


def test_without_headers_the_estimate_is_a_range_across_the_measured_routes() -> None:
    est = preflight_rates.estimate(files=100, share_large=None)
    rates = [r.images_per_s for r in preflight_rates.RATES]
    assert est.basis == 'rate_range'
    assert est.duration_s_min == pytest.approx(100 / max(rates))
    assert est.duration_s_max == pytest.approx(100 / min(rates))


def test_every_rate_figure_is_in_performance_md() -> None:
    text = (REPO / 'docs' / 'PERFORMANCE.md').read_text(encoding='utf-8')
    figures = [r.images_per_s for r in preflight_rates.RATES] + [
        preflight_rates.EMBEDDINGS_PER_IMAGE.value,
    ]
    for value in figures:
        shown = str(value) if isinstance(value, int) else f'{value:.1f}'
        assert re.search(rf'(?<![\d.]){re.escape(shown)}(?![\d])', text), value
    measured_figures: list[preflight_rates.Rate | preflight_rates.Measured] = [
        *preflight_rates.RATES,
        preflight_rates.EMBEDDINGS_PER_IMAGE,
    ]
    for measured in measured_figures:
        assert measured.source_section in text


def test_manifest_counts_missing_and_out_of_root_entries(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    manifest = tmp_path / 'list.txt'
    manifest.write_text(
        '\n'.join(
            [
                '# comment',
                str(root / 'a0.jpg'),
                str(root / 'a1.jpg'),
                str(root / 'gone.jpg'),
                '/etc/passwd.jpg',
                '',
            ]
        )
    )
    result = _preview(BulkSource('manifest', str(manifest)))
    assert result.files == 2
    assert result.missing == 1
    assert result.outside_roots == 1


def _s3_store() -> FakeObjectStore:
    store = FakeObjectStore(page_size=2)
    for i in range(7):
        store.put('b', f'p/{i}.jpg', b'x' * 10)
    store.put('b', 'p/readme.txt', b'no')
    return store


def test_s3_prefix_is_counted_by_listing_only() -> None:
    store = _s3_store()
    config = S3Config(allowed=(('b', 'p/'),))
    result = preflight.preview_s3(store, config, 'b', 'p/', ('.jpg',))
    assert (result.files, result.total_bytes) == (7, 70)
    assert result.megapixels.sampled == 0
    assert result.estimate.basis == 'rate_range'
    assert store.get_calls == []


def test_s3_listing_is_capped_and_outside_the_allow_list_refuses() -> None:
    config = S3Config(allowed=(('b', 'p/'),))
    capped = preflight.preview_s3(
        _s3_store(), config, 'b', 'p/', ('.jpg',), limits=preflight.PreviewLimits(max_files=3)
    )
    assert (capped.partial, capped.stop_reason) == (True, 'file_cap')
    with pytest.raises(S3NotAllowedError):
        preflight.preview_s3(_s3_store(), config, 'other', 'p/', ('.jpg',))

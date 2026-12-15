"""Every model the product downloads from the Hugging Face hub is pinned to a commit.

An install must be reproducible and must run with ``HF_HUB_OFFLINE=1`` from a shared cache, so no
download path may follow a branch. This is a static scan of the download paths plus a check of the
pin tables; it needs no network.
"""

from __future__ import annotations

import ast
import hashlib
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from _scan import parsed, sources, text


ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

import model_sources
import scrfd_constants
import scrfd_onnx
import source_fetch


COMMIT = re.compile(r'[0-9a-f]{40}')
SHA256 = re.compile(r'[0-9a-f]{64}')

#: Where a model download can start: the exporters, the shell libraries, the side-car images, the app.
SCANNED = (
    *sources(ROOT / 'export'),
    *sorted((ROOT / 'export').rglob('*.sh')),
    *sorted((ROOT / 'scripts' / 'lib').glob('*.sh')),
    *sources(ROOT / 'docker'),
    *sorted((ROOT / 'docker').rglob('Dockerfile*')),
    *sources(ROOT / 'src'),
    ROOT / 'Dockerfile',
)

#: Hub calls that take a ``revision``; one without it follows ``main``.
REVISION_CALLS = {'hf_hub_download', 'snapshot_download', 'hf_hub_url'}


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ''


def test_the_scan_covers_the_download_paths() -> None:
    names = {p.name for p in SCANNED}
    assert {
        'model_sources.py',
        'scrfd_constants.py',
        'source_fetch.py',
        'download_pe_weights.py',
    } <= names


def test_no_download_follows_main() -> None:
    followers = [str(p.relative_to(ROOT)) for p in SCANNED if '/resolve/main' in text(p)]
    assert followers == []


def test_every_hub_call_names_a_revision() -> None:
    unpinned: list[str] = []
    for path in (p for p in SCANNED if p.suffix == '.py'):
        if not any(
            name in text(path) for name in (*REVISION_CALLS, 'build_sam3_image_model')
        ):  # a call spells its name
            continue
        for node in ast.walk(parsed(path)):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            keywords = {k.arg for k in node.keywords}
            where = f'{path.relative_to(ROOT)}:{node.lineno}'
            if name in REVISION_CALLS and 'revision' not in keywords:
                unpinned.append(f'{where} {name}() follows main')
            # The builder downloads facebook/sam3 from main when it gets no checkpoint
            if name == 'build_sam3_image_model' and 'checkpoint_path' not in keywords:
                unpinned.append(f'{where} {name}() downloads its own checkpoint')
    assert unpinned == []


def _sources() -> list[source_fetch.SourceFile]:
    return [source for recipe in model_sources.RECIPES for source in recipe.sources]


@pytest.mark.parametrize('source', _sources(), ids=lambda v: v.name)
def test_every_source_names_a_commit_or_a_release_tag_and_a_checksum(
    source: source_fetch.SourceFile,
) -> None:
    assert SHA256.fullmatch(source.sha256), source.name
    for url in source.urls:
        assert url.startswith('https://'), url
        assert 'resolve/main' not in url, url
        hub = re.fullmatch(r'https://huggingface\.co/[^/]+/[^/]+/resolve/([^/]+)/.+', url)
        if hub:
            assert COMMIT.fullmatch(hub.group(1)), url
        elif url.startswith('https://storage.googleapis.com/mediapipe-models/'):
            # Google's MediaPipe model storage: <task>/<model>/<precision>/<version>/<file>, a numbered
            # version (never `latest`)
            assert re.fullmatch(
                r'https://storage\.googleapis\.com/mediapipe-models/[^/]+/[^/]+/[a-z0-9]+/[0-9]+/[^/]+',
                url,
            ), url
        else:
            assert re.fullmatch(
                r'https://github\.com/[^/]+/[^/]+/releases/download/[^/]+/[^/]+', url
            ), url


def test_the_mirrors_of_one_file_name_the_same_bytes() -> None:
    # SourceFile.from_pins refuses pins with different digests; the exporter's own pins are the same list.
    assert {pin.sha256 for pin in scrfd_constants.DOWNLOAD_PINS} == {model_sources.SCRFD.sha256}
    assert model_sources.SCRFD.urls == tuple(pin.url for pin in scrfd_constants.DOWNLOAD_PINS)


def test_the_pe_checkpoint_is_the_pin_of_the_hub_download() -> None:
    import download_pe_weights

    pin = download_pe_weights.PINS['PE-Core-L14-336']
    assert model_sources.PE_CORE.sha256 == pin.sha256
    assert model_sources.PE_CORE.urls == (pin.url,)


class TestScrfdExporterDownload:
    """``scrfd_onnx.download_onnx`` is ``source_fetch.fetch`` of the pinned SCRFD file."""

    PAYLOAD = b'scrfd bytes'

    @pytest.fixture
    def served(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        pinned = source_fetch.SourceFile(
            'scrfd.onnx',
            ('https://a.test/m.onnx', 'https://b.test/m.onnx'),
            hashlib.sha256(self.PAYLOAD).hexdigest(),
        )
        monkeypatch.setattr(scrfd_onnx, 'PINNED', pinned)
        urls: list[str] = []

        def stream(url: str, start: int) -> tuple[int, Iterator[bytes]]:
            urls.append(url)
            body = b'other bytes' if url.startswith('https://a.') else self.PAYLOAD
            return 200, iter([body])

        monkeypatch.setattr(source_fetch, '_stream', stream)
        return urls

    def test_a_refused_source_is_dropped_and_the_next_mirror_used(
        self, tmp_path: Path, served: list[str]
    ) -> None:
        target = tmp_path / 'scrfd.onnx'
        assert scrfd_onnx.download_onnx(target) is True
        assert served == ['https://a.test/m.onnx', 'https://b.test/m.onnx']
        assert target.read_bytes() == self.PAYLOAD

    def test_every_source_refused_leaves_no_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, served: list[str]
    ) -> None:
        monkeypatch.setattr(
            scrfd_onnx,
            'PINNED',
            source_fetch.SourceFile('scrfd.onnx', ('https://a.test/m.onnx',), '1' * 64),
        )
        target = tmp_path / 'scrfd.onnx'
        assert scrfd_onnx.download_onnx(target) is False
        assert not target.exists()

    def test_an_existing_file_is_reused_only_when_it_is_the_pin(
        self, tmp_path: Path, served: list[str]
    ) -> None:
        target = tmp_path / 'scrfd.onnx'
        target.write_bytes(self.PAYLOAD)
        assert scrfd_onnx.download_onnx(target) is True
        assert served == []
        target.write_bytes(b'a 17 MB file of unknown origin')
        assert scrfd_onnx.download_onnx(target) is True
        assert len(served) == 2

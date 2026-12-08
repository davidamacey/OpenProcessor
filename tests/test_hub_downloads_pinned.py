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
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

import download_face_models
import download_paddleocr
import scrfd_constants
import scrfd_onnx
from hub_pins import HubFilePin


COMMIT = re.compile(r'[0-9a-f]{40}')
SHA256 = re.compile(r'[0-9a-f]{64}')

#: Where a model download can start: the exporters, the shell libraries, the side-car images, the app.
SCANNED = (
    *sorted((ROOT / 'export').rglob('*.py')),
    *sorted((ROOT / 'export').rglob('*.sh')),
    *sorted((ROOT / 'scripts' / 'lib').glob('*.sh')),
    *sorted((ROOT / 'docker').rglob('*.py')),
    *sorted((ROOT / 'docker').rglob('Dockerfile*')),
    *sorted((ROOT / 'src').rglob('*.py')),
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
        'download_face_models.py',
        'scrfd_constants.py',
        'download_paddleocr.py',
        'download_pe_weights.py',
        'download.sh',
        'sam3_backend.py',
    } <= names


def test_no_download_follows_main() -> None:
    followers = [
        str(p.relative_to(ROOT))
        for p in SCANNED
        if '/resolve/main' in p.read_text(encoding='utf-8')
    ]
    assert followers == []


def test_every_hub_call_names_a_revision() -> None:
    unpinned: list[str] = []
    for path in (p for p in SCANNED if p.suffix == '.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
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


def _pins() -> list[tuple[str, HubFilePin]]:
    rows = [
        (f'face:{key}', pin)
        for key, cfg in download_face_models.MODELS.items()
        for pin in cfg['pins']
    ]
    rows += [
        (f'ocr:{key}', pin) for key, cfg in download_paddleocr.MODELS.items() for pin in cfg['pins']
    ]
    rows += [('scrfd_constants', pin) for pin in scrfd_constants.DOWNLOAD_PINS]
    return rows


@pytest.mark.parametrize(
    ('label', 'pin'), _pins(), ids=lambda v: v if isinstance(v, str) else v.url
)
def test_every_pin_names_a_commit_and_a_checksum(label: str, pin: HubFilePin) -> None:
    assert pin.revision is not None
    assert COMMIT.fullmatch(pin.revision), label
    assert pin.sha256 is not None
    assert SHA256.fullmatch(pin.sha256), label
    assert pin.size_bytes is not None
    assert 'resolve/main' not in pin.url


def test_the_face_script_downloads_the_scrfd_pins_of_the_exporter() -> None:
    assert download_face_models.MODELS['scrfd_10g_bnkps']['pins'] == scrfd_constants.DOWNLOAD_PINS


def test_the_mirrors_of_one_model_name_the_same_file() -> None:
    # A mirror with other bytes is another model: only the arcface fallback differs, on purpose.
    models = {
        **{k: v for k, v in download_face_models.MODELS.items() if k != 'arcface_w600k_r50'},
        **download_paddleocr.MODELS,
    }
    for cfg in models.values():
        assert len({pin.sha256 for pin in cfg['pins']}) == 1


def test_both_arcface_downloaders_fetch_the_same_first_file() -> None:
    text = (ROOT / 'scripts' / 'lib' / 'download.sh').read_text(encoding='utf-8')
    first = download_face_models.MODELS['arcface_w600k_r50']['pins'][0]
    assert f'["arcface_w600k_r50.onnx"]="{first.sha256}"' in text
    assert _shell_vars(text)['FACEFUSION_REVISION'] == first.revision


class TestScrfdExporterDownload:
    """``scrfd_onnx.download_onnx`` fetches the pinned commit and refuses a file that is not the pin."""

    PAYLOAD = b'scrfd bytes'

    def _pin(self, data: bytes, repo: str) -> HubFilePin:
        return HubFilePin(repo, 'm.onnx', 'abc123', hashlib.sha256(data).hexdigest(), len(data))

    @pytest.fixture
    def fetched(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        import urllib.request

        urls: list[str] = []

        def fake_urlretrieve(url: str, path: Path) -> None:
            urls.append(url)
            Path(path).write_bytes(self.PAYLOAD)

        monkeypatch.setattr(urllib.request, 'urlretrieve', fake_urlretrieve)
        return urls

    def test_a_refused_source_is_dropped_and_the_next_pin_used(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fetched: list[str]
    ) -> None:
        pins = [self._pin(b'other bytes', 'org/first'), self._pin(self.PAYLOAD, 'org/second')]
        monkeypatch.setattr(scrfd_onnx, 'DOWNLOAD_PINS', pins)
        target = tmp_path / 'scrfd.onnx'
        assert scrfd_onnx.download_onnx(target) is True
        assert fetched == [p.url for p in pins]
        assert fetched[0] == 'https://huggingface.co/org/first/resolve/abc123/m.onnx'
        assert target.read_bytes() == self.PAYLOAD

    def test_every_source_refused_leaves_no_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fetched: list[str]
    ) -> None:
        monkeypatch.setattr(scrfd_onnx, 'DOWNLOAD_PINS', [self._pin(b'other bytes', 'org/first')])
        target = tmp_path / 'scrfd.onnx'
        assert scrfd_onnx.download_onnx(target) is False
        assert not target.exists()

    def test_an_existing_file_is_reused_only_when_it_is_the_pin(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fetched: list[str]
    ) -> None:
        monkeypatch.setattr(scrfd_onnx, 'DOWNLOAD_PINS', [self._pin(self.PAYLOAD, 'org/first')])
        target = tmp_path / 'scrfd.onnx'
        target.write_bytes(self.PAYLOAD)
        assert scrfd_onnx.download_onnx(target) is True
        assert fetched == []
        target.write_bytes(b'a 17 MB file of unknown origin')
        assert scrfd_onnx.download_onnx(target) is True
        assert len(fetched) == 1


def _shell_vars(text: str) -> dict[str, str]:
    return dict(re.findall(r'^([A-Z0-9_]+)="([^"$]*)"$', text, flags=re.MULTILINE))


def test_the_shell_downloader_pins_every_hub_url_and_checks_it() -> None:
    text = (ROOT / 'scripts' / 'lib' / 'download.sh').read_text(encoding='utf-8')
    variables = _shell_vars(text)
    urls = re.findall(r'https://huggingface\.co/[^"\s]+', text)
    assert urls
    for url in urls:
        match = re.fullmatch(r'https://huggingface\.co/[^/]+/[^/]+/resolve/([^/]+)/.+', url)
        assert match, url
        revision = match.group(1)
        if revision.startswith('${'):
            revision = variables[revision.strip('${}')]
        assert COMMIT.fullmatch(revision), url

    checksums = dict(re.findall(r'\["([^"]+)"\]="([0-9a-f]{64})"', text))
    for file in ('scrfd_10g_bnkps.onnx', 'arcface_w600k_r50.onnx'):
        assert file in checksums, f'{file} has no sha256 in download.sh'


def test_the_shell_and_python_scrfd_pins_agree() -> None:
    text = (ROOT / 'scripts' / 'lib' / 'download.sh').read_text(encoding='utf-8')
    variables = _shell_vars(text)
    primary = scrfd_constants.DOWNLOAD_PINS[0]
    assert variables['SCRFD_REVISION'] == primary.revision
    assert f'["scrfd_10g_bnkps.onnx"]="{primary.sha256}"' in text

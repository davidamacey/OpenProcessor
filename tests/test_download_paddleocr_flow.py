"""Characterization of ``download_model`` flow: skip-if-pinned, source fallback, checksum and ONNX checks."""

import hashlib
import sys
from pathlib import Path

import pytest


EXPORT_DIR = Path(__file__).resolve().parents[1] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

import download_paddleocr as dl
from hub_pins import HubFilePin


DOWNLOADED = b'x' * 2048


@pytest.fixture
def calls(monkeypatch, tmp_path):
    monkeypatch.setattr(dl, 'OUTPUT_DIR', tmp_path)
    log: dict[str, list] = {'download': [], 'verify': []}
    state = {'verify': True, 'payload': DOWNLOADED}

    def fake_download(url, path, _name):
        log['download'].append(url)
        path.write_bytes(state['payload'])
        return True

    def fake_verify(path):
        log['verify'].append(path.name)
        return state['verify']

    monkeypatch.setattr(dl, 'download_with_progress', fake_download)
    monkeypatch.setattr(dl, 'verify_onnx_model', fake_verify)
    log['state'] = state  # type: ignore[assignment]
    return log


def _pin(data: bytes = DOWNLOADED, repo: str = 'a') -> HubFilePin:
    return HubFilePin(repo, 'm.onnx', 'abc123', hashlib.sha256(data).hexdigest(), len(data))


def _cfg(pins=None, **extra):
    return {'filename': 'm.onnx', 'description': 'd', 'pins': pins or [_pin()], **extra}


def test_existing_pinned_onnx_verified_is_skipped(calls, tmp_path):
    (tmp_path / 'm.onnx').write_bytes(DOWNLOADED)
    assert dl.download_model('m', _cfg(size_mb=1)) is True
    assert calls['download'] == []


def test_existing_file_that_is_not_the_pin_is_downloaded_again(calls, tmp_path):
    (tmp_path / 'm.onnx').write_bytes(b'an older unpinned download')
    assert dl.download_model('m', _cfg(size_mb=1)) is True
    assert calls['download'] == [_pin().url]


def test_existing_pinned_file_that_is_not_valid_onnx_is_downloaded_again(calls, tmp_path):
    (tmp_path / 'm.onnx').write_bytes(DOWNLOADED)
    calls['state']['verify'] = False
    assert dl.download_model('m', _cfg(size_mb=1)) is False
    assert calls['download'] == [_pin().url]


def test_force_redownloads(calls, tmp_path):
    (tmp_path / 'm.onnx').write_bytes(DOWNLOADED)
    assert dl.download_model('m', _cfg(), force=True) is True
    assert calls['download'] == [_pin().url]


def test_the_download_url_names_the_pinned_commit(calls):
    assert dl.download_model('m', _cfg()) is True
    assert calls['download'] == ['https://huggingface.co/a/resolve/abc123/m.onnx']


def test_a_download_with_the_wrong_checksum_is_refused_and_the_next_source_used(calls, tmp_path):
    cfg = _cfg(pins=[_pin(b'other bytes', repo='a'), _pin(repo='b')])
    assert dl.download_model('m', cfg) is True
    assert calls['download'] == [p.url for p in cfg['pins']]
    assert (tmp_path / 'm.onnx').read_bytes() == DOWNLOADED
    assert calls['verify'] == ['m.onnx']  # the refused download never reached the ONNX check


def test_every_source_refused_leaves_no_file(calls, tmp_path):
    calls['state']['payload'] = b'tampered'
    assert dl.download_model('m', _cfg()) is False
    assert not (tmp_path / 'm.onnx').exists()
    assert calls['verify'] == []


def test_failed_verification_falls_through_and_removes_file(calls, tmp_path):
    calls['state']['verify'] = False
    cfg = _cfg(pins=[_pin(repo='a'), _pin(repo='b')])
    assert dl.download_model('m', cfg) is False
    assert calls['download'] == [p.url for p in cfg['pins']]
    assert not (tmp_path / 'm.onnx').exists()


def test_the_medium_models_and_the_rec_config_are_pinned_and_the_config_is_not_checked_as_onnx(
    calls, tmp_path
):
    assert set(dl.MODELS) == {
        'ppocrv6_det_medium',
        'ppocrv6_rec_medium',
        'ppocrv6_rec_medium_config',
    }
    for config in dl.MODELS.values():
        (pin,) = config['pins']
        assert pin.revision
        assert len(pin.sha256) == 64
        assert pin.size_bytes
        assert 'medium' in pin.repo_id
    config_entry = dl.MODELS['ppocrv6_rec_medium_config']
    payload = b'y' * 64
    calls['state']['payload'] = payload
    pin = HubFilePin('a', 'inference.yml', 'abc', hashlib.sha256(payload).hexdigest(), 64)
    assert dl.download_model('c', {**config_entry, 'pins': [pin]}) is True
    assert calls['verify'] == []

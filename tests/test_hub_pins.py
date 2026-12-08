"""The shared Hugging Face file pin (``export/hub_pins.py``): its URL and its checksum refusals.

A pin that verifies nothing, or a mismatch that passes, would let a re-uploaded file change a
model under an existing index, so the refusals are tested on real files, with no network.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest


EXPORT_DIR = Path(__file__).resolve().parents[1] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

import hub_pins


def _pin_for_file(path: Path, *, size: bool = True) -> hub_pins.HubFilePin:
    data = path.read_bytes()
    return hub_pins.HubFilePin(
        repo_id='org/repo',
        filename=path.name,
        revision='abc123',
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data) if size else None,
    )


class TestUrl:
    def test_resolves_the_pinned_revision_not_main(self) -> None:
        pin = hub_pins.HubFilePin('org/repo', 'models/a b.onnx', 'abc123', None)
        assert pin.url == 'https://huggingface.co/org/repo/resolve/abc123/models/a%20b.onnx'

    def test_an_unpinned_reference_has_no_url(self) -> None:
        with pytest.raises(ValueError, match='org/repo'):
            _ = hub_pins.HubFilePin('org/repo', 'a.onnx', None, None).url


class TestVerify:
    def test_matching_file_passes(self, tmp_path: Path) -> None:
        f = tmp_path / 'w.pt'
        f.write_bytes(b'x' * 1000)
        hub_pins.verify_file(f, _pin_for_file(f))

    def test_sha_mismatch_raises(self, tmp_path: Path) -> None:
        f = tmp_path / 'w.pt'
        f.write_bytes(b'x' * 1000)
        pin = _pin_for_file(f, size=False)
        f.write_bytes(b'y' * 1000)
        with pytest.raises(hub_pins.ChecksumMismatchError, match='SHA-256'):
            hub_pins.verify_file(f, pin)

    def test_truncated_file_fails_fast_on_size(self, tmp_path: Path) -> None:
        f = tmp_path / 'w.pt'
        f.write_bytes(b'x' * 1000)
        pin = _pin_for_file(f)
        f.write_bytes(b'x' * 10)
        with pytest.raises(hub_pins.ChecksumMismatchError, match='truncated'):
            hub_pins.verify_file(f, pin)

    def test_a_pin_without_a_checksum_verifies_nothing(self, tmp_path: Path) -> None:
        f = tmp_path / 'w.pt'
        f.write_bytes(b'anything')
        hub_pins.verify_file(f, hub_pins.HubFilePin('org/repo', 'w.pt', None, None))

    def test_streaming_hash_matches_hashlib(self, tmp_path: Path) -> None:
        f = tmp_path / 'w.pt'
        data = bytes(range(256)) * 300
        f.write_bytes(data)
        assert hub_pins.sha256_file(f, chunk_size=1000) == hashlib.sha256(data).hexdigest()


class TestMatchesAny:
    def test_a_file_equal_to_one_of_the_pins_matches(self, tmp_path: Path) -> None:
        f = tmp_path / 'w.onnx'
        f.write_bytes(b'weights')
        other = hub_pins.HubFilePin('org/other', 'w.onnx', 'abc', '0' * 64)
        assert hub_pins.matches_any(f, [other, _pin_for_file(f)])

    def test_a_file_equal_to_none_of_the_pins_does_not_match(self, tmp_path: Path) -> None:
        f = tmp_path / 'w.onnx'
        f.write_bytes(b'weights')
        assert not hub_pins.matches_any(f, [hub_pins.HubFilePin('o/r', 'w.onnx', 'abc', '0' * 64)])

    def test_a_pin_without_a_checksum_never_matches(self, tmp_path: Path) -> None:
        f = tmp_path / 'w.onnx'
        f.write_bytes(b'weights')
        assert not hub_pins.matches_any(f, [hub_pins.HubFilePin('o/r', 'w.onnx', 'abc', None)])

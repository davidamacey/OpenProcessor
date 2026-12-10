"""digests.py: fill BENCH_DIGEST_B_* from `docker buildx imagetools inspect` text."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pytest

from scripts.research.bench3 import digests


if TYPE_CHECKING:
    from pathlib import Path


D = 'sha256:' + 'ab' * 32
INSPECT = f"""Name:      docker.io/davidamacey/openprocessor-triton:0.7.0
MediaType: application/vnd.oci.image.index.v1+json
Digest:    {D}

Manifests:
  Name:        docker.io/davidamacey/openprocessor-triton:0.7.0@sha256:{'cd' * 32}
  MediaType:   application/vnd.oci.image.manifest.v1+json
  Platform:    linux/amd64
"""
CONFIG = 'BENCH_REF_A=x\nBENCH_DIGEST_B_TRITON=\nBENCH_DIGEST_B_EXPORT=\n'


def test_the_top_level_digest_is_the_index_digest_not_a_platform_manifest() -> None:
    assert digests.parse_digest(INSPECT) == D


def test_text_without_a_digest_is_refused() -> None:
    with pytest.raises(digests.DigestError, match='no "Digest'):
        digests.parse_digest('Name: x\n')


def test_fill_sets_one_line_and_leaves_the_others() -> None:
    out = digests.fill(CONFIG, 'BENCH_DIGEST_B_TRITON', D)
    assert f'BENCH_DIGEST_B_TRITON={D}\n' in out
    assert 'BENCH_DIGEST_B_EXPORT=\n' in out
    assert out.startswith('BENCH_REF_A=x\n')


def test_fill_refuses_a_variable_that_is_not_a_b_digest_or_not_there() -> None:
    with pytest.raises(digests.DigestError, match='not a BENCH_DIGEST_B_'):
        digests.fill(CONFIG, 'BENCH_REF_A', D)
    with pytest.raises(digests.DigestError, match='no line'):
        digests.fill(CONFIG, 'BENCH_DIGEST_B_API', D)


def test_empty_vars_lists_what_is_still_to_fill() -> None:
    assert digests.empty_vars(digests.fill(CONFIG, 'BENCH_DIGEST_B_TRITON', D)) == [
        'BENCH_DIGEST_B_EXPORT'
    ]


def test_set_reads_inspect_output_from_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / 'config.env'
    cfg.write_text(CONFIG)
    monkeypatch.setattr('sys.stdin', io.StringIO(INSPECT))
    assert digests.main(['set', '--config', str(cfg), '--var', 'BENCH_DIGEST_B_TRITON']) == 0
    assert f'BENCH_DIGEST_B_TRITON={D}' in cfg.read_text()
    assert capsys.readouterr().out.strip() == f'BENCH_DIGEST_B_TRITON={D}'


def test_check_fails_while_a_digest_is_empty(tmp_path: Path) -> None:
    cfg = tmp_path / 'config.env'
    cfg.write_text(CONFIG)
    assert digests.main(['check', '--config', str(cfg)]) == 1
    cfg.write_text('BENCH_DIGEST_B_TRITON=' + D + '\n')
    assert digests.main(['check', '--config', str(cfg)]) == 0

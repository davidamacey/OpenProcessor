"""Offline tests of the raw.pixls.us part of scripts/datasets/fetch_metadata_testset.py."""

from __future__ import annotations

import json
from typing import Any

import pytest

from scripts.datasets import fetch_metadata_testset as fm
from scripts.datasets._common import FetchError


CC0 = "<a href='https:\\/\\/creativecommons.org\\/publicdomain\\/zero\\/1.0\\/' class='cc'>co<\\/a>"
NC = "<a href='http:\\/\\/creativecommons.org\\/licenses\\/by-nc-sa\\/4.0\\/' class='cc'>cbna<\\/a>"


def _row(make: str, model: str, fid: int, size: str, licence: str = CC0) -> list[str]:
    sha = f'{fid:064x}'
    name = f'{make} - {model} - RAW.CR2'
    file_html = (
        f"<a href='https://raw.pixls.us/getfile.php/{fid}/nice/{name}'>{name}</a>"
        f"<div class='checksumdata'><span title='sha256 Checksum'>{sha}</span>&nbsp;({size})</div>"
    )
    return [make, model, 'RAW', '10', '', licence.replace('\\/', '/'), '2016-12-29', file_html, '']


LISTING = json.dumps(
    {
        'data': [
            _row('Canon', 'EOS 7D', 1, '15.50MB'),
            _row('Canon', 'EOS 7D', 2, '10.55MB'),
            _row('Nikon', 'D90', 3, '800.00KB', NC),
            _row('Sony', 'A7', 4, '1.20GB'),
        ]
    }
)


def test_parse_listing_reads_licence_size_sha_and_quotes_url() -> None:
    rows = fm.parse_pixls_listing(LISTING)
    assert len(rows) == 4
    first = rows[0]
    assert first['licence'] == 'CC0-1.0'
    assert first['licence_url'] == 'https://creativecommons.org/publicdomain/zero/1.0/'
    assert first['sha256'] == f'{1:064x}'
    assert first['size_mb'] == pytest.approx(15.5)
    assert (
        first['url'] == 'https://raw.pixls.us/getfile.php/1/nice/Canon%20-%20EOS%207D%20-%20RAW.CR2'
    )
    assert rows[2]['licence'] == 'CC-BY-NC-SA-4.0'
    assert rows[2]['licence_url'].startswith('https://')
    assert rows[2]['size_mb'] == pytest.approx(0.8)
    assert rows[3]['size_mb'] == pytest.approx(1200)


def test_parse_listing_refuses_an_unknown_licence() -> None:
    bad = json.loads(LISTING)
    bad['data'][0][5] = "<a href='https://example.com/terms'>x</a>"
    with pytest.raises(FetchError):
        fm.parse_pixls_listing(json.dumps(bad))


def test_select_takes_smallest_per_model_first() -> None:
    rows = fm.parse_pixls_listing(LISTING)
    got = fm.select_pixls(rows, 3)
    ids = sorted(r['url'].split('/')[4] for r in got)
    assert ids == ['2', '3', '4']  # the smaller Canon file, then one file per other model


def test_select_fills_with_next_smallest_up_to_limit() -> None:
    rows = fm.parse_pixls_listing(LISTING)
    assert len(fm.select_pixls(rows, 4)) == 4
    assert len(fm.select_pixls(rows, 99)) == 4


def test_local_name_uses_the_file_id() -> None:
    cand: dict[str, Any] = fm.parse_pixls_listing(LISTING)[0]
    assert fm.local_name(cand) == '1__Canon - EOS 7D - RAW.CR2'


def test_parse_listing_reads_lowercase_kb() -> None:
    rows = json.loads(LISTING)
    rows['data'][0] = _row('Kodak', 'DC120', 5, '823.56kB')
    got = fm.parse_pixls_listing(json.dumps(rows))
    assert got[0]['size_mb'] == pytest.approx(0.82356)

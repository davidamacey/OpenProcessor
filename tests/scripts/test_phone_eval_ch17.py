"""Chapter 17 rows of the phone kit: ``hdr``, ``hints``, ``shared`` and ``compare --platform android`` (lane EK17).

Offline only: each bar function is fed a good result and a planted bad one, and each row runs against a hand-built
stand-in server whose bugs are switches.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _phone_api as api,
    _phone_hdr_set as hdr_set,
    _phone_kit as kit_mod,
    _phone_rows_hdr as hdr_rows,
    _phone_upload as up,
    phone_eval,
)


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from scripts.bench._eval_api import Bar


def relaxed(row: str, **over: int) -> dict[str, Bar]:
    """The row's registered bars with a smaller minimum, so a hand-built world can be scored."""
    return {b.name: replace(b, min_photos=over.get(b.name, 1)) for b in phone_eval.ROW_BARS[row]}


def by_bar(verdicts: list[dict[str, Any]]) -> dict[str, str]:
    return {v['bar']: v['verdict'] for v in verdicts}


# ------------------------------------------------------------------ the HDR set


def test_the_set_pins_every_sample_and_names_its_licence() -> None:
    assert len({s.name for s in hdr_set.SAMPLES}) == len(hdr_set.SAMPLES)
    for s in hdr_set.SAMPLES:
        assert len(s.sha256) == 64
        assert s.licence
        assert s.expected in (*hdr_set.HDR_KINDS, hdr_set.SDR_KIND)
        assert s.url.startswith('https://')
        assert s.url.endswith(s.name)
    assert hdr_set.HDR_COUNT == 14
    assert hdr_set.CONTROL_COUNT == 3
    expected = hdr_set.expected_kinds()
    # the files that carry a PQ base and a gain map read gain_map (INTERFACE section 6: the gain map comes first)
    assert expected['seine_hdr_srgb.avif'] == 'gain_map'
    assert expected['seine_hdr_rec2020.avif'] == 'pq'


def test_a_download_with_other_bytes_is_refused_and_leaves_no_file(tmp_path: Path) -> None:
    sample = hdr_set.SAMPLES[0]
    with pytest.raises(hdr_set.SampleError):
        hdr_set.fetch_samples(tmp_path, [sample], get=lambda url: b'not the pinned bytes')
    assert not (tmp_path / sample.name).exists()


def test_a_good_download_is_written_once_and_a_kept_file_is_not_fetched_again(
    tmp_path: Path,
) -> None:
    data = b'pinned bytes'
    sample = replace(hdr_set.SAMPLES[0], sha256=hashlib.sha256(data).hexdigest())
    calls: list[str] = []

    def get(url: str) -> bytes:
        calls.append(url)
        return data

    assert hdr_set.fetch_samples(tmp_path, [sample], get=get) == [sample.name]
    assert hdr_set.fetch_samples(tmp_path, [sample], get=get) == []
    assert calls == [sample.url]
    assert hdr_set.verify_folder(tmp_path, [sample]) == []


def test_a_changed_or_missing_file_fails_the_checksum_gate_before_any_upload(
    tmp_path: Path,
) -> None:
    data = b'pinned bytes'
    good = replace(hdr_set.SAMPLES[0], sha256=hashlib.sha256(data).hexdigest())
    missing = replace(hdr_set.SAMPLES[1], name='gone.jpg')
    (tmp_path / good.name).write_bytes(data)
    assert hdr_set.verify_folder(tmp_path, [good, missing]) == ['gone.jpg']
    (tmp_path / good.name).write_bytes(data + b'!')
    with pytest.raises(hdr_set.SampleError, match=good.name):
        hdr_set.require_verified(tmp_path, [good])


# ------------------------------------------------------------------ the hdr bars


SAME = 'same as the info'


def served(
    kind: str | None, label: str | None = 'word', feed: str | None = SAME
) -> hdr_rows.Served:
    return hdr_rows.Served(kind, label, kind if feed == SAME else feed)


EXPECTED = {'a': 'gain_map', 'b': 'pq', 'c': 'none', 'd': 'none'}


def good_world() -> dict[str, hdr_rows.Served]:
    return {
        'a': served('gain_map', 'HDR (gain map)'),
        'b': served('pq', 'HDR (PQ)'),
        'c': served('none', 'Standard range'),
        'd': served('none', 'Standard range'),
    }


def bad(counts: tuple[int, int]) -> int:
    return counts[0]


def test_a_right_world_has_no_miss_no_false_hdr_nothing_unread() -> None:
    c = hdr_rows.hdr_counts(EXPECTED, good_world())
    assert (bad(c.misses), bad(c.false_hdr), bad(c.unread)) == (0, 0, 0)
    assert (bad(c.feed_differs), bad(c.label_missing)) == (0, 0)
    assert c.misses[1] == 2
    assert c.false_hdr[1] == 2


def test_a_missed_hdr_file_is_a_miss_whether_it_reads_none_or_the_other_kind() -> None:
    world = good_world() | {
        'a': served('none', 'Standard range'),
        'b': served('gain_map', 'HDR (gain map)'),
    }
    assert bad(hdr_rows.hdr_counts(EXPECTED, world).misses) == 2


def test_an_sdr_file_read_as_hdr_is_a_false_hdr_and_is_not_a_miss() -> None:
    world = good_world() | {'c': served('gain_map', 'HDR (gain map)')}
    c = hdr_rows.hdr_counts(EXPECTED, world)
    assert bad(c.false_hdr) == 1
    assert bad(c.misses) == 0


def test_a_file_not_read_yet_is_unread_and_neither_a_miss_nor_a_false_hdr() -> None:
    world = good_world() | {'a': served(None, None, None), 'c': served(None, None, None)}
    c = hdr_rows.hdr_counts(EXPECTED, world)
    assert (bad(c.unread), bad(c.misses), bad(c.false_hdr)) == (2, 0, 0)
    assert c.feed_differs[1] == 2  # only files that were read are compared with the feed


def test_a_feed_that_disagrees_with_the_info_or_leaves_a_photo_out_is_counted() -> None:
    world = good_world() | {
        'a': served('gain_map', 'HDR (gain map)', 'none'),
        'b': served('pq', 'HDR (PQ)', None),
    }
    assert bad(hdr_rows.hdr_counts(EXPECTED, world).feed_differs) == 2


def test_a_missing_word_and_a_word_that_differs_within_a_kind_are_counted() -> None:
    world = good_world() | {'c': served('none', None), 'd': served('none', 'Standard range')}
    assert bad(hdr_rows.hdr_counts(EXPECTED, world).label_missing) == 1
    many = {k: served('none', 'Standard range') for k in 'wxyz'} | {'q': served('none', 'SDR')}
    assert bad(hdr_rows.hdr_counts(dict.fromkeys(many, 'none'), many).label_missing) == 1


def test_the_hdr_bars_are_all_zero_bars_and_each_scores_a_planted_bad_result() -> None:
    bars = relaxed('hdr')
    assert all(b.point == 0.0 and b.side == 'upper' for b in bars.values())
    world = good_world() | {'a': served('none', 'Standard range'), 'c': served('pq', 'HDR (PQ)')}
    verdicts = by_bar(hdr_rows.score_hdr(bars, hdr_rows.hdr_counts(EXPECTED, world)))
    assert verdicts['hdr_misses'] == 'fail'
    assert verdicts['hdr_false'] == 'fail'
    assert verdicts['hdr_unread'] == 'pass'
    ok = by_bar(hdr_rows.score_hdr(bars, hdr_rows.hdr_counts(EXPECTED, good_world())))
    assert set(ok.values()) == {'pass'}


def test_the_registered_minimums_need_the_whole_set_so_a_short_run_is_too_few() -> None:
    bars = {b.name: b for b in phone_eval.ROW_BARS['hdr']}
    assert bars['hdr_misses'].min_photos == hdr_set.HDR_COUNT
    assert bars['hdr_false'].min_photos == hdr_rows.SDR_PHOTOS + hdr_set.CONTROL_COUNT
    verdicts = by_bar(hdr_rows.score_hdr(bars, hdr_rows.hdr_counts(EXPECTED, good_world())))
    assert set(verdicts.values()) == {'too_few'}


# ------------------------------------------------------------------ the hdr row against a stand-in server


class HdrServer:
    """Serves the info of the photos it holds and a ``photo.v2`` feed; ``kinds`` can be made wrong."""

    def __init__(self, kinds: Mapping[str, str | None]) -> None:
        self.kinds = dict(kinds)
        self.feed_kinds: dict[str, str | None] = dict(kinds)
        self.reads = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix('/curation/projects/p/library')
        if path == '/phone/config':
            return httpx.Response(200, json={'upload_base_url': 'http://t/uploads/'})
        if path.startswith('/phone/devices/'):
            return httpx.Response(204)
        if path.startswith('/photos/'):
            image_id = path.rsplit('/', 1)[-1]
            if image_id not in self.kinds:
                return httpx.Response(404)
            self.reads += 1
            kind = (
                self.kinds[image_id] if self.reads > 3 else None
            )  # read a little after the upload
            word = {'none': 'Standard range', 'gain_map': 'HDR (gain map)', 'pq': 'HDR (PQ)'}.get(
                kind or ''
            )
            return httpx.Response(200, json={'hdr_kind': kind, 'hdr_label': word})
        if path == '/phone/sync/stream':
            body = json.loads(request.content)
            assert body['kinds'] == ['photo.v2']
            lines = [
                {'type': 'photo.v2', 'data': {'image_id': i, 'hdr_kind': k}}
                for i, k in self.feed_kinds.items()
            ]
            lines.append({'type': 'sync.complete.v1', 'data': {}})
            return httpx.Response(200, content=''.join(json.dumps(x) + '\n' for x in lines))
        return httpx.Response(500)


def make_hdr_kit(
    server: HdrServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str]
) -> kit_mod.Kit:
    folder = tmp_path / 'hdr_set'
    folder.mkdir()
    samples = []
    for name in names:
        data = name.encode()
        (folder / name).write_bytes(data)
        samples.append(
            replace(
                next(s for s in hdr_set.SAMPLES if s.name == name),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    monkeypatch.setattr(hdr_set, 'SAMPLES', tuple(samples))
    monkeypatch.setattr(hdr_rows, 'sdr_photos', lambda kit: [tmp_path / 'sdr1.jpg'])
    monkeypatch.setattr(
        hdr_rows,
        'file_facts',
        lambda path: {'image_id': f'id-{path.name}', 'sha256': 'x' * 64, 'size': 1},
    )
    monkeypatch.setattr(
        hdr_rows, 'tus_upload', lambda *a, **k: up.Outcome(status=204, result='ingested')
    )
    monkeypatch.setattr(hdr_rows.time, 'sleep', lambda s: None)
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    return kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {'hdr_dir': str(folder)}, timeout=5)


def test_the_hdr_row_passes_on_a_server_that_reads_every_file_right(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ['seine_hdr_rec2020.avif', 'seine_hdr_srgb.avif', 'jpeg_image.jpg']
    kinds = {
        'id-seine_hdr_rec2020.avif': 'pq',
        'id-seine_hdr_srgb.avif': 'gain_map',
        'id-jpeg_image.jpg': 'none',
        'id-sdr1.jpg': 'none',
    }
    kit = make_hdr_kit(HdrServer(kinds), tmp_path, monkeypatch, names)
    verdicts = by_bar(hdr_rows.row_hdr(kit, relaxed('hdr')))
    assert set(verdicts.values()) == {'pass'}, verdicts


def test_the_hdr_row_fails_a_server_that_misses_a_gain_map_and_calls_an_sdr_photo_hdr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ['seine_hdr_rec2020.avif', 'seine_hdr_srgb.avif', 'jpeg_image.jpg']
    kinds = {
        'id-seine_hdr_rec2020.avif': 'pq',
        'id-seine_hdr_srgb.avif': 'none',
        'id-jpeg_image.jpg': 'none',
        'id-sdr1.jpg': 'gain_map',
    }
    server = HdrServer(kinds)
    server.feed_kinds['id-seine_hdr_rec2020.avif'] = 'none'
    verdicts = by_bar(
        hdr_rows.row_hdr(make_hdr_kit(server, tmp_path, monkeypatch, names), relaxed('hdr'))
    )
    assert verdicts['hdr_misses'] == 'fail'
    assert verdicts['hdr_false'] == 'fail'
    assert verdicts['hdr_feed_differs'] == 'fail'


def test_the_hdr_row_waits_for_a_set_that_is_not_fetched_and_names_it(tmp_path: Path) -> None:
    http = api.PhoneHttp(
        'http://t', 'p', transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {}, timeout=5)
    out = hdr_rows.row_hdr(kit, relaxed('hdr'))
    assert [v['verdict'] for v in out] == ['not_measured']
    assert 'hdr' in out[0]['reason']


def test_the_hdr_row_reads_the_upload_address_the_config_model_names(tmp_path: Path) -> None:
    server = HdrServer({})
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {}, timeout=5)
    assert hdr_rows.served_upload_url(kit) == 'http://t/uploads/'
    assert (
        hdr_rows.served_upload_url(replace(kit, options={'upload_url': 'http://x/'})) == 'http://x/'
    )


def test_the_cli_lists_the_hdr_row_with_its_bars() -> None:
    text = '\n'.join(phone_eval.BARS.lines())
    for name in ('hdr_misses', 'hdr_false', 'hdr_unread', 'hdr_feed_differs', 'hdr_label_missing'):
        assert name in text
    assert 'hdr' in phone_eval.ROWS
    assert phone_eval.build_parser().parse_args(['--row', 'hdr']).row == ['hdr']

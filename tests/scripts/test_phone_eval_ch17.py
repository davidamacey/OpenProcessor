"""Chapter 17 rows of the phone kit: ``hdr``, ``hints``, ``shared`` and ``compare --platform android`` (lane EK17).

Offline only: each bar function is fed a good result and a planted bad one, and each row runs against a hand-built
stand-in server whose bugs are switches.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _phone_api as api,
    _phone_hdr_set as hdr_set,
    _phone_kit as kit_mod,
    _phone_rows_android as android_rows,
    _phone_rows_hdr as hdr_rows,
    _phone_rows_hints as hints_rows,
    _phone_rows_shared as shared_rows,
    _phone_rows_upload as upload_rows,
    _phone_upload as up,
    phone_eval,
)
from src.utils import http_download
from tests._fake_args import fake_as
from tests.scripts._phone_fakes import FakePhoneServer
from tests.scripts._phone_fakes_library import FakeLibrary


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


def test_the_fetch_names_the_project_the_way_wikimedia_asks() -> None:
    """Commons answered 429 to a client with no contact in its User-Agent; the repo's one identified string is
    https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy's shape."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers['user-agent'])
        return httpx.Response(200, content=b'x')

    real = httpx.Client
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            hdr_set.httpx,
            'Client',
            lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
        )
        assert hdr_set.download('https://upload.wikimedia.org/x.jpg') == b'x'
    assert seen == [http_download.USER_AGENT]
    assert 'https://' in seen[0]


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
        hdr_rows, 'tus_upload', lambda *a, **k: up.Outcome(status=204, result='accepted')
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


def test_the_files_option_sets_how_many_sdr_photos_the_hdr_row_sends(tmp_path: Path) -> None:
    val = tmp_path / 'data' / 'coco_val2017' / 'val2017'
    val.mkdir(parents=True)
    (tmp_path / 'data' / 'op-bench-v1' / 'manifests').mkdir(parents=True)
    (tmp_path / 'data' / 'op-bench-v1' / 'manifests' / 'coco2k.txt').write_text('')
    for i in range(6):
        (val / f'{i:06d}.jpg').write_bytes(b'x')
    opts: dict[str, Any] = {'data_root': tmp_path / 'data', 'files': 3}
    kit = kit_mod.Kit(
        fake_as(api.PhoneHttp, None), 'p', sets.WorkTree(tmp_path / 'work'), 0, opts, timeout=5
    )
    assert len(hdr_rows.sdr_photos(kit)) == 3
    with pytest.raises(kit_mod.SetupError, match='the row needs 200'):
        hdr_rows.sdr_photos(replace(kit, options={**opts, 'files': None}))


def test_the_hdr_row_reads_the_upload_address_the_config_model_names(tmp_path: Path) -> None:
    server = HdrServer({})
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {}, timeout=5)
    assert upload_rows.upload_base(kit) == 'http://t/uploads/'
    assert upload_rows.upload_base(replace(kit, options={'upload_url': 'http://x/'})) == 'http://x/'


def test_the_cli_lists_the_hdr_row_with_its_bars() -> None:
    text = '\n'.join(phone_eval.BARS.lines())
    for name in ('hdr_misses', 'hdr_false', 'hdr_unread', 'hdr_feed_differs', 'hdr_label_missing'):
        assert name in text
    assert 'hdr' in phone_eval.ROWS
    assert phone_eval.build_parser().parse_args(['--row', 'hdr']).row == ['hdr']


# ------------------------------------------------------------------ hints: the pure parts


def detail(**over: Any) -> dict[str, Any]:
    return {
        'image_id': 'a',
        'title': None,
        'text': {'ocr': 'TAP', 'available': True},
        'objects': [{'label': 'car', 'count': 1}],
        'phone_hints': [],
    } | over


def hinted(device: str = hints_rows.DEVICE_NAME, index: int = 0) -> dict[str, Any]:
    served = [
        {'kind': k, 'device': device, 'model': hints_rows.MODEL, 'payload': p}
        for k, p in hints_rows.hint_payloads(index).items()
    ]
    return detail(phone_hints=served)


def test_a_photo_with_server_text_and_labels_is_chosen_and_one_without_either_is_not() -> None:
    assert hints_rows.has_server_values(detail())
    assert not hints_rows.has_server_values(detail(text={'ocr': '', 'available': True}))
    assert not hints_rows.has_server_values(detail(objects=[]))


def test_hints_added_beside_do_not_change_the_server_values_but_an_override_does() -> None:
    assert hints_rows.changed_server_values({'a': detail()}, {'a': hinted()}) == 0
    assert hints_rows.changed_server_values({'a': detail()}, {'a': hinted() | {'objects': []}}) == 1
    assert hints_rows.changed_server_values({'a': detail()}, {'a': hinted() | {'title': 'x'}}) == 1
    assert hints_rows.changed_server_values({'a': detail()}, {}) == 1


def test_hints_are_beside_only_when_all_four_are_served_with_device_model_and_payload() -> None:
    assert hints_rows.hints_not_beside({'a': hinted()}, ['a'], hints_rows.DEVICE_NAME) == 0
    assert (
        hints_rows.hints_not_beside({'a': hinted('Other phone')}, ['a'], hints_rows.DEVICE_NAME)
        == 1
    )
    assert hints_rows.hints_not_beside({'a': detail()}, ['a'], hints_rows.DEVICE_NAME) == 1
    short = hinted()
    short['phone_hints'] = short['phone_hints'][:3]
    assert hints_rows.hints_not_beside({'a': short}, ['a'], hints_rows.DEVICE_NAME) == 1
    short = hinted()
    short['phone_hints'][0]['payload'] = {'lines': []}
    assert hints_rows.hints_not_beside({'a': short}, ['a'], hints_rows.DEVICE_NAME) == 1


def test_a_search_that_finds_a_hinted_photo_by_its_hint_text_is_counted() -> None:
    tile = [{'image_id': 'a'}, {'image_id': 'z'}]
    assert hints_rows.changed_by_hints([], tile, ['a', 'b']) == 1
    assert hints_rows.changed_by_hints(tile, [], ['a', 'b']) == 1
    assert hints_rows.changed_by_hints(tile, tile, ['a', 'b']) == 0
    assert hints_rows.changed_by_hints([], [], ['a']) == 0


def test_ids_outside_the_view_are_unique_shaped_like_a_real_one_and_never_held() -> None:
    real = 'abcdef0123456789'
    held = {real, real[:-4] + '0000'}
    made = hints_rows.outside_ids(real, held, 5)
    assert len(set(made)) == 5
    assert not set(made) & held
    assert all(len(m) == len(real) for m in made)


def observed(**over: Any) -> hints_rows.DraftObservations:
    good = {
        'title_before': 'Lisbon, June 2026',
        'title_after_offer': 'Lisbon, June 2026',
        'draft_after_offer': {'text': hints_rows.DRAFT_TITLE, 'state': 'offered'},
        'stale_refused_codes': ['title_facts_changed'],
        'title_after_use': hints_rows.DRAFT_TITLE,
        'draft_after_use': {'state': 'used'},
        'title_after_undo': 'Lisbon, June 2026',
        'title_after_dismiss': 'Lisbon, June 2026',
        'draft_after_dismiss': {'state': 'dismissed'},
    }
    return hints_rows.DraftObservations(**(good | over))


@pytest.mark.parametrize(
    ('over', 'bar'),
    [
        ({'title_after_offer': hints_rows.DRAFT_TITLE}, 'drafts_title_changed_before_use'),
        ({'draft_after_offer': None}, 'drafts_title_changed_before_use'),
        ({'stale_refused_codes': []}, 'drafts_stale_stored'),
        ({'title_after_use': 'Lisbon, June 2026'}, 'drafts_use_not_applied'),
        ({'draft_after_use': {'state': 'offered'}}, 'drafts_use_not_applied'),
        ({'title_after_undo': hints_rows.DRAFT_TITLE}, 'drafts_undo_not_restoring'),
        ({'title_after_dismiss': hints_rows.DRAFT_TITLE}, 'drafts_dismiss_changed_title'),
        ({'draft_after_dismiss': {'state': 'offered'}}, 'drafts_dismiss_changed_title'),
    ],
)
def test_each_draft_failure_is_flagged_on_its_own_bar_and_a_good_run_flags_none(
    over: dict[str, Any], bar: str
) -> None:
    assert sum(hints_rows.draft_failures(observed()).values()) == 0
    flagged = hints_rows.draft_failures(observed(**over))
    assert flagged[bar] == 1
    assert sum(flagged.values()) == 1


# ------------------------------------------------------------------ hints: the row against a stand-in server


class HintsLibrary(FakePhoneServer):
    """Photos with server values, hints stored beside them and one memory with title drafts; bugs are switches."""

    def __init__(self, photos: int = 6) -> None:
        super().__init__()
        self.names: dict[str, str] = {}
        self.details: dict[str, dict[str, Any]] = {}
        for i in range(photos):
            image_id = f'img{i:08d}'
            self.add_photo(image_id)
            self.details[image_id] = detail(image_id=image_id)
        self.memory: dict[str, Any] = {
            'memory_id': 'm1', 'title': 'Lisbon, June 2026', 'title_draft': None, 'revision': 1,
        }  # fmt: skip
        self.ops: list[dict[str, Any]] = []
        self.undo_titles: dict[str, str] = {}
        self.drafts_off = False
        self.override_server_values = False
        self.search_finds_hints = False
        self.by_meaning = 0  # photos any text finds by meaning, hints or not
        self.title_set_on_offer = False
        self.store_stale = False
        self.undo_does_nothing = False
        self.keep_outside = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix(hints_lib)
        body = json.loads(request.content) if request.content else {}
        if request.method == 'PUT' and path.startswith('/phone/devices/'):
            self.names[path.rsplit('/', 1)[-1]] = body['name']
        for route in (self.photo, self.hint_routes, self.memory_routes):
            answer = route(path, request.method, body, dict(request.url.params))
            if answer is not None:
                return answer
        return super().handler(request)

    def photo(
        self, path: str, method: str, body: dict[str, Any], params: dict[str, str]
    ) -> httpx.Response | None:
        if method == 'GET' and (m := re.fullmatch(r'/photos/(img\d+)', path)):
            return httpx.Response(200, json=self.details[m.group(1)])
        return None

    def hint_routes(
        self, path: str, method: str, body: dict[str, Any], params: dict[str, str]
    ) -> httpx.Response | None:
        if path == '/phone/hints':
            stored = dropped = 0
            for item in body['items']:
                target = self.details.get(item['image_id'])
                if target is None and not self.keep_outside:
                    dropped += 1
                    continue
                target = target or {'phone_hints': []}
                target['phone_hints'].append(
                    {
                        'kind': item['kind'],
                        'device': self.names[body['device_id']],
                        'model': item['model'],
                        'payload': item['payload'],
                    }
                )
                if self.override_server_values:
                    target['objects'] = []
                stored += 1
            sentence = (
                'Some photos are not ones this phone may send readings for.' if dropped else None
            )
            return httpx.Response(
                200, json={'stored': stored, 'dropped': dropped, 'dropped_sentence': sentence}
            )
        if path == '/search':
            found = list(self.details)[: self.by_meaning]
            if self.search_finds_hints:
                found += [i for i, d in self.details.items() if d['phone_hints'] and i not in found]
            hits = [{'image_id': i} for i in found]
            return httpx.Response(200, json={'photos': hits})
        return None

    def memory_routes(
        self, path: str, method: str, body: dict[str, Any], params: dict[str, str]
    ) -> httpx.Response | None:
        m = self.memory
        if path == '/memories':
            return httpx.Response(200, json={'memories': [{'memory_id': 'm1'}]})
        if path == '/phone/title_requests':
            return httpx.Response(
                200,
                json={
                    'items': [{'memory_id': 'm1', 'facts_revision': m['revision']}],
                    'next_cursor': None,
                },
            )
        if path == '/phone/title_drafts':
            return self.draft(body['items'][0])
        if path == '/memories/m1' and method == 'GET':
            return httpx.Response(200, json=m)
        return self.draft_actions(path, m)

    def draft_actions(self, path: str, m: dict[str, Any]) -> httpx.Response | None:
        if path == '/memories/m1/title_draft/use':
            m['title_draft']['state'] = 'used'
            self.edit_title(m['title_draft']['text'])
            return httpx.Response(200, json=m)
        if path == '/memories/m1/title_draft/dismiss':
            m['title_draft']['state'] = 'dismissed'
            return httpx.Response(200, json=m)
        if path == '/operations':
            return httpx.Response(200, json={'operations': self.ops[::-1]})
        if m_ := re.fullmatch(r'/operations/(.+)/undo', path):
            if not self.undo_does_nothing:
                m['title'] = self.undo_titles[m_.group(1)]
            next(o for o in self.ops if o['op_id'] == m_.group(1))['undone'] = True
            return httpx.Response(200, json={'n_media': 1})
        return None

    def edit_title(self, text: str) -> None:
        op_id = f'op{len(self.ops)}'
        self.undo_titles[op_id] = self.memory['title']
        self.ops.append({'op_id': op_id, 'kind': 'memory_edit', 'undone': False})
        self.memory['title'] = text
        self.memory['revision'] += 1

    def draft(self, item: dict[str, Any]) -> httpx.Response:
        if self.drafts_off:
            return httpx.Response(409, json={'detail': {'error': 'title_drafts_off'}})
        if item['facts_revision'] != self.memory['revision'] and not self.store_stale:
            return httpx.Response(
                200,
                json={'stored': 0, 'refused': [{'memory_id': 'm1', 'code': 'title_facts_changed'}]},
            )
        self.memory['title_draft'] = {'text': item['draft'], 'device': 'x', 'state': 'offered'}
        if self.title_set_on_offer:
            self.memory['title'] = item['draft']
        return httpx.Response(200, json={'stored': 1, 'refused': []})


hints_lib = '/curation/projects/p/library'


def make_hints_kit(
    server: HintsLibrary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any
) -> kit_mod.Kit:
    monkeypatch.setattr(hints_rows, 'HINT_PHOTOS', 4)
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    return kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, options, timeout=5)


def run_hints(
    server: HintsLibrary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any
) -> dict[str, str]:
    kit = make_hints_kit(server, tmp_path, monkeypatch, **options)
    return by_bar(hints_rows.row_hints(kit, relaxed('hints')))


def test_the_hints_row_passes_a_server_that_keeps_hints_beside_and_drafts_as_suggestions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verdicts = run_hints(HintsLibrary(), tmp_path, monkeypatch)
    assert set(verdicts.values()) == {'pass'}, verdicts
    assert 'drafts_undo_not_restoring' in verdicts
    assert 'drafts_off_stored' not in verdicts


@pytest.mark.parametrize(
    ('switch', 'bar'),
    [
        ('override_server_values', 'hints_server_values_changed'),
        ('search_finds_hints', 'hints_found_by_search'),
        ('keep_outside', 'hints_outside_view_not_dropped'),
        ('title_set_on_offer', 'drafts_title_changed_before_use'),
        ('store_stale', 'drafts_stale_stored'),
        ('undo_does_nothing', 'drafts_undo_not_restoring'),
    ],
)
def test_the_hints_row_fails_each_planted_bug_on_its_own_bar(
    switch: str, bar: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = HintsLibrary()
    setattr(server, switch, True)
    verdicts = run_hints(server, tmp_path, monkeypatch)
    assert verdicts[bar] == 'fail', verdicts


def test_photos_the_search_returns_by_meaning_alone_are_not_a_hint_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = HintsLibrary()
    server.by_meaning = 12
    assert run_hints(server, tmp_path, monkeypatch)['hints_found_by_search'] == 'pass'


def test_with_drafts_off_the_row_passes_a_server_that_refuses_and_fails_one_that_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = HintsLibrary()
    server.drafts_off = True
    assert run_hints(server, tmp_path, monkeypatch, drafts='off')['drafts_off_stored'] == 'pass'
    storing = HintsLibrary()
    assert run_hints(storing, tmp_path, monkeypatch, drafts='off')['drafts_off_stored'] == 'fail'


def test_the_drafts_mode_skip_scores_only_the_hints_and_a_bad_mode_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verdicts = run_hints(HintsLibrary(), tmp_path, monkeypatch, drafts='skip')
    assert not [b for b in verdicts if b.startswith('drafts_')]
    with pytest.raises(kit_mod.SetupError):
        run_hints(HintsLibrary(), tmp_path, monkeypatch, drafts='maybe')


def test_a_library_with_too_few_hinted_photos_is_too_few_and_not_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit = make_hints_kit(HintsLibrary(photos=2), tmp_path, monkeypatch)
    bars = {b.name: b for b in phone_eval.ROW_BARS['hints']}
    verdicts = by_bar(hints_rows.row_hints(kit, bars))
    assert verdicts['hints_server_values_changed'] == 'too_few'


# ------------------------------------------------------------------ shared: what the second phone holds


SID = 'share-1'


def line(kind: str, **data: Any) -> dict[str, Any]:
    return {'type': kind, 'data': data}


def member(image_id: str, **over: Any) -> dict[str, Any]:
    row = {
        'share_id': SID, 'album_id': 'al', 'image_id': image_id, 'position': 1.0, 'aspect': 1.5,
        'thumbhash': None, 'taken_local': None, 'taken_utc': None, 'place': None, 'file_name': None,
        'alt': 'Photo',
    }  # fmt: skip
    return row | over


def stream(
    *members: dict[str, Any], details: str = 'strip', allow_download: bool = False
) -> list[dict[str, Any]]:
    album = {
        'share_id': SID,
        'album_id': 'al',
        'details': details,
        'allow_download': allow_download,
    }
    return [
        line(shared_rows.SET_LINE, share_ids=[SID]),
        line(shared_rows.ALBUM_LINE, **album),
        *(line(shared_rows.MEMBER_LINE, **m) for m in members),
    ]


def test_the_replay_keeps_what_the_set_line_names_and_drops_the_rest() -> None:
    lines = [
        *stream(member('a'), member('b')),
        line(shared_rows.SET_LINE, share_ids=[]),
    ]
    held = shared_rows.replay(lines)
    assert not held.albums
    assert not held.members
    assert not shared_rows.still_served(held, SID)


def test_a_delete_line_removes_a_member_and_a_withheld_photo_that_is_held_is_counted() -> None:
    held = shared_rows.replay(
        [
            *stream(member('a'), member('b')),
            line(shared_rows.MEMBER_GONE, share_id=SID, album_id='al', image_id='b'),
        ]
    )
    assert set(held.members_of(SID)) == {'a'}
    assert shared_rows.withheld_served(held, SID, ['b', 'c']) == 0
    assert shared_rows.withheld_served(held, SID, ['a', 'c']) == 1
    assert shared_rows.visible_missing(held, SID, ['a', 'z']) == 1


def test_a_strip_row_with_a_date_a_place_a_file_name_or_a_favourite_is_a_violation() -> None:
    clean = shared_rows.replay(stream(member('a')))
    assert shared_rows.strip_violations(clean, SID) == 0
    for over in (
        {'taken_local': '2020-01-01T10:00:00'},
        {'taken_utc': 'x'},
        {'place': 'Lisbon'},
        {'file_name': 'a.jpg'},
        {'favourite': False},
    ):
        assert (
            shared_rows.strip_violations(shared_rows.replay(stream(member('a', **over))), SID) == 1
        )


def test_the_shared_album_is_wrong_unless_listed_with_the_shares_own_choices() -> None:
    held = shared_rows.replay(stream(member('a')))
    assert shared_rows.album_wrong(held, SID, 'strip', False) == 0
    assert shared_rows.album_wrong(held, SID, 'keep', False) == 1
    assert shared_rows.album_wrong(held, SID, 'strip', True) == 1
    assert shared_rows.album_wrong(shared_rows.replay([]), SID, 'strip', False) == 1


def jpeg_with(exif: dict[int, Any] | None = None) -> bytes:
    import io

    from PIL import Image

    image = Image.new('RGB', (8, 8), 'red')
    out = io.BytesIO()
    if exif:
        data = Image.Exif()
        for tag, value in exif.items():
            data[tag] = value
        image.save(out, 'JPEG', exif=data)
    else:
        image.save(out, 'JPEG')
    return out.getvalue()


def test_a_copy_that_still_carries_its_date_is_found_and_a_bare_picture_and_a_non_image_are_told_apart() -> (
    None
):
    assert shared_rows.exif_found(jpeg_with()) == []
    assert shared_rows.exif_found(jpeg_with({306: '2020:01:01 10:00:00'})) == ['tag 306']
    assert shared_rows.exif_found(b'<html>not a picture</html>') == ['not an image']


def test_the_sixteen_photos_are_split_by_what_happens_to_them_and_a_small_library_is_refused(
    tmp_path: Path,
) -> None:
    server = FakeLibrary(n_photos=40)
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    plan = shared_rows.choose_photos(http)
    assert [len(plan[k]) for k in ('plain', *shared_rows.WITHHELD_KINDS)] == [6, 2, 2, 2, 2, 2]
    assert len({i for ids in plan.values() for i in ids}) == shared_rows.PHOTOS_NEEDED
    small = kit_mod.Kit(
        api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(FakeLibrary(n_photos=5).handler)),
        'p', sets.WorkTree(tmp_path), 0, {}, timeout=5,
    )  # fmt: skip
    with pytest.raises(kit_mod.SetupError):
        shared_rows.choose_photos(small.http)


def test_the_shared_row_names_what_it_waits_for_and_every_withdrawal_of_the_gate_is_a_case(
    tmp_path: Path,
) -> None:
    http = api.PhoneHttp(
        'http://t', 'p', transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {'api': 'http://t'}, timeout=5)
    out = shared_rows.row_shared(kit, relaxed('shared'))
    assert [v['verdict'] for v in out] == ['not_measured']
    assert '--email' in out[0]['reason']
    # unsharing, leaving, a revoked grant, a removed group member and a disabled person
    assert len(shared_rows.WITHDRAWALS) == 5
    bars = {b.name for b in phone_eval.ROW_BARS['shared']}
    assert 'shared_withdrawal_missed' in bars
    assert 'shared_limited_key_accepted' in bars


def test_the_group_of_the_group_case_has_a_name_of_its_own_on_every_run() -> None:
    names: list[str] = []

    class Owner:
        def front(self, method: str, path: str, **kw: Any) -> httpx.Response:
            if method == 'POST' and path.endswith('/account/groups'):
                names.append(kw['json']['name'])
                return httpx.Response(201, json={'group_id': 'g'})
            return httpx.Response(200)

        library = front

    for _ in range(2):
        shared_rows.group_case(
            fake_as(shared_rows.Person, Owner()),
            fake_as(shared_rows.Person, SimpleNamespace(user_id='u2')),
            'al',
            'gr',
            lambda: 0,
        )
    assert len(set(names)) == 2


# ------------------------------------------------------------------ compare --platform android


def asset(ref: str, **over: Any) -> dict[str, Any]:
    return {
        'ref': ref,
        'role': 'original',
        'image_id': 'id-' + ref,
        'sha256': 'x',
        'favourite': False,
        'albums': [],
    } | over


def test_a_motion_photo_that_the_server_does_not_serve_as_live_is_wrong_and_a_missing_one_too() -> (
    None
):
    assets = [
        asset('m1', motion=True),
        asset('m2', motion=True),
        asset('m3', motion=True),
        asset('p'),
    ]
    served = {'id-m1': {'media': 'live'}, 'id-m2': {'media': 'photo'}}
    assert android_rows.motion_not_motion(assets, served) == (2, 3)


def test_an_edit_is_stacked_only_when_it_shares_a_stack_with_its_original() -> None:
    assets = [
        asset('o1'),
        asset('e1', edited_of='o1'),
        asset('o2'),
        asset('e2', edited_of='o2'),
        asset('o3'),
        asset('e3', edited_of='o3'),
    ]
    served: dict[str, dict[str, Any]] = {
        'id-o1': {'stack_id': 's1'}, 'id-e1': {'stack_id': 's1'},
        'id-o2': {'stack_id': 's2'}, 'id-e2': {'stack_id': 's9'},
        'id-o3': {'stack_id': None}, 'id-e3': {'stack_id': None},
    }  # fmt: skip
    assert android_rows.edited_not_stacked(assets, served) == (2, 3)


def test_both_background_jobs_must_have_run_and_the_run_must_have_been_hard_enough() -> None:
    assert android_rows.jobs_missing({'periodic_runs': 2, 'user_initiated_runs': 1}) == (0, 2)
    assert android_rows.jobs_missing({'periodic_runs': 2, 'user_initiated_runs': 0}) == (1, 2)
    assert android_rows.jobs_missing({}) == (2, 2)
    assert android_rows.survived_short({'kills': 3, 'upload_paused_seconds': 60}) == (0, 2)
    assert android_rows.survived_short({'kills': 2, 'upload_paused_seconds': 10}) == (2, 2)


class AndroidLibrary(FakeLibrary):
    """The iOS stand-in plus a ``photo.v2`` feed carrying the media kind and the stack of each photo."""

    def __init__(self, stack_wrong: bool = False) -> None:
        super().__init__(n_photos=4)
        self.stack_wrong = stack_wrong

    def stream(self, body: dict[str, Any]) -> httpx.Response:
        if body['kinds'] != ['photo.v2']:
            return super().stream(body)
        rows: dict[str, dict[str, Any]] = {
            'img000': {'media': 'live', 'stack_id': None},
            'img001': {'media': 'photo', 'stack_id': 's1'},
            'img002': {'media': 'photo', 'stack_id': 's2' if self.stack_wrong else 's1'},
        }
        lines = [{'type': 'photo.v2', 'data': {'image_id': i, **r}} for i, r in rows.items()]
        lines.append({'type': 'sync.complete.v1', 'data': {}})
        return httpx.Response(200, content=''.join(json.dumps(x) + '\n' for x in lines))


def write_android_assets(tmp_path: Path, **run: Any) -> Path:
    path = tmp_path / 'assets.json'
    assets = [
        asset('a0', image_id='img000', motion=True),
        asset('a1', image_id='img001'),
        asset('a2', image_id='img002', edited_of='a1'),
    ]
    facts = {
        'kills': 3,
        'upload_paused_seconds': 60,
        'second_run_bytes': 0,
        'periodic_runs': 2,
        'user_initiated_runs': 1,
        'media_access': 'selected',
    } | run
    path.write_text(json.dumps({'assets': assets, 'run': facts}))
    return path


def android_kit(
    server: AndroidLibrary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **run: Any
) -> kit_mod.Kit:
    monkeypatch.setattr(
        android_rows,
        'row_compare',
        lambda kit, bars: [
            {'bar': 'compare_originals_not_kept', 'verdict': 'pass'},
            {'bar': 'compare_members_wrong', 'verdict': 'too_few'},
        ],
    )
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    options = {'assets': str(write_android_assets(tmp_path, **run)), 'device': 'dev'}
    return kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, options, timeout=5)


def test_the_android_compare_passes_a_good_run_and_records_the_permission_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit = android_kit(AndroidLibrary(), tmp_path, monkeypatch)
    out = android_rows.row_compare_android(kit, relaxed('compare'))
    verdicts = by_bar(out)
    assert verdicts['compare_android_motion_not_live'] == 'pass'
    assert verdicts['compare_android_edits_not_stacked'] == 'pass'
    assert verdicts['compare_android_jobs_not_run'] == 'pass'
    assert verdicts['compare_android_run_too_gentle'] == 'pass'
    assert verdicts['compare_android_second_run_bytes'] == 'pass'
    assert verdicts['compare_members_wrong'] == 'recorded'
    assert next(v for v in out if v['bar'] == 'compare_android_media_access')['measured'] == {
        'media_access': 'selected'
    }


@pytest.mark.parametrize(
    ('bug', 'run', 'bar'),
    [
        (True, {}, 'compare_android_edits_not_stacked'),
        (False, {'periodic_runs': 0}, 'compare_android_jobs_not_run'),
        (False, {'kills': 1}, 'compare_android_run_too_gentle'),
        (False, {'second_run_bytes': 1_000_000}, 'compare_android_second_run_bytes'),
    ],
)
def test_the_android_compare_fails_each_planted_bad_run_on_its_own_bar(
    bug: bool, run: dict[str, Any], bar: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit = android_kit(AndroidLibrary(stack_wrong=bug), tmp_path, monkeypatch, **run)
    assert by_bar(android_rows.row_compare_android(kit, relaxed('compare')))[bar] == 'fail'


def test_the_android_compare_waits_for_the_asset_list_and_the_cli_takes_the_platform(
    tmp_path: Path,
) -> None:
    http = api.PhoneHttp(
        'http://t', 'p', transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {}, timeout=5)
    assert by_bar(android_rows.row_compare_android(kit, relaxed('compare'))) == {
        'compare_originals_not_kept': 'not_measured'
    }
    args = phone_eval.build_parser().parse_args(['--row', 'compare', '--platform', 'android'])
    assert args.platform == 'android'
    assert phone_eval.build_parser().parse_args(['--row', 'compare']).platform == 'ios'
    assert phone_eval.compare_row.__name__ == 'compare_row'


_REAL_CLIENT = httpx.Client


def _redirecting(monkeypatch: pytest.MonkeyPatch, answers: dict[str, httpx.Response]) -> list[str]:
    """``download`` over a transport that answers by path; the paths it was asked for come back."""
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return answers[request.url.path]

    monkeypatch.setattr(
        hdr_set.httpx,
        'Client',
        lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(handler), **kw),
    )
    return asked


def test_a_sample_download_follows_a_redirect_by_hand_and_never_loops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client follows none itself (a redirect is never turned on in the tree); the loop is bounded."""
    asked = _redirecting(
        monkeypatch,
        {
            '/a': httpx.Response(302, headers={'Location': 'https://h.test/b'}),
            '/b': httpx.Response(200, content=b'bytes'),
        },
    )
    assert hdr_set.download('https://h.test/a') == b'bytes'
    assert asked == ['/a', '/b']
    asked = _redirecting(
        monkeypatch, {'/loop': httpx.Response(302, headers={'Location': 'https://h.test/loop'})}
    )
    with pytest.raises(hdr_set.SampleError, match='redirected more than'):
        hdr_set.download('https://h.test/loop')
    assert len(asked) == hdr_set.MAX_REDIRECTS + 1


def test_a_sample_download_backs_off_on_a_429_by_its_retry_after_and_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = iter(
        [
            httpx.Response(429, headers={'Retry-After': '17'}),
            httpx.Response(429),
            httpx.Response(200, content=b'bytes'),
        ]
    )
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return next(replies)

    monkeypatch.setattr(
        hdr_set.httpx,
        'Client',
        lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(handler), **kw),
    )
    waits: list[float] = []
    assert hdr_set.download('https://h.test/a', sleep=waits.append) == b'bytes'
    assert waits == [17.0, hdr_set.BACKOFF_FIRST_SECONDS * 2]
    assert len(asked) == 3


def test_a_sample_download_that_stays_busy_gives_up_with_the_429_after_its_tries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _redirecting(monkeypatch, {'/a': httpx.Response(429, headers={'Retry-After': '99999'})})
    waits: list[float] = []
    with pytest.raises(httpx.HTTPStatusError, match='429'):
        hdr_set.download('https://h.test/a', sleep=waits.append)
    assert len(waits) == hdr_set.FETCH_TRIES - 1
    assert max(waits) == hdr_set.BACKOFF_MAX_SECONDS


def test_the_owner_session_follows_each_step_up_and_reads_the_library_without_a_device_key() -> (
    None
):
    """Step-up issues a new session token and kills the old one: a later admin call that still sent the old one
    answered 401 (ch17 shared row on w20). The owner's own session also reads the timeline (no key needed)."""
    live: dict[str, Any] = {'token': 'tok0', 'n': 0}
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        cookie = request.headers.get('cookie', '')
        if path.endswith('/auth/login'):
            return httpx.Response(
                200, json={}, headers={'set-cookie': '__Host-op_session=tok0; Secure'}
            )
        if cookie != f'__Host-op_session={live["token"]}':
            return httpx.Response(401)
        if path.endswith('/auth/reauth'):
            live['n'] += 1
            live['token'] = f'tok{live["n"]}'
            return httpx.Response(
                204, headers={'set-cookie': f'__Host-op_session={live["token"]}; Secure'}
            )
        seen.append(path)
        if path.endswith('/timeline/buckets'):
            return httpx.Response(200, json={'buckets': [{'key': 'b1'}], 'undated_count': 0})
        if path.endswith('/timeline/photos'):
            return httpx.Response(
                200, json={'photos': [{'image_id': f'i{n:02d}'} for n in range(20)]}
            )
        return httpx.Response(204)

    owner = shared_rows.Person(
        shared_rows.Browser('http://t', 'https://x', 'o@example.test', 'pw', httpx.MockTransport(handler)),
        'o@example.test', 'pw', 'u', 'lib',
    )  # fmt: skip
    owner.step_up()
    owner.step_up()
    assert owner.front('POST', '/curation/admin/users', json={}).status_code == 204
    plan = shared_rows.choose_photos(owner)
    assert len(plan['plain']) == shared_rows.PLAIN
    assert any(path.endswith('/library/timeline/buckets') for path in seen)


# ------------------------------------------------------------------ shared row: two defects of the 6 Dec run


def _second_person(handler: Any) -> shared_rows.Person:
    transport = httpx.MockTransport(handler)
    return shared_rows.Person(
        shared_rows.Browser('http://t', 'https://x', 's@example.test', 'pw', transport),
        's@example.test', 'pw', 'u', 'lib2',
    )  # fmt: skip


def test_the_second_persons_device_key_is_asked_for_with_the_allowed_origin() -> None:
    """The token route is under chapter 13's CSRF rule: without the Origin header it answers 403 and the row
    stopped with "the second person got no device key"."""
    origins: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith('/devices/connect'):
            return httpx.Response(
                200, json={'redirect': 'x://connect?code=c&state=' + _state(request)}
            )
        if path.endswith('/device/token'):
            origins.append(request.headers.get('origin'))
            if request.headers.get('origin') != 'https://x':
                return httpx.Response(403, json={'detail': 'csrf'})
            return httpx.Response(200, json={'secret': 'op_k', 'key': {'key_id': 'k1'}})
        if path.endswith('/phone/devices'):
            return httpx.Response(200, json={})
        return httpx.Response(204, headers={'set-cookie': '__Host-op_session=s; Path=/'})

    def _state(request: httpx.Request) -> str:
        return json.loads(request.content)['state']

    person = _second_person(handler)
    http, _ = shared_rows.phone_of(person, 'http://t', httpx.MockTransport(handler))
    http.close()
    assert origins == ['https://x']


def test_the_limited_key_is_limited_by_the_id_the_key_page_names_for_the_library() -> None:
    """The project list carries no wire id, so a key made with ``project_id: null`` was not limited at all and was
    served a shared picture (a false red). The key page names each library by its id."""
    made: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == 'GET' and path.endswith('/account/api_keys'):
            return httpx.Response(
                200, json={'keys': [], 'library_options': [{'label': 'lib2', 'value': 'uuid-2'}]}
            )
        if request.method == 'POST' and path.endswith('/account/api_keys'):
            made.append(json.loads(request.content)['project_id'])
            return httpx.Response(201, json={'secret': 'op_limited'})
        if '/phone/shared/' in path:
            return httpx.Response(404 if made == ['uuid-2'] else 200)
        return httpx.Response(204, headers={'set-cookie': '__Host-op_session=s; Path=/'})

    person = _second_person(handler)
    accepted = shared_rows.limited_key_accepted(
        person, 'http://t', 'sid', 'img', httpx.MockTransport(handler)
    )
    assert made == ['uuid-2']
    assert accepted == 0

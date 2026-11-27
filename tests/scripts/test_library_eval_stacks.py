"""The stacks gate tool: subset folder, family mapping, recall and mixed groups against a fake API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.bench import library_eval_stacks as ls


def _manifest(tmp: Path, families: int = 3) -> Path:
    src = tmp / 'src'
    src.mkdir()
    originals, copies = [], []
    for f in range(families):
        (src / f'o{f}.jpg').write_bytes(b'o%d' % f)
        originals.append({'source': 'coco', 'path': str(src / f'o{f}.jpg'), 'sha256': 'x'})
        for t in ('T-q60', 'T-half'):
            p = src / f'{f:05d}__{t}.jpg'
            p.write_bytes(b'%d%s' % (f, t.encode()))
            copies.append({'family': f, 'transform': t, 'path': str(p), 'sha256': 'y', 'bytes': 3})
    path = tmp / 'm.json'
    path.write_text(json.dumps({'originals': originals, 'copies': copies, 'transforms': []}))
    return path


class FakeApi:
    """Ingest answers an id per file; stacks come from ``groups`` (lists of file names)."""

    def __init__(
        self,
        groups: list[list[str]],
        *,
        space: str = 'mobileclip2_s2_v2',
        same_bytes: dict[str, str] | None = None,
        status: str = 'current',
        cut: float = 0.965,
    ) -> None:
        self.groups = groups
        self.space = space
        self.same_bytes = (
            same_bytes or {}
        )  # file name -> the name whose id it shares (one content, one id)
        self.status = status
        self.cut = cut
        self.ids: dict[str, str] = {}
        self.posts: list[str] = []

    def _id(self, name: str) -> str:
        return f'id-{self.same_bytes.get(name, name)}'

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.posts.append(path)
        if path == '/ingest/image':
            name = Path(body['path']).name
            self.ids[name] = self._id(name)
            return {'status': 'success', 'image_id': self.ids[name]}
        assert path == '/near_duplicates/runs'
        return {'job_id': 'j1', 'kind': 'x'}

    def get(self, path: str, **params: Any) -> Any:
        if path == '/jobs/j1':
            return {'status': 'completed'}
        if path == '/near_duplicates/status':
            run = {
                'id': 'r1', 'status': self.status, 'space': self.space, 'dedup_groups': len(self.groups),
                'params': {'dedup_cosine': self.cut}, 'members_scored': len(set(self.ids.values())),
            }  # fmt: skip
            return {
                'levels': [
                    {'level': 'item', 'current_run': None},
                    {'level': 'image', 'current_run': run},
                ]
            }
        if path == '/library/stacks':
            if params.get('cursor'):
                return {'stacks': [self._summary(1)], 'next_cursor': None}
            return {'stacks': [self._summary(0)], 'next_cursor': 'c2'}
        idx = int(path.rsplit('/', 1)[1][1:])
        return {'members': [{'image_id': self._id(n)} for n in self.groups[idx]]}

    def _summary(self, i: int) -> dict[str, Any]:
        return {'group_id': f'g{i}', 'size': len(self.groups[i])}


def test_prepare_takes_first_families_and_names_files(tmp_path: Path) -> None:
    photos = ls.prepare(_manifest(tmp_path), tmp_path / 'work', 2, 'copy')
    names = sorted(p['file'] for p in photos)
    assert names == [
        '00000__T-half.jpg', '00000__T-q60.jpg', '00000__orig.jpg',
        '00001__T-half.jpg', '00001__T-q60.jpg', '00001__orig.jpg',
    ]  # fmt: skip
    assert (tmp_path / 'work' / 'photos' / '00001__orig.jpg').read_bytes() == b'o1'
    assert {p['family'] for p in photos} == {0, 1}


def test_score_recall_and_mixed() -> None:
    photos = [
        {'file': '00000__orig.jpg', 'image_id': 'a', 'family': 0, 'transform': 'orig'},
        {'file': '00000__T-q60.jpg', 'image_id': 'b', 'family': 0, 'transform': 'T-q60'},
        {'file': '00001__orig.jpg', 'image_id': 'c', 'family': 1, 'transform': 'orig'},
        {'file': '00001__T-q60.jpg', 'image_id': 'd', 'family': 1, 'transform': 'T-q60'},
        {'file': '00002__orig.jpg', 'image_id': 'e', 'family': 2, 'transform': 'orig'},
        {'file': '00002__T-q60.jpg', 'image_id': 'f', 'family': 2, 'transform': 'T-q60'},
    ]
    stacks = [['a', 'b'], ['c', 'e']]  # family 1 and 2 mixed; d and f not with their original
    rep = ls.score(photos, stacks)
    assert rep['mixed_groups'] == {'k': 1, 'n': 2}
    q60 = rep['per_transform']['T-q60']
    assert (q60['k'], q60['n']) == (1, 3)
    assert 0 < q60['low95'] < q60['rate'] < q60['high95'] < 1


@pytest.mark.parametrize(
    ('rate_k', 'n', 'expected'),
    [(95, 100, True), (80, 100, False), (0, 0, False)],
)
def test_recall_verdict_uses_bar_minus_wilson_margin(rate_k: int, n: int, expected: bool) -> None:
    assert ls.recall_passes(rate_k, n, 0.90) is expected


def test_main_passes_when_all_copies_stack(tmp_path: Path) -> None:
    groups = [[f'{f:05d}__{t}.jpg' for t in ('orig', 'T-q60', 'T-half')] for f in (0, 1)]
    api = FakeApi(groups)
    argv = ['--project', 'p', '--manifest', str(_manifest(tmp_path)), '--work', str(tmp_path / 'w'),
            '--families', '2', '--out', str(tmp_path / 'r.json')]  # fmt: skip
    assert ls.main(argv, api=api) == 0
    assert '/near_duplicates/runs' in api.posts
    assert json.loads((tmp_path / 'r.json').read_text())['verdict'] == 'pass'


def test_main_fails_on_mixed_group(tmp_path: Path) -> None:
    groups = [
        ['00000__orig.jpg', '00000__T-q60.jpg', '00001__orig.jpg'],
        ['00001__T-q60.jpg', '00001__T-half.jpg'],
    ]
    argv = ['--project', 'p', '--manifest', str(_manifest(tmp_path)), '--work', str(tmp_path / 'w'),
            '--families', '2']  # fmt: skip
    assert ls.main(argv, api=FakeApi(groups)) == 1


def _photos(ids: dict[str, str], families: int = 2) -> list[dict[str, Any]]:
    """Rows of ``orig``, ``T-q60`` and ``CB-q60`` per family; ``ids`` maps a transform to its image id suffix."""
    return [
        {'file': f'{f:05d}__{t}.jpg', 'image_id': f'{ids[t]}{f}', 'family': f, 'transform': t}
        for f in range(families)
        for t in ids
    ]


def test_score_counts_byte_identical_copies_under_both_labels() -> None:
    photos = _photos(
        {'orig': 'o', 'T-q60': 'q', 'CB-q60': 'q'}
    )  # T-q60 and CB-q60 share an image_id
    stacks = [['o0', 'q0'], ['o1', 'q1']]
    per = ls.score(photos, stacks)['per_transform']
    assert (per['T-q60']['n'], per['CB-q60']['n']) == (2, 2)
    assert per['T-q60']['k'] == per['CB-q60']['k'] == 2


def test_main_with_shared_content_ids(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    doc = json.loads(manifest.read_text())
    for c in doc['copies']:
        c['transform'] = {'T-half': 'CB-q60'}.get(c['transform'], c['transform'])
    manifest.write_text(json.dumps(doc))
    names = ('orig', 'T-q60', 'CB-q60')
    groups = [[f'{f:05d}__{t}.jpg' for t in names] for f in (0, 1)]
    shared = {f'{f:05d}__CB-q60.jpg': f'{f:05d}__T-q60.jpg' for f in (0, 1)}
    out = tmp_path / 'r.json'
    argv = ['--project', 'p', '--manifest', str(manifest), '--work', str(tmp_path / 'w'),
            '--families', '2', '--out', str(out)]  # fmt: skip
    assert ls.main(argv, api=FakeApi(groups, same_bytes=shared)) == 0
    report = json.loads(out.read_text())
    assert report['verdict'] == 'pass'
    assert report['per_transform']['T-q60']['n'] == 2
    assert report['bars'][0]['n'] == 2


def test_mixed_bar_not_forced_too_few_by_empty_q60() -> None:
    report = {'per_transform': {}, 'mixed_groups': {'k': 0, 'n': 447}}
    q60, mixed = ls.judged(report, 'mobileclip2_s2_v2', 0.965)
    assert q60['verdict'] == 'too_few'
    assert mixed['verdict'] == 'pass'
    only_q60 = {'per_transform': {'T-q60': {'k': 300, 'n': 300}}, 'mixed_groups': {'k': 0, 'n': 0}}
    q60, mixed = ls.judged(only_q60, 'mobileclip2_s2_v2', 0.965)
    assert (q60['verdict'], mixed['verdict']) == ('pass', 'too_few')


def _run_main(tmp_path: Path, api: FakeApi, out: Path) -> int:
    groups = api.groups
    assert groups
    argv = ['--project', 'p', '--manifest', str(_manifest(tmp_path)), '--work', str(tmp_path / 'w'),
            '--families', '2', '--out', str(out)]  # fmt: skip
    return ls.main(argv, api=api)


def test_bar_follows_run_space(tmp_path: Path) -> None:
    none_stacked = [[f'{f:05d}__{t}.jpg'] for f in (0, 1) for t in ('orig', 'T-q60', 'T-half')]
    out = tmp_path / 'pe.json'
    assert (
        _run_main(tmp_path, FakeApi(none_stacked, space='pe_core_l14_336_v1', cut=0.98), out) == 0
    )
    pe = json.loads(out.read_text())
    assert pe['verdict'] == 'info'
    assert pe['run']['space'] == 'pe_core_l14_336_v1'
    assert pe['run']['dedup_cosine'] == 0.98
    assert pe['bars'][0]['verdict'] == 'info'
    assert pe['bars'][1]['verdict'] == 'pass'  # singletons: no stack holds two families

    mc_dir = tmp_path / 'mc'
    mc_dir.mkdir()
    out = mc_dir / 'mc.json'
    assert _run_main(mc_dir, FakeApi(none_stacked, space='mobileclip2_s2_v2', cut=0.98), out) == 0
    assert json.loads(out.read_text())['bars'][0]['verdict'] == 'info'


def test_main_refuses_a_run_that_is_not_current_or_of_an_unknown_space(tmp_path: Path) -> None:
    groups = [[f'{f:05d}__{t}.jpg' for t in ('orig', 'T-q60', 'T-half')] for f in (0, 1)]
    assert _run_main(tmp_path, FakeApi(groups, status='building'), tmp_path / 'a.json') == 3
    other = tmp_path / 'other'
    other.mkdir()
    assert _run_main(other, FakeApi(groups, space='siglip_v1'), other / 'a.json') == 3


def _bar_at_confirmed_cut(tmp_path: Path, space: str, cut: float) -> None:
    stacked = [[f'{f:05d}__{t}.jpg' for t in ('orig', 'T-q60', 'T-half')] for f in (0, 1)]
    out = tmp_path / 'pass.json'
    assert _run_main(tmp_path, FakeApi(stacked, space=space, cut=cut), out) == 0
    report = json.loads(out.read_text())
    assert report['verdict'] == 'pass'
    assert report['bars'][0]['bar'] == 'T-q60_recall_at_least_0.9_minus_wilson_margin'

    alone = [[f'{f:05d}__{t}.jpg'] for f in (0, 1) for t in ('orig', 'T-q60', 'T-half')]
    other = tmp_path / 'other'
    other.mkdir()
    api = FakeApi(alone, space=space, cut=cut)
    assert _run_main(other, api, other / 'fail.json') == 1


def test_pe_at_the_registered_cut_has_the_q60_bar(tmp_path: Path) -> None:
    _bar_at_confirmed_cut(tmp_path, 'pe_core_l14_336_v1', 0.92)


def test_mobileclip_at_the_registered_cut_has_the_q60_bar(tmp_path: Path) -> None:
    _bar_at_confirmed_cut(tmp_path, 'mobileclip2_s2_v2', 0.965)

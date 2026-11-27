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

    def __init__(self, groups: list[list[str]]) -> None:
        self.groups = groups
        self.ids: dict[str, str] = {}
        self.posts: list[str] = []

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.posts.append(path)
        if path == '/ingest/image':
            name = Path(body['path']).name
            self.ids[name] = f'id-{name}'
            return {'status': 'success', 'image_id': self.ids[name]}
        assert path == '/near_duplicates/runs'
        return {'job_id': 'j1', 'kind': 'x'}

    def get(self, path: str, **params: Any) -> Any:
        if path == '/jobs/j1':
            return {'status': 'completed'}
        if path == '/library/stacks':
            if params.get('cursor'):
                return {'stacks': [self._summary(1)], 'next_cursor': None}
            return {'stacks': [self._summary(0)], 'next_cursor': 'c2'}
        idx = int(path.rsplit('/', 1)[1][1:])
        return {'members': [{'image_id': f'id-{n}'} for n in self.groups[idx]]}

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
    [(80, 100, True), (50, 100, False), (0, 0, False)],
)
def test_recall_verdict_uses_bar_minus_wilson_margin(rate_k: int, n: int, expected: bool) -> None:
    assert ls.recall_passes(rate_k, n, 0.81) is expected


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

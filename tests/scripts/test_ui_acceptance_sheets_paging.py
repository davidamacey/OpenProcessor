"""The contact sheets of the UI acceptance run: every member is shown, readable, and judged once.

The helpers are plain Pillow and standard library code beside the browser tests, loaded by path.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from PIL import Image


LIVE = Path(__file__).resolve().parents[2] / 'frontend' / 'e2e' / 'live'
# `ui_acceptance_api` imports its siblings as the browser tier does, from `frontend/e2e`.
sys.path.append(str(LIVE.parent))


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, LIVE / f'{name}.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sheets = _load('ui_acceptance_sheets')
api = _load('ui_acceptance_api')


def _png(size: tuple[int, int]) -> bytes:
    """One-pixel stripes, which any resize blurs into other colours."""
    img = Image.new('RGB', size, (255, 0, 0))
    for x in range(0, size[0], 2):
        img.paste((0, 0, 255), (x, 0, x + 1, size[1]))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def _crops(n: int, size: tuple[int, int] = (512, 384)) -> list[tuple[str, bytes]]:
    data = _png(size)
    return [(f'crop-{i}', data) for i in range(1, n + 1)]


@pytest.mark.parametrize(
    ('n', 'sizes'), [(1, [1]), (4, [4]), (5, [2, 3]), (9, [3, 3, 3]), (34, [3, 4, 4, 4])]
)
def test_every_member_is_on_exactly_one_sheet_in_order(n: int, sizes: list[int]) -> None:
    built = sheets.build_sheets('c01-ab', _crops(n), {'cluster_uid': 'u'})

    shown = [[c['crop_id'] for c in s.manifest['cells']] for s in built]
    assert [i for page in shown for i in page] == [f'crop-{i}' for i in range(1, n + 1)]
    assert [len(page) for page in shown][: len(sizes)] == sizes
    assert len({s.sheet_id for s in built}) == len(built) == math.ceil(n / 4)
    assert all(s.manifest['cluster_uid'] == 'u' for s in built)
    assert ('of one cluster' in built[0].prompt) == (len(built) > 1)


@pytest.mark.parametrize('size', [(512, 512), (512, 300), (256, 90), (301, 400)])
def test_a_crop_is_drawn_pixel_for_pixel_and_the_judge_never_gets_a_resized_sheet(
    size: tuple[int, int],
) -> None:
    [sheet] = sheets.build_sheets('c01-ab', _crops(4, size))

    img = Image.open(io.BytesIO(sheet.png)).convert('RGB')
    # the last cell, so its place counts too; the crop sits in the middle, under the label strip
    left = 512 + (512 - size[0]) // 2
    top = (24 + 512) + 24 + (512 - size[1]) // 2
    cell = img.crop((left, top, left + size[0], top + size[1]))
    assert cell.tobytes() == Image.open(io.BytesIO(_png(size))).convert('RGB').tobytes()
    assert max(img.size) <= sheets.JUDGE_MAX_EDGE_PX
    tokens = math.prod(math.ceil(side / sheets.JUDGE_PATCH_PX) for side in img.size)
    assert tokens <= sheets.JUDGE_MAX_TOKENS


@pytest.mark.parametrize('size', [(255, 100), (513, 100)])
def test_a_crop_outside_the_readable_range_is_refused_not_resized(size: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match='crop-1: the long side'):
        sheets.build_sheets('c01-ab', _crops(1, size))


def _verdict(name: str, outliers: tuple[str, ...] = (), split: bool = False) -> Any:
    return sheets.Verdict(name, sheets.class_slug(name), outliers, split)


def test_sheets_that_agree_are_one_verdict_with_the_outliers_of_all() -> None:
    out = sheets.combine_verdicts(
        [(_verdict('Bus', ('b',)), ['a', 'b', 'c']), (_verdict('bus', ('e',)), ['d', 'e'])]
    )

    assert out == _verdict('Bus', ('b', 'e'))


def test_a_sheet_that_names_another_class_makes_all_its_crops_outliers_and_the_cluster_split() -> (
    None
):
    out = sheets.combine_verdicts(
        [(_verdict('car', ('b',)), ['a', 'b']), (_verdict('bus', ('e',)), ['c', 'd', 'e'])]
    )

    assert out == _verdict('bus', ('a', 'b', 'e'), split=True)


def test_the_class_is_chosen_by_crops_that_show_it_not_by_sheets_and_a_tie_is_the_first_sheets() -> (
    None
):
    many = (_verdict('bus'), ['a', 'b', 'c', 'd'])
    few = [(_verdict('car', ('f', 'g')), ['e', 'f', 'g']), (_verdict('car'), ['h'])]
    assert sheets.combine_verdicts([*few, many]).class_slug == 'bus'
    assert sheets.combine_verdicts([(_verdict('car'), ['a']), (_verdict('bus'), ['b'])]) == (
        _verdict('car', ('b',), split=True)
    )


def test_one_split_sheet_splits_the_cluster() -> None:
    pages = [(_verdict('bus'), ['a']), (_verdict('bus', split=True), ['b'])]
    assert sheets.combine_verdicts(pages).split is True


def test_a_cluster_is_read_from_all_its_sheets_and_refused_when_only_some_are_judged(
    tmp_path: Path,
) -> None:
    built = sheets.build_sheets('c01-ab', _crops(5))
    for sheet in built:
        sheets.write_sheet(tmp_path, sheet)
    ids = [s.sheet_id for s in built]
    assert sheets.read_verdict(tmp_path, ids) is None

    (tmp_path / 'verdicts').mkdir()
    reply = {'class_name': 'bus', 'outliers': [2], 'split': False}
    (tmp_path / 'verdicts' / f'{ids[0]}.json').write_text(json.dumps(reply))
    with pytest.raises(sheets.VerdictError, match=ids[1]):
        sheets.read_verdict(tmp_path, ids)

    (tmp_path / 'verdicts' / f'{ids[1]}.json').write_text(json.dumps(reply))
    assert sheets.read_verdict(tmp_path, ids) == _verdict('bus', ('crop-2', 'crop-4'))


def test_the_members_of_a_cluster_are_read_to_the_last_page() -> None:
    pages = {
        '': {'crops': [{'crop_id': 'a'}], 'next_cursor': 'x+/='},
        '&cursor=x%2B%2F%3D': {'crops': [{'crop_id': 'b'}], 'next_cursor': None},
    }

    def get(url: str) -> Any:
        body = pages[url.removeprefix('/p/crops?cluster_uid=u&limit=500')]
        return SimpleNamespace(status=200, json=lambda: body)

    crops = api.cluster_crops(SimpleNamespace(get=get), '/p', 'u')

    assert [c['crop_id'] for c in crops] == ['a', 'b']


def test_the_promote_wait_is_the_acceptance_scripts_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """A promote builds a TensorRT engine: a shorter wait here fails a run that the release scripts pass."""
    script = LIVE.parents[2] / 'scripts' / 'release' / 'acceptance_run.sh'
    export_timeout = re.search(r'^EXPORT_TIMEOUT=(\d+)$', script.read_text(), re.MULTILINE)
    assert export_timeout is not None

    waits: list[float] = []

    def ended_at_once(what: str, once: Any, *, timeout_s: float = api.PHASE_TIMEOUT_S) -> Any:
        waits.append(timeout_s)
        return {'status': 'done', 'result': {'served_name': 'detector'}}

    monkeypatch.setattr(api, 'poll', ended_at_once)
    accepted = SimpleNamespace(status=202, json=lambda: {'promote_id': 'p1'})
    server = SimpleNamespace(post=lambda url, data: accepted)

    assert api.promote(server, '/curation/projects/p', 'job', 'detector') == 'detector'
    assert waits == [float(export_timeout.group(1))]

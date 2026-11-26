"""The exclusion evaluation: bars, the fit, the test library and the scoring against a fake API."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.bench import (
    _eval_api as ea,
    library_eval_exclusion as ev,
    library_eval_people as people,
)
from src.schemas.curation.library_curate import ExclusionRuleCreate


if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet
    from pathlib import Path


def _answer(path: Path, *, n_identities: int, per_identity: int, scale: float = 0.05) -> None:
    rng = np.random.default_rng(3)
    centres = rng.normal(size=(n_identities, 64))
    identity, emb, box = [], [], []
    for i in range(n_identities):
        for j in range(per_identity):
            identity.append(f'person_{i:03d}')
            emb.append(centres[i] + rng.normal(scale=scale, size=64))
            side = 0.02 if j == 0 else 0.2  # image 0 of a person: a 20 px face, the rest 200 px
            box.append([0.4, 0.4, 0.4 + side, 0.4 + side])
    n = len(identity)
    np.savez(
        path,
        files=np.array([f'{k}.jpg' for k in range(n)]),
        identity=np.array(identity),
        width=np.full(n, 1000, dtype=np.int32),
        height=np.full(n, 1000, dtype=np.int32),
        face_img=np.arange(n, dtype=np.int64),
        box=np.array(box, dtype=np.float32),
        landmarks=np.zeros((n, 10), dtype=np.float32),
        score=np.ones(n, dtype=np.float32),
        quality=np.ones(n, dtype=np.float32),
        emb=np.array(emb, dtype=np.float32),
    )


def test_a_lower_bar_needs_the_rate_and_the_bound() -> None:
    bar = ea.Bar('x', 0.9, 0.85, 'lower', 100, 2)
    assert ea.judge(bar, 100, 100, 2)['verdict'] == 'pass'
    assert ea.judge(bar, 90, 100, 2)['verdict'] == 'fail'  # rate passes, bound does not
    assert ea.judge(bar, 99, 99, 1)['verdict'] == 'too_few'  # identities
    assert ea.judge(bar, 98, 99, 2)['verdict'] == 'too_few'  # photos


def test_an_upper_bar_needs_the_rate_and_the_bound() -> None:
    bar = ea.Bar('x', 0.05, 0.06, 'upper', 100)
    assert ea.judge(bar, 0, 100, 0)['verdict'] == 'pass'
    assert ea.judge(bar, 5, 100, 0)['verdict'] == 'fail'  # rate at the bar, upper bound above it


def test_the_registered_bars_are_the_spec_numbers() -> None:
    assert (ev.RECALL_CLEAR_FACE.point, ev.RECALL_CLEAR_FACE.bound) == (0.99, 0.98)
    assert (ev.RECALL_CLEAR_FACE.min_photos, ev.RECALL_CLEAR_FACE.min_identities) == (500, 20)
    assert (ev.RECALL_ANY_FACE.point, ev.RECALL_ANY_FACE.bound, ev.RECALL_ANY_FACE.min_photos) == (
        0.95,
        0.935,
        1000,
    )
    assert (ev.FALSE_EXCLUSION.point, ev.FALSE_EXCLUSION.bound, ev.FALSE_EXCLUSION.min_photos) == (
        0.05,
        0.06,
        2000,
    )


def test_exit_codes() -> None:
    assert ea.exit_code([{'verdict': 'pass'}]) == 0
    assert ea.exit_code([{'verdict': 'pass'}, {'verdict': 'too_few'}]) == ea.EXIT_TOO_FEW
    assert ea.exit_code([{'verdict': 'fail'}, {'verdict': 'too_few'}]) == ea.EXIT_BARS_MISSED


def test_the_fit_reads_the_fit_half_only_and_prints_the_model(tmp_path: Path, capsys: Any) -> None:
    path = tmp_path / 'set.npz'
    _answer(path, n_identities=80, per_identity=30)
    faces = people.pool({'a': people.load_set(path)})
    result, code = ev.fit_thresholds(faces, 0, 'arcface-test')
    assert code == 0, result
    assert result['face_model'] == 'arcface-test'
    assert result['identities_fit'] == 40
    assert 0 < result['t_exclude'] <= people.REVIEW
    assert result['context_margin'] in (0.0, *ev.MARGIN_GRID)
    # a fit on the held-out half would see other identities: the halves share none
    held = people.take(faces, ~ev.ho.fit_mask(faces.identity, 0))
    assert not set(held.identity) & set(ev.fit_half(faces, 0).identity)


def test_the_fit_stops_when_no_cosine_meets_the_bar(tmp_path: Path) -> None:
    path = tmp_path / 'set.npz'
    _answer(path, n_identities=80, per_identity=30, scale=5.0)  # clusters drown in noise
    faces = people.pool({'a': people.load_set(path)})
    result, code = ev.fit_thresholds(faces, 0, 'm')
    assert code == ev.EXIT_NO_FIT
    assert 't_exclude' not in result


def test_prepare_copies_only_held_out_identities_with_capture_times(tmp_path: Path) -> None:
    images = tmp_path / 'images'
    images.mkdir()
    records: list[dict[str, Any]] = []
    for i in range(10):
        for j in range(20):
            name = f'p{i}_{j}.jpg'
            (images / name).write_bytes(b'x')
            records.append(
                {'file': name, 'identity': f'id{i}', 'face_side_px': None if j == 0 else 80.0}
            )
    written: list[tuple[str, str]] = []
    work = tmp_path / 'work'
    manifest = ev.prepare(records, images, work, 0, lambda p, t: written.append((p.name, t)))
    held = set(ev.split_identities([r['identity'] for r in records], 0)[0]) | set(
        ev.split_identities([r['identity'] for r in records], 0)[1]
    )
    fit_ids = {r['identity'] for r in records} - held
    assert fit_ids
    assert {p['identity'] for p in manifest['photos']} == held
    assert len(written) == len(manifest['photos']) == 20 * len(held)
    assert all((work / p['file']).exists() for p in manifest['photos'])
    assert (
        json.loads((work / 'manifest.json').read_text())['photos'][0]['file']
        == manifest['photos'][0]['file']
    )
    times = ev.capture_times(20, 0)
    assert (
        times[0] < times[1] < times[7] < times[8]
    )  # minutes apart, then the next event days later
    assert times[8][:10] != times[7][:10]


class FakeApi:
    """The routes the scoring calls; a photo of an excluded person answers ``excluded_by``."""

    def __init__(
        self,
        photos: list[dict[str, Any]],
        miss: AbstractSet[str] = frozenset(),
        unknown: AbstractSet[str] = frozenset(),
    ) -> None:
        self.by_id = {p['image_id']: p for p in photos}
        self.rules: list[str] = []
        self.miss, self.unknown = miss, unknown

    def get(self, path: str, **params: Any) -> Any:
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        p = self.by_id[path.rsplit('/', 1)[1]]
        people_ = [] if p['identity'] in self.unknown else [{'person_id': f'P-{p["identity"]}'}]
        hit = f'P-{p["identity"]}' in self.rules and p['image_id'] not in self.miss
        return {'people': people_, 'excluded_by': [{'rule_id': 'r'}] if hit else []}

    def post(self, path: str, body: dict[str, Any]) -> Any:
        assert path == '/library/exclusions'
        rule = ExclusionRuleCreate.model_validate(body)  # the served request model, not a guess
        assert rule.level == 'block'
        self.rules.append(body['subject']['person_id'])
        return {'rule_id': 'r', 'sweep_job_id': 'job'}


def _photos(n_ids: int = 4, per: int = 200) -> list[dict[str, Any]]:
    return [
        {
            'image_id': f'i{i}-{j}',
            'identity': f'id{i}',
            'excluded': i < n_ids // 2,
            'face_side_px': None if j < 5 else (20.0 if j < 8 else 90.0),
        }
        for i in range(n_ids)
        for j in range(per)
    ]


@pytest.fixture
def small_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ev,
        'RECALL_CLEAR_FACE',
        dataclasses.replace(ev.RECALL_CLEAR_FACE, min_photos=20, min_identities=2),
    )
    monkeypatch.setattr(
        ev, 'RECALL_ANY_FACE', dataclasses.replace(ev.RECALL_ANY_FACE, min_photos=20)
    )
    monkeypatch.setattr(
        ev, 'FALSE_EXCLUSION', dataclasses.replace(ev.FALSE_EXCLUSION, min_photos=20)
    )
    monkeypatch.setattr(ea, 'JOB_POLL_SECONDS', 0.0)


def test_scoring_counts_each_surface_and_passes_a_perfect_product(small_bars: None) -> None:
    photos = _photos()
    result, code = ev.score(FakeApi(photos), photos, 5.0)
    assert code == 0
    by = {r['bar']: r for r in result['bars']}
    assert (by['recall_face_side_40px']['k'], by['recall_face_side_40px']['n']) == (384, 384)
    assert (by['recall_any_visible_face']['k'], by['recall_any_visible_face']['n']) == (390, 390)
    assert (by['false_exclusion_other_photos']['k'], by['false_exclusion_other_photos']['n']) == (
        0,
        400,
    )
    assert result['recall_no_visible_face']['n'] == 10
    assert result['output_leak'].startswith('not measured')


def test_a_missed_photo_fails_the_recall_bar(small_bars: None) -> None:
    photos = _photos()
    result, code = ev.score(FakeApi(photos, miss={f'i0-{j}' for j in range(10, 18)}), photos, 5.0)
    assert code == ea.EXIT_BARS_MISSED
    assert {r['bar']: r['verdict'] for r in result['bars']}['recall_face_side_40px'] == 'fail'


def test_an_identity_with_no_person_refuses_before_any_rule_is_written(
    small_bars: None,
) -> None:
    photos = _photos()
    api = FakeApi(photos, unknown={'id0'})
    with pytest.raises(SystemExit) as stopped:
        ev.score(api, photos, 5.0)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.rules == []


def test_a_photo_of_a_kept_identity_that_is_excluded_is_a_false_exclusion(small_bars: None) -> None:
    photos = _photos()
    api = FakeApi(photos)
    for p in photos:
        if not p['excluded']:
            p['identity'] = 'id0'  # the product links kept photos to an excluded person
    result, _ = ev.score(api, photos, 5.0)
    by = {r['bar']: r for r in result['bars']}
    assert by['false_exclusion_other_photos']['k'] == 400
    assert by['false_exclusion_other_photos']['verdict'] == 'fail'


def test_a_sweep_that_never_finishes_stops_the_run() -> None:
    class Stuck(FakeApi):
        def get(self, path: str, **params: Any) -> Any:
            return {'status': 'running'} if path.startswith('/jobs/') else super().get(path)

    with pytest.raises(SystemExit, match='job did not finish'):
        ea.wait_job(Stuck([]), 'job', 0.01)

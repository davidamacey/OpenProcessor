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


def _junk(path: Path, *, planted: np.ndarray | None = None) -> None:
    """2,200 photos of 3 faces: random directions, the middle face of each photo a blurred 12 px crop
    (fails the gate). ``planted`` replaces the first blurred face with that direction."""
    rng = np.random.default_rng(11)
    photos, per = 2_200, 3
    emb = rng.normal(size=(photos * per, 64))
    box = np.tile([0.4, 0.4, 0.6, 0.6], (photos * per, 1))
    score = np.full(photos * per, 0.95)
    blurred = np.arange(1, photos * per, per)
    box[blurred] = [0.4, 0.4, 0.412, 0.412]
    score[blurred] = 0.4
    if planted is not None:
        emb[blurred[0]] = planted
    np.savez(
        path,
        files=np.array([f'{k}.jpg' for k in range(photos)]),
        width=np.full(photos, 1000, dtype=np.int32),
        height=np.full(photos, 1000, dtype=np.int32),
        face_img=np.repeat(np.arange(photos), per).astype(np.int64),
        box=box.astype(np.float32),
        score=score.astype(np.float32),
        emb=emb.astype(np.float32),
    )


def _fit(tmp_path: Path, *, scale: float = 0.05, planted: np.ndarray | None = None) -> Any:
    _answer(tmp_path / 'set.npz', n_identities=80, per_identity=30, scale=scale)
    _junk(tmp_path / 'junk.npz', planted=planted)
    faces = people.pool({'a': people.load_set(tmp_path / 'set.npz')})
    return ev.fit_thresholds(faces, 0, 'arcface-test', ev.fit.load_junk(tmp_path / 'junk.npz'))


def test_the_fit_reads_the_fit_half_only_and_prints_the_model(tmp_path: Path) -> None:
    result, code = _fit(tmp_path)
    assert code == 0, result
    assert result['face_model'] == 'arcface-test'
    assert result['identities_fit'] == 40
    assert result['context_margin'] == ev.CONTEXT_MARGIN
    # a fit on the held-out half would see other identities: the halves share none
    faces = people.pool({'a': people.load_set(tmp_path / 'set.npz')})
    held = people.take(faces, ~ev.ho.fit_mask(faces.identity, 0))
    assert not set(held.identity) & set(ev.fit_half(faces, 0).identity)


def test_the_fit_reproduces_its_numbers_from_fixed_inputs(tmp_path: Path) -> None:
    result, code = _fit(tmp_path)
    assert code == 0, result
    assert result['persons'] == 40
    assert result['t_exclude'] == 0.44
    assert result['t_strict'] == 0.53
    assert result['unrecognisable_junk_ceiling'] == pytest.approx(0.5300, abs=1e-3)
    floor = result['false_exclusion_at_floor']
    assert (floor['k'], floor['n']) == (130, 2800)
    recall = result['recall_at_t_exclude']
    assert (recall['k'], recall['n']) == (600, 600)
    assert result['identity_limit'] == pytest.approx(0.33)
    assert len(result['identity_centre']) == 64


def test_t_exclude_is_the_lowest_cosine_whose_floor_keeps_false_exclusion_in_bar(
    tmp_path: Path,
) -> None:
    result, _ = _fit(tmp_path)
    fit_faces = ev.fit_half(people.pool({'a': people.load_set(tmp_path / 'set.npz')}), 0)
    lib = ev.fit.library_of(fit_faces, 0, result['accept_cosine'])
    junk = ev.fit.load_junk(tmp_path / 'junk.npz')
    assert lib is not None
    scores = (ev.fit.scores_of(lib.centres, junk.emb), ev.fit.scores_of(lib.centres, lib.new_emb))
    floor = round(result['t_exclude'] - ev.CONTEXT_MARGIN, 2)
    assert ev._false_row(lib, junk, scores, floor)['verdict'] == 'pass'
    assert ev._false_row(lib, junk, scores, round(floor - 0.01, 2))['verdict'] == 'fail'


def test_an_unrecognisable_junk_face_that_looks_like_a_person_raises_t_strict(
    tmp_path: Path,
) -> None:
    clean, _ = _fit(tmp_path)
    fit_faces = ev.fit_half(people.pool({'a': people.load_set(tmp_path / 'set.npz')}), 0)
    lib = ev.fit.library_of(fit_faces, 0, people.fit_auto(fit_faces, 0)['fitted_auto_cosine'])
    assert lib is not None
    centre = lib.centres[0]
    side = np.random.default_rng(5).normal(size=centre.shape).astype(np.float32)
    side -= (side @ centre) * centre
    side /= np.linalg.norm(side)
    dirty, code = _fit(tmp_path, planted=0.6 * centre + 0.8 * side)  # cosine 0.6 to the person
    assert code == 0, dirty
    assert dirty['unrecognisable_junk_ceiling'] == pytest.approx(0.6, abs=1e-3)
    assert dirty['t_strict'] == 0.61
    assert dirty['t_exclude'] == clean['t_exclude']


def test_the_fit_stops_when_no_cosine_meets_the_bar(tmp_path: Path) -> None:
    result, code = _fit(tmp_path, scale=5.0)  # clusters drown in noise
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
        owner = None if p['identity'] in self.unknown else f'P-{p["identity"]}'
        faces = [{'box': p['main_box'], 'person_id': owner}] if p['main_box'] else []
        hit = f'P-{p["identity"]}' in self.rules and p['image_id'] not in self.miss
        return {'faces': faces, 'excluded_by': [{'rule_id': 'r'}] if hit else []}

    def post(self, path: str, body: dict[str, Any]) -> Any:
        assert path == '/library/exclusions'
        rule = ExclusionRuleCreate.model_validate(body)  # the served request model, not a guess
        assert rule.level == 'block'
        self.rules.append(body['subject']['person_id'])
        return {'rule_id': 'r', 'sweep_job_id': 'job'}


MAIN_BOX = [0.3, 0.3, 0.6, 0.6]


def _photos(n_ids: int = 4, per: int = 200) -> list[dict[str, Any]]:
    return [
        {
            'image_id': f'i{i}-{j}',
            'identity': f'id{i}',
            'excluded': i < n_ids // 2,
            'face_side_px': None if j < 5 else (20.0 if j < 8 else 90.0),
            'main_box': None if j < 5 else MAIN_BOX,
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


class FaceApi:
    """``/library/photos/{id}`` answers the served faces a scripted photo holds."""

    def __init__(self, faces: dict[str, list[dict[str, Any]]]) -> None:
        self.faces = faces

    def get(self, path: str, **params: Any) -> Any:
        return {'faces': self.faces[path.rsplit('/', 1)[1]]}


def _identity_photos(
    split: dict[str | None, int], bystanders: dict[str, int] | None = None, nobody: int = 0
) -> tuple[FaceApi, list[dict[str, Any]]]:
    """Photos of one identity: each holds its main face linked to a person (None: unassigned) and the
    ``bystanders`` persons whose faces sit elsewhere in the photo; ``nobody`` photos serve no face there."""
    faces: dict[str, list[dict[str, Any]]] = {}
    photos: list[dict[str, Any]] = []
    k = 0
    for person, n in split.items():
        for _ in range(n):
            image_id = f'img-{k}'
            k += 1
            own = {'box': MAIN_BOX, 'person_id': person}
            side = [{'box': [0.0, 0.0, 0.1, 0.1], 'person_id': who} for who in (bystanders or {})]
            faces[image_id] = [*side, own]
            photos.append({'image_id': image_id, 'main_box': MAIN_BOX})
    for _ in range(nobody):
        image_id = f'img-{k}'
        k += 1
        faces[image_id] = [{'box': [0.7, 0.7, 0.9, 0.9], 'person_id': 'elsewhere'}]
        photos.append({'image_id': image_id, 'main_box': MAIN_BOX})
    photos.append({'image_id': 'faceless', 'main_box': None})
    faces['faceless'] = []
    return FaceApi(faces), photos


def test_a_bystander_with_more_photos_than_the_split_cluster_does_not_win() -> None:
    api, photos = _identity_photos({'own': 14, 'other': 6, None: 11}, bystanders={'spouse': 1})
    person, report = ev.main_face_person(api, photos)
    assert person == 'own'
    assert report['person_votes'] == 14


def test_a_split_identity_is_scored_and_the_split_is_reported() -> None:
    api, photos = _identity_photos({'own': 14, 'other': 6, None: 11}, nobody=2)
    assert ev.main_face_person(api, photos) == (
        'own',
        {
            'person_votes': 14,
            'runner_up_votes': 6,
            'unassigned_main_faces': 11,
            'photos_without_matching_face': 2,
        },
    )


def test_an_identity_whose_main_faces_are_mostly_unassigned_still_has_its_person() -> None:
    api, photos = _identity_photos({None: 22, 'a': 6, 'b': 3, 'c': 3})
    assert ev.main_face_person(api, photos)[0] == 'a'


def test_an_identity_with_no_person_of_its_own_face_has_none() -> None:
    api, photos = _identity_photos({None: 20, 'a': 2}, bystanders={'spouse': 1})
    assert ev.main_face_person(api, photos)[0] is None


def test_a_near_tie_of_main_faces_is_no_person() -> None:
    api, photos = _identity_photos({'a': 29, 'b': 27})
    assert ev.main_face_person(api, photos)[0] is None


def test_the_result_reports_each_identity_split(small_bars: None) -> None:
    photos = _photos()
    result, _ = ev.score(FakeApi(photos), photos, 5.0)
    assert set(result['identity_persons']) == {'id0', 'id1'}
    assert result['identity_persons']['id0']['person_votes'] == 195


def test_a_manifest_written_before_main_boxes_is_refused(tmp_path: Path) -> None:
    work = tmp_path / 'work'
    work.mkdir()
    old = [{k: v for k, v in p.items() if k != 'main_box'} for p in _photos(2, 10)]
    (work / 'manifest.json').write_text(json.dumps({'photos': old}))
    with pytest.raises(SystemExit) as stopped:
        ev.main(['--project', 'x', '--work', str(work)], api=FakeApi([]))
    assert stopped.value.code == ea.EXIT_PRECONDITION


def test_records_hold_the_main_face_box_normalized(tmp_path: Path) -> None:
    path = tmp_path / 'set.npz'
    _answer(path, n_identities=2, per_identity=3)
    records = ev.photo_records(path)
    assert records[1]['main_box'] == pytest.approx([0.4, 0.4, 0.6, 0.6])


def _identity_set(path: Path, gated: dict[str, int], scale: float = 0.01) -> None:
    """One photo per face: ``gated[name]`` 200 px faces at score 1 around one centre, plus one 20 px face."""
    rng = np.random.default_rng(5)
    identity, emb, box = [], [], []
    for name, n in gated.items():
        centre = rng.normal(size=64)
        for j in range(n + 1):
            identity.append(name)
            emb.append(centre + rng.normal(scale=scale, size=64))
            side = 0.02 if j == n else 0.2
            box.append([0.4, 0.4, 0.4 + side, 0.4 + side])
    m = len(identity)
    np.savez(
        path,
        files=np.array([f'{i}.jpg' for i in range(m)]),
        identity=np.array(identity),
        width=np.full(m, 1000, dtype=np.int32),
        height=np.full(m, 1000, dtype=np.int32),
        face_img=np.arange(m, dtype=np.int64),
        box=np.array(box, dtype=np.float32),
        landmarks=np.zeros((m, 10), dtype=np.float32),
        score=np.ones(m, dtype=np.float32),
        quality=np.ones(m, dtype=np.float32),
        emb=np.array(emb, dtype=np.float32),
    )


def test_eligibility_needs_six_gated_faces_and_a_linked_group(tmp_path: Path) -> None:
    path = tmp_path / 'set.npz'
    _identity_set(path, {'many': 8, 'few': 5})
    assert ev.identity_eligibility(path) == {'few': 'too_few_gated_faces', 'many': None}


def test_eligibility_refuses_faces_that_do_not_link(tmp_path: Path) -> None:
    path = tmp_path / 'set.npz'
    _identity_set(path, {'scattered': 8}, scale=5.0)
    assert ev.identity_eligibility(path) == {'scattered': 'no_linked_group'}


def test_prepare_drops_an_identity_that_cannot_be_a_person(tmp_path: Path) -> None:
    images = tmp_path / 'images'
    images.mkdir()
    records: list[dict[str, Any]] = []
    for i in range(10):
        for j in range(8):
            name = f'p{i}_{j}.jpg'
            (images / name).write_bytes(b'x')
            records.append({'file': name, 'identity': f'id{i}', 'face_side_px': 80.0})
    held = [w for half in ev.split_identities([r['identity'] for r in records], 0) for w in half]
    weak = held[0]
    manifest = ev.prepare(
        records,
        images,
        tmp_path / 'work',
        0,
        lambda p, t: None,
        eligibility={weak: 'too_few_gated_faces'},
    )
    assert weak not in {p['identity'] for p in manifest['photos']}
    assert {p['identity'] for p in manifest['photos']} == set(held) - {weak}
    assert manifest['identities_dropped'] == {'too_few_gated_faces': 1}

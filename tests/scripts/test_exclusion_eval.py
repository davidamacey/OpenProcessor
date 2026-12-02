"""The exclusion evaluation: bars, the fit, the test library and the scoring against a fake API."""

from __future__ import annotations

import dataclasses
import json
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.bench import (
    _eval_api as ea,
    library_eval_exclusion as ev,
    library_eval_people as people,
)
from scripts.bench.exclusion_truth import Truth
from src.schemas.curation.library_curate import ExclusionRuleCreate


if TYPE_CHECKING:
    from collections.abc import Mapping, Set as AbstractSet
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
    manifest = ev.prepare(
        records, images, work, 0, lambda p, t: written.append((p.name, t)), main_boxes={}
    )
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
    times = ev.event_seconds(20, 0)
    assert (
        times[0] < times[1] < times[7] < times[8]
    )  # minutes apart, then the next event days later
    assert times[8] - times[7] > 86400


class FakeApi:
    """The routes the scoring calls; a photo of an excluded person answers ``excluded_by``.

    ``faces`` replaces the served faces of a photo (by image id) and ``cover`` adds rules that hide a photo
    (image id to the identities whose rule hides it)."""

    def __init__(
        self,
        photos: list[dict[str, Any]],
        miss: AbstractSet[str] = frozenset(),
        unknown: AbstractSet[str] = frozenset(),
        faces: dict[str, list[dict[str, Any]]] | None = None,
        cover: Mapping[str, AbstractSet[str]] | None = None,
        earlier: list[dict[str, Any]] | None = None,
    ) -> None:
        self.by_id = {p['image_id']: p for p in photos}
        self.rules: list[str] = []
        self.earlier = earlier or []  # rules of the library that an earlier run left
        self.miss, self.unknown = miss, unknown
        self.faces, self.cover = faces or {}, cover or {}

    def get(self, path: str, **params: Any) -> Any:
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        if path == '/library/exclusions':
            return {'rules': self.earlier}
        image_id = path.rsplit('/', 1)[1]
        p = self.by_id[image_id]
        owner = None if p['identity'] in self.unknown else f'P-{p["identity"]}'
        faces = self.faces.get(image_id)
        if faces is None:
            box = p['truth'].box
            faces = [{'box': list(box), 'person_id': owner}] if box else []
        box = p['truth'].box
        mine = next((f['person_id'] for f in faces if box and f['box'] == list(box)), owner)
        own = mine is not None and mine in self.rules and image_id not in self.miss
        hiding = {f'R-{mine.removeprefix("P-")}'} if own and mine else set()
        hiding |= {f'R-{who}' for who in self.cover.get(image_id, ())}
        return {'faces': faces, 'excluded_by': [{'rule_id': r} for r in sorted(hiding)]}

    def post(self, path: str, body: dict[str, Any]) -> Any:
        assert path == '/library/exclusions'
        rule = ExclusionRuleCreate.model_validate(body)  # the served request model, not a guess
        assert rule.level == 'block'
        person = body['subject']['person_id']
        self.rules.append(person)
        return {'rule': {'rule_id': f'R-{person.removeprefix("P-")}'}, 'sweep_job_id': 'job'}


MAIN_BOX = [0.3, 0.3, 0.6, 0.6]


def _truth(excluded: bool, j: int) -> Truth:
    """Per identity: 5 photos present with no face, 3 with a 20 px own face, the rest with a 90 px face."""
    if not excluded:
        return Truth('kept', excluded_present=frozenset())
    if j < 5:
        return Truth('present_no_face')
    return Truth('face', (0.3, 0.3, 0.6, 0.6), 20.0 if j < 8 else 90.0, 0.9)


def _photos(n_ids: int = 4, per: int = 200) -> list[dict[str, Any]]:
    return [
        {
            'image_id': f'i{i}-{j}',
            'file': f'i{i}-{j}.jpg',
            'identity': f'id{i}',
            'excluded': i < n_ids // 2,
            'truth': _truth(i < n_ids // 2, j),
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
    monkeypatch.setattr(
        ev,
        'FALSE_EXCLUSION_PER_RULE',
        dataclasses.replace(ev.FALSE_EXCLUSION_PER_RULE, min_photos=20),
    )
    monkeypatch.setattr(ev, 'MIN_EXCLUDED_SCORED', 1)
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


def test_an_identity_with_no_person_is_not_excluded_and_is_scored_as_a_kept_one(
    small_bars: None,
) -> None:
    photos = _photos()
    api = FakeApi(photos, unknown={'id0'})
    result, _ = ev.score(api, photos, 5.0)
    assert api.rules == ['P-id1']  # nobody could exclude id0: it has no rule
    assert set(result['identities_not_grouped']) == {'id0'}
    assert result['identities_not_grouped']['id0']['votes_per_person'] == []
    assert result['identities_scored'] == 1
    by = {r['bar']: r for r in result['bars']}
    assert by['recall_any_visible_face']['n'] == 195  # id1 only
    assert by['false_exclusion_other_photos']['n'] == 600  # id0's photos count with the kept ones
    assert result['rules_per_identity'] == {'id1': 1}


def test_too_few_identities_with_a_person_refuses_before_any_rule_names_both_counts(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(ev, 'MIN_EXCLUDED_SCORED', 2)
    photos = _photos()
    api = FakeApi(photos, unknown={'id0'})
    with pytest.raises(SystemExit) as stopped:
        ev.score(api, photos, 5.0)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.rules == []
    err = capsys.readouterr().err
    assert 'only 1 of 2' in err
    assert 'at least 2' in err


def test_a_smaller_registered_set_passes_its_own_floor_and_the_default_still_refuses() -> None:
    photos = [p for p in _photos() if p['excluded']]
    with pytest.raises(SystemExit) as stopped:
        ev.exclude_identities(FakeApi(photos), photos, 5.0, {})
    assert stopped.value.code == ea.EXIT_PRECONDITION
    ids: dict[str, list[str]] = {}
    report, not_grouped = ev.exclude_identities(
        FakeApi(photos), photos, 5.0, ids, min_scored=len({p['identity'] for p in photos})
    )
    assert not_grouped == set()
    assert set(ids) == set(report)


def _person_rule(person: str, *, level: str = 'block', enabled: bool = True) -> dict[str, Any]:
    return {
        'rule_id': f'old-{person}',
        'subject_kind': 'person',
        'subject': {'person_id': person},
        'level': level,
        'enabled': enabled,
    }


def test_a_person_with_an_enabled_block_rule_gets_no_second_rule_and_its_id_is_recorded() -> None:
    photos = [p for p in _photos() if p['excluded']]
    api = FakeApi(photos, earlier=[_person_rule('P-id0')])
    ids: dict[str, list[str]] = {}
    ev.exclude_identities(api, photos, 5.0, ids, min_scored=1)
    assert api.rules == ['P-id1']  # id0's person was ruled already; id1's was not
    assert ids == {'id0': ['old-P-id0'], 'id1': ['R-id1']}


def test_a_rule_at_another_level_or_switched_off_is_not_a_block_rule_of_the_person() -> None:
    photos = [p for p in _photos() if p['excluded']]
    earlier = [_person_rule('P-id0', level='hide'), _person_rule('P-id0', enabled=False)]
    api = FakeApi(photos, earlier=earlier)
    ids: dict[str, list[str]] = {}
    ev.exclude_identities(api, photos, 5.0, ids, min_scored=1)
    assert api.rules == ['P-id0', 'P-id1']
    assert ids == {'id0': ['R-id0'], 'id1': ['R-id1']}


def test_an_identity_that_is_two_clusters_gets_a_rule_for_each_and_recall_counts_both(
    small_bars: None,
) -> None:
    photos = _photos()
    faces = {
        p['image_id']: [{'box': list(p['truth'].box), 'person_id': f'P-id0{"ab"[j % 2]}'}]
        for j, p in enumerate(q for q in photos if q['identity'] == 'id0' and q['truth'].box)
    }
    api = FakeApi(photos, faces=faces)
    result, code = ev.score(api, photos, 5.0)
    assert sorted(api.rules) == ['P-id0a', 'P-id0b', 'P-id1']
    assert result['rules_per_identity'] == {'id0': 2, 'id1': 1}
    assert result['identity_persons']['id0']['votes_per_person'] == [98, 97]
    by = {r['bar']: r for r in result['bars']}
    assert (by['recall_any_visible_face']['k'], by['recall_any_visible_face']['n']) == (390, 390)
    assert result['false_exclusion_per_rule']['rules'] == 3
    assert code == 0


def test_a_cluster_with_fewer_than_three_own_faces_gets_no_rule(small_bars: None) -> None:
    photos = _photos()
    faces = {
        p['image_id']: [{'box': list(p['truth'].box), 'person_id': 'P-stray' if j < 2 else 'P-id0'}]
        for j, p in enumerate(q for q in photos if q['identity'] == 'id0' and q['truth'].box)
    }
    api = FakeApi(photos, faces=faces)
    ev.score(api, photos, 5.0)
    assert sorted(api.rules) == ['P-id0', 'P-id1']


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
    assert result['identity_persons']['id0']['votes_per_person'] == [195]


def test_a_manifest_written_before_main_boxes_is_refused(tmp_path: Path) -> None:
    work = tmp_path / 'work'
    work.mkdir()
    old = [{'file': f'{i}.jpg', 'identity': 'x', 'excluded': True} for i in range(3)]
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


def test_prepare_records_the_commons_path_and_the_curated_box_not_the_centre_face(
    tmp_path: Path,
) -> None:
    images = tmp_path / 'images'
    images.mkdir()
    records: list[dict[str, Any]] = []
    for i in range(10):
        for j in range(8):
            name = f'p{i}_{j}.jpg'
            (images / name).write_bytes(b'x')
            records.append(
                {
                    'file': name,
                    'identity': f'id{i}',
                    'face_side_px': 80.0,
                    'main_box': [0.4, 0.4, 0.6, 0.6],  # the face nearest the centre: a bystander's
                }
            )
    curated: dict[str, list[float] | None] = {
        r['file']: [0.1, 0.1, 0.3, 0.3] for r in records if r['identity'] != 'id3'
    }
    manifest = ev.prepare(
        records, images, tmp_path / 'work', 0, lambda p, t: None, main_boxes=curated
    )
    by_path = {p['path']: p for p in manifest['photos']}
    assert set(by_path) <= {r['file'] for r in records}
    assert all(p['file'] != p['path'] for p in manifest['photos'])
    for path, p in by_path.items():
        want = None if p['identity'] == 'id3' else [0.1, 0.1, 0.3, 0.3]
        assert p['main_box'] == want, path


def test_prepare_from_references_stamps_the_manifest_and_names_the_refused(
    tmp_path: Path,
) -> None:
    from scripts.bench import identity_references as refs

    faces = tmp_path / 'set.npz'
    names = {f'person_{i:02d}': 8 for i in range(12)}
    _identity_set(faces, names)
    images = tmp_path / 'images'
    images.mkdir()
    for k in range(len(np.load(faces)['files'])):
        (images / f'{k}.jpg').write_bytes(b'x')
    files = [str(f) for f in np.load(faces)['files']]
    who_of = [str(w) for w in np.load(faces)['identity']]
    first = {w: files[who_of.index(w)] for w in names}
    curated = tmp_path / 'refs.json'
    refs.dump(
        [
            refs.Reference(w, path, (0.4, 0.4, 0.6, 0.6), 'me', '2026-12-01')
            for w, path in first.items()
            if w != 'person_00'
        ],
        curated,
    )
    manifest, refused = ev.prepare_from_references(
        faces, images, tmp_path / 'work', 0, curated, lambda p, t: None
    )
    assert set(refused) == {'person_00'}
    stamped = json.loads((tmp_path / 'work' / 'manifest.json').read_text())
    assert stamped['references']['refused'] == refused
    assert stamped['references']['file'] == 'refs.json'
    mine = [p for p in manifest['photos'] if p['identity'] != 'person_00']
    assert mine
    boxes = [p['main_box'] for p in mine if p['main_box']]
    assert boxes
    assert {round(b[2], 2) for b in boxes} <= {
        0.6,
        0.42,
    }  # the face of each photo that looks like the reference
    assert all(p['main_box'] is None for p in manifest['photos'] if p['identity'] == 'person_00')


def test_preparing_without_the_curated_references_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stopped:
        ev.main(
            [
                '--prepare',
                '--set', f'commons={tmp_path / "set.npz"}',
                '--images', str(tmp_path),
                '--work', str(tmp_path / 'work'),
            ]
        )  # fmt: skip
    assert stopped.value.code == 2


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
        main_boxes={},
    )
    assert weak not in {p['identity'] for p in manifest['photos']}
    assert {p['identity'] for p in manifest['photos']} == set(held) - {weak}
    assert manifest['identities_dropped'] == {'too_few_gated_faces': 1}


# ------------------------------------------------------------------ the truth file


def _write_truth(path: Path, photos: list[dict[str, Any]]) -> Path:
    rows = []
    for p in photos:
        t = p['truth']
        row: dict[str, Any] = {'file': p['file'], 'status': t.status}
        if t.status == 'face':
            row.update(box=list(t.box), det_score=t.det_score)
        if t.status == 'kept':
            row['excluded_present'] = sorted(t.excluded_present or ())
        rows.append(row)
    path.write_text('\n'.join(json.dumps(r) for r in rows))
    return path


def _manifest_dir(
    tmp_path: Path, photos: list[dict[str, Any]], refused: dict[str, str] | None = None
) -> Path:
    from PIL import Image

    work = tmp_path / 'work'
    work.mkdir()
    for p in photos:
        Image.new('RGB', (400, 300)).save(work / p['file'])
    plain = [{k: v for k, v in p.items() if k not in {'truth', 'image_id'}} for p in photos]
    for p in plain:
        p['main_box'] = None
    manifest: dict[str, Any] = {'photos': plain}
    if refused is not None:
        manifest['references'] = {'file': 'refs.json', 'sha256': '0' * 64, 'refused': refused}
    (work / 'manifest.json').write_text(json.dumps(manifest))
    return work


def test_scoring_without_a_truth_file_is_refused_in_one_sentence(
    tmp_path: Path, capsys: Any
) -> None:
    photos = _photos(2, 10)
    work = _manifest_dir(tmp_path, photos, {})
    with pytest.raises(SystemExit) as stopped:
        ev.main(['--project', 'x', '--work', str(work)], api=FakeApi(photos))
    assert stopped.value.code == ea.EXIT_PRECONDITION
    err = capsys.readouterr().err
    assert '--truth' in err
    assert err.count('\n') == 1


def test_scoring_photos_with_no_truth_is_refused() -> None:
    photos = [{k: v for k, v in p.items() if k != 'truth'} for p in _photos(2, 10)]
    with pytest.raises(SystemExit) as stopped:
        ev.score(FakeApi([]), photos, 5.0)
    assert stopped.value.code == ea.EXIT_PRECONDITION


def test_a_truth_file_that_does_not_hold_is_refused_before_the_api_is_used(
    tmp_path: Path, capsys: Any
) -> None:
    photos = _photos(2, 10)
    work = _manifest_dir(tmp_path, photos, {})
    truth = _write_truth(tmp_path / 't.jsonl', photos[:-1])
    with pytest.raises(SystemExit) as stopped:
        ev.main(['--project', 'x', '--work', str(work), '--truth', str(truth)], api=FakeApi([]))
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert 'the truth file is not valid' in capsys.readouterr().err


def test_a_manifest_not_made_from_verified_references_is_refused_before_the_truth_is_read(
    tmp_path: Path, capsys: Any
) -> None:
    photos = _photos(2, 10)
    work = _manifest_dir(tmp_path, photos)  # no references stamp: its boxes are the centre faces
    truth = _write_truth(tmp_path / 't.jsonl', photos)
    with pytest.raises(SystemExit) as stopped:
        ev.main(['--project', 'x', '--work', str(work), '--truth', str(truth)], api=FakeApi(photos))
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert 'verified references' in capsys.readouterr().err


def test_an_identity_with_no_verified_reference_is_not_excluded_and_its_row_is_not_scored(
    tmp_path: Path, capsys: Any
) -> None:
    photos = _photos(4, 10)  # id0 and id1 are excluded
    work = _manifest_dir(tmp_path, photos, {'id0': 'no verified reference for id0'})
    for p in photos:
        if p['identity'] == 'id0':
            p['truth'] = Truth(
                'kept', excluded_present=frozenset()
            )  # its photos need no face judged
    truth = _write_truth(tmp_path / 't.jsonl', photos)
    with pytest.raises(SystemExit) as stopped:
        ev.main(['--project', 'x', '--work', str(work), '--truth', str(truth)], api=FakeApi(photos))
    # the truth file holds as written for a manifest whose id0 is no longer excluded: the run goes on to
    # ask for the image ids (argparse exit 2), not to refuse the truth file (precondition)
    assert stopped.value.code == 2
    assert 'image id' in capsys.readouterr().err


def test_the_scored_photos_demote_the_refused_identities_and_keep_the_rest() -> None:
    manifest: dict[str, Any] = {
        'photos': [
            {'file': 'a.jpg', 'identity': 'id0', 'excluded': True, 'main_box': None},
            {'file': 'b.jpg', 'identity': 'id1', 'excluded': True, 'main_box': [0, 0, 1, 1]},
        ],
        'references': {'file': 'r.json', 'sha256': '0' * 64, 'refused': {'id0': 'not shown: art'}},
    }
    photos, refused = ev.verified_photos(manifest)
    assert refused == {'id0': 'not shown: art'}
    assert [p['excluded'] for p in photos] == [False, True]
    assert (
        manifest['photos'][0]['excluded'] is True
    )  # the manifest on disk is never rewritten with it


def _centre_bystander_photos(sizes: list[float]) -> tuple[list[dict[str, Any]], FakeApi]:
    """One excluded identity whose photos show a bystander at the centre and its own face off to the side;
    the old tool's centre face (``main_box``) is the bystander's."""
    centre = [0.4, 0.4, 0.6, 0.6]
    own = (0.7, 0.1, 0.8, 0.3)
    photos: list[dict[str, Any]] = [
        {
            'image_id': f'a-{j}',
            'file': f'a-{j}.jpg',
            'identity': 'a',
            'excluded': True,
            'main_box': centre,
            'face_side_px': 90.0,
            'truth': Truth('face', own, side, 0.9),
        }
        for j, side in enumerate(sizes)
    ]
    faces: dict[str, list[dict[str, Any]]] = {
        p['image_id']: [
            {'box': centre, 'person_id': 'P-bystander'},
            {'box': list(own), 'person_id': 'P-a'},
        ]
        for p in photos
    }
    return photos, FakeApi(photos, faces=faces)


def test_the_person_and_the_clear_class_follow_the_identity_face_not_the_centre(
    small_bars: None,
) -> None:
    photos, api = _centre_bystander_photos([90.0] * 8 + [20.0] * 4)
    result, _ = ev.score(api, photos, 5.0)
    assert api.rules == ['P-a']
    by = {r['bar']: r for r in result['bars']}
    assert (
        by['recall_face_side_40px']['n'] == 8
    )  # the 20 px own faces are not clear, whatever the centre
    assert by['recall_any_visible_face']['n'] == 12


def test_the_clear_class_needs_the_person_gate_not_only_the_size(small_bars: None) -> None:
    photos, api = _centre_bystander_photos([90.0] * 6)
    photos[0]['truth'] = Truth(
        'face', photos[0]['truth'].box, 90.0, 0.4
    )  # sharp enough? no: det 0.4
    result, _ = ev.score(api, photos, 5.0)
    by = {r['bar']: r for r in result['bars']}
    assert (by['recall_face_side_40px']['n'], by['recall_any_visible_face']['n']) == (5, 6)


def test_a_near_tie_of_the_identity_faces_excludes_both_persons(small_bars: None) -> None:
    photos, api = _centre_bystander_photos([90.0] * 13)
    for p in photos[:6]:  # 7 faces linked to the person, 6 to another one
        api.faces[p['image_id']][1]['person_id'] = 'P-other'
    result, _ = ev.score(api, photos, 5.0)
    assert sorted(api.rules) == ['P-a', 'P-other']
    assert result['rules_per_identity'] == {'a': 2}
    by = {r['bar']: r for r in result['bars']}
    assert (by['recall_any_visible_face']['k'], by['recall_any_visible_face']['n']) == (13, 13)


def test_photos_where_the_identity_is_absent_are_left_out_and_counted(small_bars: None) -> None:
    photos = _photos()
    for p in photos[5:25]:
        p['truth'] = Truth('absent')
    result, _ = ev.score(FakeApi(photos), photos, 5.0)
    by = {r['bar']: r for r in result['bars']}
    assert by['recall_any_visible_face']['n'] == 390 - 20
    assert result['photos_identity_absent'] == 20


def _hidden_kept(photos: list[dict[str, Any]], n: int, rule: str) -> dict[str, set[str]]:
    """The first ``n`` kept photos of the last identity are also hidden by the rule of identity ``rule``."""
    kept = [p for p in photos if not p['excluded'] and p['identity'] == 'id3']
    return {p['image_id']: {rule} for p in kept[:n]}


def test_an_excluded_identity_truly_in_a_kept_photo_is_no_false_exclusion(small_bars: None) -> None:
    photos = _photos()
    cover = _hidden_kept(photos, 30, 'id0')
    for p in [q for q in photos if q['image_id'] in cover][:10]:
        p['truth'] = Truth('kept', excluded_present=frozenset({'id0'}))
    hidden_kept: list[str] = []
    result, _ = ev.score(FakeApi(photos, cover=cover), photos, 5.0, hidden_kept=hidden_kept)
    by = {r['bar']: r for r in result['bars']}
    assert by['false_exclusion_other_photos']['k'] == 20  # 30 hidden, 10 of them show id0
    assert len(hidden_kept) == 30  # the list for the labelling sheets holds every hidden kept photo


def test_a_rule_whose_identity_is_not_in_the_photo_is_false_even_when_another_excluded_one_is(
    small_bars: None,
) -> None:
    photos = _photos()
    cover = _hidden_kept(photos, 5, 'id0')
    for p in [q for q in photos if q['image_id'] in cover]:
        p['truth'] = Truth('kept', excluded_present=frozenset({'id1'}))
    result, _ = ev.score(FakeApi(photos, cover=cover), photos, 5.0)
    assert {r['bar']: r for r in result['bars']}['false_exclusion_other_photos']['k'] == 5


def test_false_exclusion_is_reported_per_rule_with_mean_and_maximum(small_bars: None) -> None:
    photos = _photos()
    cover = {
        **_hidden_kept(photos, 8, 'id0'),
        **{p['image_id']: {'id1'} for p in [q for q in photos if q['identity'] == 'id2'][:4]},
    }
    result, code = ev.score(FakeApi(photos, cover=cover), photos, 5.0)
    per = result['false_exclusion_per_rule']
    assert per['rules'] == 2
    assert per['max'] == pytest.approx(8 / 400)
    assert per['mean'] == pytest.approx((8 / 400 + 4 / 400) / 2)
    assert per['worst_identity'] == 'id0'
    by = {r['bar']: r for r in result['bars']}
    assert by['false_exclusion_per_rule_max']['k'] == 8
    assert by['false_exclusion_other_photos']['k'] == 12  # the combined bar is unchanged: 12 of 400
    assert by['false_exclusion_other_photos']['verdict'] == 'pass'
    assert by['false_exclusion_per_rule_max']['verdict'] == 'fail'  # 8 of 400 is above 1 in 100
    assert code == ea.EXIT_BARS_MISSED


def test_kept_photos_not_judged_are_counted_and_read_as_no_excluded_identity(
    small_bars: None,
) -> None:
    photos = _photos()
    for p in photos:
        if not p['excluded']:
            p['truth'] = Truth('kept')
    result, _ = ev.score(FakeApi(photos, cover=_hidden_kept(photos, 3, 'id0')), photos, 5.0)
    assert result['kept_photos_not_judged'] == 400
    assert {r['bar']: r for r in result['bars']}['false_exclusion_other_photos']['k'] == 3


def _epoch(taken: str) -> float:
    return time.mktime(time.strptime(taken, '%Y:%m:%d %H:%M:%S'))


def test_kept_photos_share_ten_minute_windows_with_excluded_photos(tmp_path: Path) -> None:
    images = tmp_path / 'images'
    images.mkdir()
    records: list[dict[str, Any]] = []
    for i in range(10):
        for j in range(20):
            name = f'p{i}_{j}.jpg'
            (images / name).write_bytes(b'x')
            records.append({'file': name, 'identity': f'id{i}', 'face_side_px': 80.0})
    written: dict[str, str] = {}
    manifest = ev.prepare(
        records,
        images,
        tmp_path / 'work',
        0,
        lambda p, t: written.__setitem__(p.name, t),
        main_boxes={},
    )
    excluded = [_epoch(written[p['file']]) for p in manifest['photos'] if p['excluded']]
    kept = [p for p in manifest['photos'] if not p['excluded']]
    assert excluded
    assert kept
    window = 600  # the context link looks this far (seconds) around the person's own photos
    for p in kept:
        t = _epoch(written[p['file']])
        assert any(abs(t - e) <= window for e in excluded), p['file']
    assert manifest['kept_photos_in_excluded_events'] == len(kept)
    assert len({written[p['file']] for p in manifest['photos']}) == len(manifest['photos'])


def test_a_kept_event_the_partner_has_no_photo_for_keeps_its_own_time() -> None:
    own = ev.event_seconds(20, 100)
    partner = ev.event_seconds(8, 0)  # one event
    moved, count = ev.shared_event_seconds(own, partner)
    assert count == 8
    assert moved[:8] == [t + ev.SHARED_EVENT_OFFSET_SECONDS for t in partner]
    assert moved[8:] == own[8:]

"""The scoring of the body link: which photos it alone added, the false-candidate bar and the setting."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from scripts.bench import _eval_api as ea, library_eval_exclusion as ev
from scripts.bench.exclusion_truth import Truth


class BodyApi:
    """The routes the body-link scoring calls, in the shapes the contract serves."""

    def __init__(self, photos: list[dict[str, Any]], candidates: dict[str, list[dict[str, Any]]]):
        self.by_id = {p['image_id']: p for p in photos}
        self.candidates = candidates  # by identity
        self.rules: dict[str, str] = {}  # rule id to identity
        self.setting = False
        self.revision = 4
        self.patched: list[dict[str, Any]] = []
        self.job_status = 'completed'

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/settings':
            return {'body_link': self.setting, 'revision': self.revision}
        if path.startswith('/jobs/'):
            return {'status': self.job_status}
        if path == '/library/exclusions':
            return {'rules': []}
        if path.endswith('/candidates'):
            who = self.rules[path.split('/')[3]]
            return {'photos': self.candidates.get(who, []), 'next_cursor': None}
        p = self.by_id[path.rsplit('/', 1)[1]]
        box = p['truth'].box
        faces = [{'box': list(box), 'person_id': f'P-{p["identity"]}'}] if box else []
        return {'people': [{'person_id': f'P-{p["identity"]}'}], 'faces': faces, 'excluded_by': []}

    def post(self, path: str, body: dict[str, Any]) -> Any:
        who = body['subject']['person_id'].removeprefix('P-')
        rule_id = f'R-{who}'
        self.rules[rule_id] = who
        return {'rule': {'rule_id': rule_id}, 'sweep_job_id': 'job'}

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        assert path == '/library/settings'
        assert body['expected_revision'] == self.revision
        self.patched.append(body)
        self.setting = body['body_link']
        self.revision += 1
        return {}


def _truth(excluded: bool, side: float | None) -> Truth:
    if not excluded:
        return Truth('kept', excluded_present=frozenset())
    if side is None:
        return Truth('present_no_face')
    return Truth('face', (0.3, 0.3, 0.6, 0.6), side, 0.9)


def _photos(faceless: int = 3) -> list[dict[str, Any]]:
    """Per identity: ``faceless`` photos with no visible face, then enough with a clear face to make a person."""
    return [
        {
            'image_id': f'{who}-{j}',
            'file': f'{who}-{j}.jpg',
            'identity': who,
            'excluded': who == 'a',
            'truth': _truth(who == 'a', side),
        }
        for who in ('a', 'b')
        for j, side in enumerate([None] * faceless + [90.0] * ev.MIN_PERSON_FACES)
    ]


def _tile(image_id: str, *kinds: str) -> dict[str, Any]:
    return {'image_id': image_id, 'evidence': [{'kind': k, 'score': 0.9} for k in kinds]}


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ea, 'JOB_POLL_SECONDS', 0.0)
    monkeypatch.setattr(ev, 'MIN_EXCLUDED_SCORED', 1)
    monkeypatch.setattr(
        ev, 'BODY_FALSE_CANDIDATES', dataclasses.replace(ev.BODY_FALSE_CANDIDATES, min_photos=3)
    )


def test_only_photos_with_body_as_their_sole_evidence_are_added() -> None:
    api = BodyApi(
        _photos(),
        {
            'a': [
                _tile('a-0', 'body'),
                _tile('a-1', 'body'),
                _tile('a-3', 'face'),
                _tile('a-4', 'face', 'body'),
            ]
        },
    )
    ev.score_body_link(api, _photos(), 5.0)
    row, recall = ev.body_added(api, _photos(), {'a': ['R-a']})
    assert (row['k'], row['n']) == (0, 2)
    assert (recall['k'], recall['n']) == (2, 3)


def test_a_photo_of_another_identity_or_of_the_library_is_a_false_candidate() -> None:
    api = BodyApi(
        _photos(),
        {'a': [_tile('a-0', 'body'), _tile('b-0', 'body'), _tile('library-photo', 'body')]},
    )
    api.rules['R-a'] = 'a'
    row, recall = ev.body_added(api, _photos(), {'a': ['R-a']})
    assert (row['k'], row['n']) == (2, 3)
    assert row['verdict'] == 'fail'
    assert recall['k'] == 1  # only the photo of the rule's own identity is gained recall


def test_the_scoring_turns_the_setting_on_for_the_sweep_and_off_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 40 clean photos: the one-sided bound of 0 false in n photos is under 1 in 10 from n = 29 on
    photos = _photos(40)
    api = BodyApi(photos, {'a': [_tile(f'a-{j}', 'body') for j in range(40)]})
    seen: list[bool] = []
    original = api.post

    def post(path: str, body: dict[str, Any]) -> Any:
        seen.append(api.setting)  # the setting the sweep of this rule will read
        return original(path, body)

    monkeypatch.setattr(api, 'post', post)
    result, _ = ev.score_body_link(api, photos, 5.0)
    assert seen == [True]
    assert api.setting is False
    assert [p['body_link'] for p in api.patched] == [True, False]
    bars = {r['bar']: r for r in result['bars']}
    assert bars['body_link_false_candidates']['verdict'] == 'pass'
    assert result['recall_added_by_body_link']['k'] == 40


def test_a_sweep_that_failed_voids_the_scoring_and_still_turns_the_setting_off() -> None:
    api = BodyApi(_photos(), {})
    api.job_status = 'failed'
    with pytest.raises(SystemExit, match='ended failed'):
        ev.score_body_link(api, _photos(), 5.0)
    assert api.setting is False

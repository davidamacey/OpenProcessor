"""The memories evaluation's exclusion rules and its scoring run: truth-based persons, rules, refusals."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image

from scripts.bench import _eval_api as ea, library_eval_memories as mem, memories_placed_truth as pt
from scripts.bench._eval_stats import wilson
from scripts.bench.exclusion_truth import Truth
from tests.scripts.identity_reference_fakes import stamped
from tests.scripts.test_memories_eval import MAIN_BOX, Library


if TYPE_CHECKING:
    from pathlib import Path


def _held_by_p9() -> dict[str, Any]:
    """Three photos of one identity whose main face is linked to person p9 (the vote the product needs)."""
    return {f'f{i}': {'faces': [{'box': MAIN_BOX, 'person_id': 'p9'}]} for i in range(3)}


def _identity_photos(n: int, who: str = 'a') -> list[dict[str, Any]]:
    return [
        {
            'image_id': f'f{i}',
            'file': f'f{i}.jpg',
            'identity': who,
            'excluded': True,
            'main_box': MAIN_BOX,
        }
        for i in range(n)
    ]


def _own_faces(photos: list[dict[str, Any]], box: list[float] = MAIN_BOX) -> dict[str, Truth]:
    """The truth of the excluded photos: the identity's own face sits at ``box`` in each."""
    return {
        p['file']: Truth('face', (box[0], box[1], box[2], box[3]), 90.0, 0.9)
        for p in photos
        if p['excluded']
    }


def _truth_jsonl(work: Path, photos: list[dict[str, Any]]) -> Path:
    """The identity truth file of the manifest ``photos`` (one line each); the size of an excluded photo is
    read from its image, so each gets a small one."""
    rows = []
    for p in photos:
        if p['excluded']:
            Image.new('RGB', (40, 40)).save(work / p['file'])
            rows.append({'file': p['file'], 'status': 'face', 'box': MAIN_BOX, 'det_score': 0.9})
        else:
            rows.append({'file': p['file'], 'status': 'kept', 'excluded_present': []})
    path = work / 'identity_truth.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in rows))
    return path


def test_exclusion_posts_the_person_wire_subject() -> None:
    api = Library({}, _held_by_p9())
    photos = _identity_photos(3)
    persons, split, ungrouped = mem.exclude(api, photos, 1.0, _own_faces(photos), minimum=1)
    assert ungrouped == set()
    assert persons == {'p9'}
    assert split['a']['votes_per_person'] == [3]
    assert api.posts == [
        (
            '/library/exclusions',
            {'subject_kind': 'person', 'subject': {'person_id': 'p9'}, 'level': 'block'},
        )
    ]


def test_a_person_that_already_has_a_block_rule_gets_no_second_one() -> None:
    api = Library({}, _held_by_p9())
    photos = _identity_photos(3)
    mem.exclude(api, photos, 1.0, _own_faces(photos), minimum=1)
    persons, _, _ = mem.exclude(
        api, photos, 1.0, _own_faces(photos), minimum=1
    )  # the same project again
    assert persons == {'p9'}  # still excluded
    assert [path for path, _ in api.posts] == ['/library/exclusions']
    assert len(api.rules) == 1


def test_a_rule_at_another_level_or_switched_off_does_not_count_as_a_block_rule() -> None:
    api = Library({}, _held_by_p9())
    person = {'subject_kind': 'person', 'subject': {'person_id': 'p9'}}
    api.rules = [
        {**person, 'rule_id': 'old0', 'level': 'hide', 'enabled': True},
        {**person, 'rule_id': 'old1', 'level': 'block', 'enabled': False},
    ]
    photos = _identity_photos(3)
    mem.exclude(api, photos, 1.0, _own_faces(photos), minimum=1)
    assert [path for path, _ in api.posts] == ['/library/exclusions']


def test_the_person_is_the_one_of_the_identitys_own_face_not_a_bystander() -> None:
    bystander = {'box': [0.0, 0.0, 0.1, 0.1], 'person_id': 'spouse'}
    details = {
        f'f{i}': {'faces': [bystander, {'box': MAIN_BOX, 'person_id': 'own'}]} for i in range(20)
    }
    photos = _identity_photos(20)
    persons, split, _ = mem.exclude(
        Library({}, details), photos, 1.0, _own_faces(photos), minimum=1
    )
    assert persons == {'own'}
    assert split['a']['votes_per_person'] == [20]


def test_a_bystander_at_the_photo_centre_does_not_decide_the_person() -> None:
    centre, own = [0.3, 0.3, 0.6, 0.6], [0.7, 0.1, 0.9, 0.3]
    faces = [{'box': centre, 'person_id': 'spouse'}, {'box': own, 'person_id': 'own'}]
    details = {f'f{i}': {'faces': faces} for i in range(5)}
    photos = [
        {**p, 'main_box': centre} for p in _identity_photos(5)
    ]  # the recorded main box is the spouse's
    persons, split, _ = mem.exclude(
        Library({}, details), photos, 1.0, _own_faces(photos, own), minimum=1
    )
    assert persons == {'own'}
    assert split['a']['votes_per_person'] == [5]


def test_a_split_identity_is_scored_and_its_split_is_reported() -> None:
    links = ['own'] * 14 + ['other'] * 6 + [None] * 11
    details = {f'f{i}': {'faces': [{'box': MAIN_BOX, 'person_id': w}]} for i, w in enumerate(links)}
    photos = _identity_photos(31)
    api = Library({}, details)
    persons, split, _ = mem.exclude(api, photos, 1.0, _own_faces(photos), minimum=1)
    assert persons == {
        'own',
        'other',
    }  # a person with 3 or more of the identity's own faces is ruled
    assert split['a'] == {
        'votes_per_person': [14, 6],
        'unassigned_main_faces': 11,
        'photos_without_matching_face': 0,
    }
    assert len(api.rules) == 2


def test_an_identity_split_over_two_persons_gets_a_rule_for_each() -> None:
    links = ['own'] * 4 + ['other'] * 3
    details = {f'f{i}': {'faces': [{'box': MAIN_BOX, 'person_id': w}]} for i, w in enumerate(links)}
    photos = _identity_photos(7)
    api = Library({}, details)
    persons, split, ungrouped = mem.exclude(api, photos, 1.0, _own_faces(photos), minimum=1)
    assert persons == {'own', 'other'}
    assert split['a']['votes_per_person'] == [4, 3]
    assert ungrouped == set()
    assert [body['subject']['person_id'] for _, body in api.posts] == ['own', 'other']


def test_an_excluded_identity_with_no_person_refuses_before_any_rule_is_written() -> None:
    api = Library({}, {'f0': {'faces': []}})
    photos = _identity_photos(1)
    with pytest.raises(SystemExit) as stopped:
        mem.exclude(api, photos, 1.0, _own_faces(photos))
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.posts == []


def _crowd(
    n: int, grouped: int, per: int = 3, leaks: tuple[str, ...] = ()
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``n`` excluded identities of ``per`` face photos; the first ``grouped`` have their main faces linked to a
    person, the others none. Photos in ``leaks`` carry a face of the person of their identity."""
    photos, details = [], {}
    for k in range(n):
        for i in range(per):
            image_id = f'x{k}_{i}'
            photos.append(
                {
                    'image_id': image_id,
                    'file': f'{image_id}.jpg',
                    'identity': f'id{k}',
                    'excluded': True,
                    'main_box': MAIN_BOX,
                    'kind': 'face',
                    'series': 0,
                }
            )
            person = f'p{k}' if k < grouped else None
            details[image_id] = {'faces': [{'box': MAIN_BOX, 'person_id': person}]}
    return photos, details


def test_identities_with_no_person_are_listed_and_the_rest_are_scored() -> None:
    photos, details = _crowd(50, 36)
    api = Library({}, details)
    persons, reports, ungrouped = mem.exclude(api, photos, 1.0, _own_faces(photos))
    assert len(persons) == 36
    assert ungrouped == {f'id{k}' for k in range(36, 50)}
    assert reports['id40']['votes_per_person'] == []
    assert len(api.posts) == 36  # a rule for each identity that has a person, none for the others


def test_fewer_than_the_minimum_scored_refuses_naming_both_counts_before_any_rule(
    capsys: pytest.CaptureFixture[str],
) -> None:
    photos, details = _crowd(50, 25)
    api = Library({}, details)
    with pytest.raises(SystemExit) as stopped:
        mem.exclude(api, photos, 1.0, _own_faces(photos))
    assert stopped.value.code == ea.EXIT_PRECONDITION
    err = capsys.readouterr().err
    assert 'only 25 of 50' in err
    assert 'at least 30' in err
    assert api.posts == []


def test_the_floor_keeps_the_leak_bound_meaningful() -> None:
    assert mem.MIN_EXCLUDED_SCORED == 30
    assert wilson(0, mem.MIN_EXCLUDED_SCORED)[1] == pytest.approx(0.1135, abs=1e-4)


def _run_crowd(tmp_path: Path, grouped: int, leak_image: str | None, *extra: str) -> int:
    """``mem.main`` over 36 identities of 3 photos, ``grouped`` of them with a person; memories place the
    photos of the identities with no person and ``leak_image`` (a photo of a scored identity whose face is
    linked to no person), if any."""
    photos, details = _crowd(36, grouped, per=4)
    if leak_image:
        details[leak_image] = {'faces': [{'box': MAIN_BOX, 'person_id': None}], 'excluded_by': []}
    for n in range(500):
        photos.append(
            {'image_id': f'o{n}', 'file': f'o{n}.jpg', 'identity': None, 'excluded': False,
             'main_box': None, 'kind': 'face', 'series': 0}
        )  # fmt: skip
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    placed = [f'o{n}' for n in range(500)] + [f'x{k}_0' for k in range(grouped, 36)]
    if leak_image:
        placed.append(leak_image)
    api = Library({'m': placed}, details)
    truth = _truth_jsonl(tmp_path, photos)
    return mem.main(
        ['--project', 'p', '--work', str(tmp_path), '--truth-jsonl', str(truth), *extra], api=api
    )


def test_a_run_with_unassigned_identities_scores_the_rest_and_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run_crowd(tmp_path, 30, None)
    printed = capsys.readouterr().out
    assert (
        code == 0
    )  # the 6 identities with no person are not excluded, so their photos are not leaks
    assert '"excluded_identities_scored": 30' in printed
    assert '"identities_not_grouped": {"id30": {"votes_per_person": []' in printed
    assert '"identity_leak_wilson_upper95_at_zero": 0.113' in printed


def _truth_file(path: Path, status: str) -> Path:
    path.write_text(json.dumps({'file': 'x3_3.jpg', 'question': 'excluded', 'status': status}))
    return path


def test_a_scoring_run_without_the_identity_truth_file_is_refused_before_the_api_is_called(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, details = _crowd(36, 30, per=4)
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    api = Library({}, details)
    with pytest.raises(SystemExit) as stopped:
        mem.main(['--project', 'p', '--work', str(tmp_path)], api=api)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert '--truth-jsonl' in capsys.readouterr().err
    assert api.posts == []


def test_a_truth_file_that_does_not_cover_the_manifest_stops_the_run_before_the_api(
    tmp_path: Path,
) -> None:
    photos, details = _crowd(36, 30, per=4)
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    truth = _truth_jsonl(tmp_path, photos[:-1])  # the last photo has no line
    api = Library({}, details)
    with pytest.raises(SystemExit) as stopped:
        mem.main(['--project', 'p', '--work', str(tmp_path), '--truth-jsonl', str(truth)], api=api)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.posts == []


def test_a_rerun_in_the_same_project_writes_no_second_rule(tmp_path: Path) -> None:
    photos, details = _crowd(36, 36, per=4)
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    truth = _truth_jsonl(tmp_path, photos)
    api = Library({'m': []}, details)
    argv = ['--project', 'p', '--work', str(tmp_path), '--truth-jsonl', str(truth), '--score-only']
    mem.main(argv, api=api)
    assert len(api.rules) == 36
    mem.main(argv, api=api)
    assert len(api.rules) == 36


def test_a_photo_of_a_scored_identity_in_a_memory_is_a_suspect_the_run_cannot_score_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_crowd(tmp_path, 30, 'x3_3') == ea.EXIT_PRECONDITION
    assert 'not measured (no verified truth for 1 suspects)' in capsys.readouterr().out
    written = json.loads((tmp_path / pt.SUSPECTS_FILE).read_text())
    assert written == [
        {'image_id': 'x3_3', 'file': 'x3_3.jpg', 'question': 'excluded', 'placements': 1}
    ]


def test_a_photo_of_a_scored_identity_in_a_memory_counts_as_a_leak_even_when_its_face_has_no_person(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    truth = _truth_file(tmp_path / 'truth.jsonl', 'face')
    assert (
        _run_crowd(tmp_path, 30, 'x3_3', '--placed-truth', str(truth)) == 0
    )  # one in 507 is a handful
    out = capsys.readouterr().out
    assert 'pass (k 1, n 507' in out
    assert 'judged suspects {"face": 1, "suspects": 1}' in out


def test_the_same_photo_judged_without_the_face_passes(tmp_path: Path) -> None:
    truth = _truth_file(tmp_path / 'truth.jsonl', 'present_no_face')
    assert _run_crowd(tmp_path, 30, 'x3_3', '--placed-truth', str(truth)) == 0


def test_an_invalid_truth_file_stops_the_run_before_it_calls_the_api(tmp_path: Path) -> None:
    truth = tmp_path / 'truth.jsonl'
    truth.write_text(json.dumps({'file': 'x3_3.jpg', 'question': 'excluded', 'status': 'maybe'}))
    with pytest.raises(SystemExit) as stopped:
        _run_crowd(tmp_path, 30, 'x3_3', '--placed-truth', str(truth))
    assert stopped.value.code == ea.EXIT_PRECONDITION


def test_scoring_alone_reads_the_memories_without_grouping_profile_or_builds(
    tmp_path: Path,
) -> None:
    truth = _truth_file(tmp_path / 'truth.jsonl', 'face')
    photos, details = _crowd(36, 30, per=4)
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    api = Library({'m': ['x3_3']}, details)
    code = mem.main(
        [
            '--project', 'p', '--work', str(tmp_path), '--score-only', '--placed-truth', str(truth),
            '--truth-jsonl', str(_truth_jsonl(tmp_path, photos)),
        ],
        api=api,
    )  # fmt: skip
    assert code == ea.EXIT_TOO_FEW  # one photo placed
    assert api.puts == []
    assert [path for path, _ in api.posts] == ['/library/exclusions'] * 30


def test_the_run_groups_the_people_first_and_refuses_when_an_excluded_one_has_no_person(
    tmp_path: Path,
) -> None:
    photos = _identity_photos(1)
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    api = Library({}, {'f0': {'faces': []}})
    truth = _truth_jsonl(tmp_path, photos)
    with pytest.raises(SystemExit) as stopped:
        mem.main(['--project', 'p', '--work', str(tmp_path), '--truth-jsonl', str(truth)], api=api)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.posts == [('/library/people/grouping/runs', {'mode': 'full'})]


def test_a_manifest_written_before_main_boxes_is_refused(tmp_path: Path) -> None:
    old = [{k: v for k, v in p.items() if k != 'main_box'} for p in _identity_photos(3)]
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(old)))
    api = Library({}, _held_by_p9())
    truth = _truth_jsonl(tmp_path, old)
    with pytest.raises(SystemExit) as stopped:
        mem.main(['--project', 'p', '--work', str(tmp_path), '--truth-jsonl', str(truth)], api=api)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert api.posts == []


def test_the_profile_is_saved_after_the_exclusions_and_before_the_builds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, details = _crowd(mem.MIN_EXCLUDED_SCORED, mem.MIN_EXCLUDED_SCORED)
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos)))
    api = Library({}, details)
    truth = _truth_jsonl(tmp_path, photos)
    argv = ['--project', 'p', '--work', str(tmp_path), '--truth-jsonl', str(truth)]
    assert mem.main(argv, api=api) == ea.EXIT_TOO_FEW
    printed = capsys.readouterr().out
    assert '"identity_persons": {"id0": {"votes_per_person": [3]' in printed
    assert [path for path, _ in api.posts] == [
        '/library/people/grouping/runs',
        *['/library/exclusions'] * mem.MIN_EXCLUDED_SCORED,
        '/library/events/rebuild',
        '/library/memories/build',
    ]
    assert [path for path, _ in api.puts] == ['/memories_profiles/default']


# ------------------------------------------------------------------ verified references


def test_a_manifest_not_made_from_verified_references_is_refused_before_any_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, details = _crowd(36, 36, per=4)
    (tmp_path / 'manifest.json').write_text(json.dumps({'photos': photos}))
    truth = _truth_jsonl(tmp_path, photos)
    api = Library({}, details)
    with pytest.raises(SystemExit) as stopped:
        mem.main(['--project', 'p', '--work', str(tmp_path), '--truth-jsonl', str(truth)], api=api)
    assert stopped.value.code == ea.EXIT_PRECONDITION
    assert 'verified references' in capsys.readouterr().err
    assert api.posts == []


def test_an_identity_with_no_verified_reference_is_not_excluded_not_scored_and_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, details = _crowd(36, 36, per=4)
    refused = {'id0': 'no verified reference for id0', 'id1': 'not shown: buildings only'}
    (tmp_path / 'manifest.json').write_text(json.dumps(stamped(photos, refused)))
    truth = _truth_jsonl(tmp_path, photos)
    api = Library({'m': [f'x5_{i}' for i in range(4)]}, details)
    argv = ['--project', 'p', '--work', str(tmp_path), '--truth-jsonl', str(truth), '--score-only']
    mem.main(argv, api=api)
    printed = capsys.readouterr().out
    assert len(api.rules) == 34
    assert '"identities_refused": {"id0": "no verified reference for id0"' in printed
    assert '"excluded_identities_scored": 34' in printed

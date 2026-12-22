"""Text-on-an-object evaluation script: registered rows, matching, scoring and the route flow on a fake API."""

from __future__ import annotations

import argparse
import json
import posixpath
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from PIL import Image
from scipy.stats import binomtest

from scripts.bench import library_eval_plate_text as ev
from scripts.research.plates import score
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path

CLASS = 'marked_class'
SAVED = (
    'example_text_eval'  # the example file's name is a read-only template, so the run saves its own
)
SHOW = {'in_app': 'show', 'shares': 'show', 'exports': 'show'}
TEXTS = {'us': ['AB12CD', 'XY99ZZ'], 'eu': ['EU4567'], 'br': ['BR1A234']}


def _dataset(root: Path) -> None:
    for r, (region, texts) in enumerate(TEXTS.items()):
        folder = root / 'endtoend' / region
        folder.mkdir(parents=True)
        for i, text in enumerate(texts):
            Image.new('RGB', (200, 100)).save(folder / f'p{i}.jpg')
            (folder / f'p{i}.txt').write_text(
                f'p{i}.jpg\t{20 + 10 * i + 4 * r}\t10\t60\t30\t{text}\n'
            )


def _profile(path: Path, *, offers_line_reader: bool = False) -> Path:
    body: dict[str, Any] = {'name': 'example', 'region_class_name': CLASS, '_comment': 'x'}
    if offers_line_reader:
        body['text_line_reader_model'] = 'plate_reader'
        body['text_line_reader_version'] = '1'
    path.write_text(json.dumps(body))
    return path


def _refused(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request('GET', 'http://api')
    return httpx.HTTPStatusError(
        f'refused {status}', request=request, response=httpx.Response(status, request=request)
    )


class FakeApi(ev.HttpApi):
    """Answers the routes the script calls with the merged wire's shapes: the policy revision 0 before a
    row exists, a ``JobRefWire`` (``id``) for a reread, one profile revision per reader; the reread writes
    the reading the active revision's recogniser would give."""

    def __init__(
        self,
        truth: list[ev.Truth],
        wrong: dict[str, set[str]],
        policy_status: int = 200,
        kind: str = 'workspace',
        boxes_read: int | None = None,
        batch_limit: int = 74,
        accept_answer: dict[str, Any] | None = None,
    ) -> None:
        self.kind = kind
        self.truth = truth
        self.wrong = wrong  # reader -> truth ids it reads wrongly
        self.policy_status = policy_status
        self.calls: list[tuple[str, str]] = []
        self.models: list[dict[str, Any]] = [
            {'name': 'ocr_rec', 'friendly_name': 'Text', 'model_type': 'TensorRT OCR', 'kind': 'frame_engine', 'status': 'ready'},
            {'name': 'proposer_down', 'friendly_name': 'Primary Item Proposer', 'model_type': 'TensorRT detection', 'kind': 'frame_engine', 'status': 'not_ready'},
            {'name': 'proposer', 'friendly_name': 'Primary Item Proposer', 'model_type': 'TensorRT detection', 'kind': 'frame_engine', 'status': 'ready'},
        ]  # fmt: skip
        self.profiles: list[dict[str, Any]] = []
        self.current = ev.TODAYS
        self.active: dict[str, Any] | None = None  # what GET /region_profiles/active names
        self.imported = False
        self.posted: dict[str, Any] = {}
        self.rereads: list[dict[str, Any]] = []
        self.boxes_read = len(truth) if boxes_read is None else boxes_read
        self.batch_limit = batch_limit
        self.accept_answer = accept_answer or {'updated': 0, 'conflicts': [], 'invalid': []}
        self.accepts: list[dict[str, Any]] = []
        self.extra_boxes = False  # a region-stage box beside the import's box, same rectangle
        # The product's region stage: running while the import lands, it replaces the import's proposed
        # boxes with the profile detector's own (a newer generation of machine boxes); paused, it waits.
        self.stage_paused = False
        self.superseded = False
        self.stage_log: list[str] = []

    def get(self, path: str, **params: Any) -> Any:
        self.calls.append(('GET', path))
        if path == '':
            return {'slug': 'example', 'kind': self.kind}
        if path == '/privacy':
            return {'plate_mode': 'off', 'faces': SHOW, 'plates': SHOW, 'revision': 0}
        if path == f'/region_profiles/{SAVED}':
            return {'revision': len(self.profiles)}
        if path == '/region_profiles/active':
            return {
                'active': self.active or {'name': None, 'revision': None},
                'source': 'stored' if self.active else 'env',
            }
        if path == '/models/status':
            return {'models': self.models}
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        served = self._lists(path)
        if served is not None:
            return served
        raise AssertionError(f'unexpected route GET {path}')

    def _lists(self, path: str) -> dict[str, Any] | None:
        if path == '/regions/vocabulary':
            return {'region_profile': {'limits': {'max_boxes_per_write': self.batch_limit}}}
        if path == '/region_text/runs':
            # newest first: a vote run is newer than the re-read run and must not be taken for it
            return {
                'runs': [
                    {'run_id': 'r2', 'trigger': 'vote', 'job_id': 'j-vote', 'counts': {}},
                    {
                        'run_id': 'r1',
                        'trigger': 'reread',
                        'job_id': 'j-read',
                        'counts': {'boxes_read': self.boxes_read},
                    },
                ],
                'next_cursor': None,
            }
        if path == '/crops':
            return {'crops': [self._crop(t) for t in self.truth], 'next_cursor': None}
        if path == '/images':
            return {
                'items': [
                    {'image_id': f'i-{t.id}', 'file_name': posixpath.basename(t.file_name)}
                    for t in self.truth
                ],
                'next_cursor': None,
            }
        return None

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('POST', path))
        if path == '/region_profiles':
            if body['name'] != SAVED:
                # the example file is also a read-only template of that name (revision null): a taken name
                raise _refused(409)
            if self.profiles:
                raise _refused(409)  # the profile exists: the next reader saves a revision of it
            return self._save(body['body'])
        if path.endswith('/activate'):
            # the product's optimistic check: expected_active must equal what is active now
            if body.get('expected_active') != self.active:
                raise _refused(409)
            self.active = {'name': path.split('/')[-2], 'revision': body['revision']}
            self.current = (
                ev.LINE_READER
                if self.profiles[-1].get('text_recognizer') == ev.LINE_READER
                else ev.TODAYS
            )
            self.posted['activate'] = body
            return {}
        if path in ('/region_stage/pause', '/region_stage/resume'):
            assert self.active is not None, 'the stage routes 409 until a region profile is active'
            self.stage_paused = path.endswith('/pause')
            self.stage_log.append(path.rsplit('/', 1)[-1])
            return {'paused': self.stage_paused}
        if path == '/datasets/imports':
            self.posted['import'] = body
            self.imported = True
            self.superseded = not self.stage_paused
            self.stage_log.append('import')
            return {'job_id': 'j-import', 'reused': False}
        if path == '/regions/batch_box_state':
            self.accepts.append(body)
            self.stage_log.append('accept')
            return self.accept_answer
        if path == '/region_text/reread':
            self.rereads.append(body)
            return {'kind': 'region_text_reread', 'kind_label': 'Reread', 'id': 'j-read'}
        raise AssertionError(f'unexpected route POST {path}')

    def put(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('PUT', path))
        if path == '/privacy':
            self.posted['policy'] = body
            if self.policy_status != 200:
                raise _refused(self.policy_status)
            return {'revision': 1}
        if path == f'/region_profiles/{SAVED}':
            self.posted['expected_revision'] = body['expected_revision']
            return self._save(body['body'])
        raise AssertionError(f'unexpected route PUT {path}')

    def _save(self, body: dict[str, Any]) -> dict[str, Any]:
        self.profiles.append(body)
        self.posted['profile'] = {'body': body}
        return {'revision': len(self.profiles)}

    def _crop(self, t: ev.Truth) -> dict[str, Any]:
        text = 'WRONG1' if t.id in self.wrong.get(self.current, set()) else t.text
        box = [round(v, 4) for v in t.box]
        return {
            'crop_id': f'c-{t.id}',
            'image_id': f'i-{t.id}',
            'region_boxes': [
                *(
                    [{'box_id': 'b0', 'bbox_norm': box, 'detector': 'detector_x', 'text': 'REGION'}]
                    if self.extra_boxes
                    else []
                ),
                (
                    {'box_id': 'b2', 'bbox_norm': box, 'detector': 'detector_x', 'text': text}
                    if self.superseded
                    else {
                        'box_id': 'b1',
                        'bbox_norm': box,
                        'detector': ev.IMPORT_DETECTOR,
                        'text': text,
                    }
                ),
            ],
        }


@pytest.fixture
def data(tmp_path: Path) -> Path:
    _dataset(tmp_path / 'data')
    return tmp_path / 'data'


def _args(tmp_path: Path, data: Path, profile: Path) -> argparse.Namespace:
    return argparse.Namespace(
        profile=profile,
        data=data,
        work=tmp_path / 'work',
        reader_row=ev.DEFAULT_ROW,
        ingest_root=None,
        data_api_root=None,
    )


def test_registered_rows_add_up_and_match_r7() -> None:
    ev.require_registered()
    assert ev.R7_ROWS[ev.TODAYS][ev.ALL] == (338, 444)
    for row in ev.R7_ROWS.values():
        assert sum(row[r][1] for r in ev.REGIONS) == 444


def test_registered_row_that_does_not_add_up_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = {**ev.R7_ROWS, ev.TODAYS: {**ev.R7_ROWS[ev.TODAYS], 'us': (147, 222)}}
    monkeypatch.setattr(ev, 'R7_ROWS', bad)
    with pytest.raises(ValueError, match='differ'):
        ev.require_registered()


def test_truth_loads_regions_and_normalised_boxes(data: Path) -> None:
    truth = ev.load_truth(data)
    assert [t.id for t in truth] == ['us/p0', 'us/p1', 'eu/p0', 'br/p0']
    assert truth[0].box == pytest.approx((0.1, 0.1, 0.4, 0.4))
    coco = ev.build_coco(truth, CLASS)
    assert coco['categories'] == [{'id': 1, 'name': CLASS}]
    assert coco['annotations'][0]['bbox'] == [20, 10, 60, 30]


def test_class_name_comes_from_the_profile_file(tmp_path: Path) -> None:
    assert ev.class_name_of(json.loads(_profile(tmp_path / 'p.json').read_text())) == CLASS
    with pytest.raises(ValueError, match='region_class_name'):
        ev.class_name_of({})


def test_match_is_unique_and_tolerant(data: Path) -> None:
    truth = ev.load_truth(data)
    names = {'i': 'p0.jpg'}
    crop = {
        'crop_id': 'c',
        'image_id': 'i',
        'region_boxes': [
            {'box_id': 'b', 'detector': 'import', 'bbox_norm': [0.1005, 0.1, 0.4, 0.4]}
        ],
    }
    assert ev.match_crops([crop], truth, names) == {'us/p0': ('c', 'b')}
    far = {
        **crop,
        'region_boxes': [{'box_id': 'b', 'detector': 'import', 'bbox_norm': [0.5, 0.5, 0.9, 0.9]}],
    }
    assert ev.match_crops([far], truth, names) == {}


def _truth(row_id: str, file_name: str, box: tuple[float, float, float, float]) -> ev.Truth:
    return ev.Truth(row_id, 'us', 'AB12CD', box, f'us/{file_name}', 200, 100, (20, 10, 60, 30))


def test_a_box_matches_only_the_truth_of_its_own_picture() -> None:
    # two frames of one plate: nearly the same box, so a box-only match hits both rows
    truth = [
        _truth('us/a', 'a.jpg', (0.1, 0.1, 0.4, 0.4)),
        _truth('us/b', 'b.jpg', (0.1002, 0.1, 0.4, 0.4)),
    ]
    names = {'i-a': 'a.jpg', 'i-b': 'b.jpg'}
    crops = [
        {
            'crop_id': f'c-{k}',
            'image_id': f'i-{k}',
            'region_boxes': [
                {'box_id': 'b1', 'detector': 'import', 'bbox_norm': [0.1, 0.1, 0.4, 0.4]}
            ],
        }
        for k in 'ab'
    ]
    assert ev.match_crops(crops, truth, names) == {
        'us/a': ('c-a', 'b1'),
        'us/b': ('c-b', 'b1'),
    }
    # a picture the image list does not name matches nothing
    assert ev.match_crops(crops, truth, {'i-a': 'a.jpg'}) == {'us/a': ('c-a', 'b1')}


def test_exact_rows_use_score_wilson(data: Path) -> None:
    truth = ev.load_truth(data)
    texts: dict[str, tuple[str, str | None]] = {t.id: (t.text, None) for t in truth}
    texts['us/p0'] = ('WRONG1', None)
    rows = ev.exact_rows(truth, texts)
    assert (rows[ev.ALL]['k'], rows[ev.ALL]['n']) == (3, 4)
    assert (rows['us']['k'], rows['us']['n']) == (1, 2)
    ci = binomtest(3, 4).proportion_ci(confidence_level=0.95, method='wilson')
    assert rows[ev.ALL]['wilson_low'] == pytest.approx(ci.low)
    assert rows[ev.ALL]['wilson_low'] == score.wilson(3, 4)[0]


def test_judge_inside_and_outside_r7_interval() -> None:
    inside = {k: ev.rate_row(*v) for k, v in ev.R7_ROWS[ev.TODAYS].items()}
    assert set(ev.judge(inside, ev.R7_ROWS[ev.TODAYS]).values()) == {'within'}
    low = {**inside, ev.ALL: ev.rate_row(200, 444)}
    assert ev.judge(low, ev.R7_ROWS[ev.TODAYS])[ev.ALL] == 'outside'


def test_tier_not_shown_and_vote_not_measured(data: Path) -> None:
    truth = ev.load_truth(data)
    texts = {t.id: (t.text, 'confident' if t.region == 'us' else None) for t in truth}
    tier = ev.tier_part(truth, texts)
    assert tier['status'] == ev.EXPECTED_TIER
    assert (tier['k'], tier['n']) == (2, 4)
    assert ev.vote_part(truth)['status'] == ev.EXPECTED_VOTE


def test_a_job_that_outlives_its_bound_or_ends_badly_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stuck(FakeApi):
        status = 'running'

        def get(self, path: str, **params: Any) -> Any:
            return {'status': self.status}

    monkeypatch.setattr(ev, 'JOB_TIMEOUT_S', 0.0)
    with pytest.raises(TimeoutError):
        ev.wait_for(Stuck([], {}), 'j')
    monkeypatch.setattr(ev, 'JOB_TIMEOUT_S', 5.0)
    failed = Stuck([], {})
    failed.status = 'failed'
    with pytest.raises(RuntimeError, match='failed'):
        ev.wait_for(failed, 'j')


def test_run_end_to_end_on_a_fake_api(tmp_path: Path, data: Path) -> None:
    truth = ev.load_truth(data)
    api = FakeApi(truth, wrong={})
    args = _args(tmp_path, data, _profile(tmp_path / 'profile.json'))
    report = ev.run(args, api)
    assert api.calls[:2] == [('GET', ''), ('GET', '/privacy')]
    assert api.posted['policy'] == {
        'plate_mode': 'raw',
        'faces': SHOW,
        'plates': SHOW,
        'expected_revision': 0,
    }
    assert api.posted['profile']['body']['plate_text'] is True
    assert api.posted['profile']['body']['text_recognizer'] == 'ocr'
    assert api.rereads == [{'filter': None}]
    assert '_comment' not in api.posted['profile']['body']
    imp = api.posted['import']
    assert imp['mapping'] == [{'dataset_class': CLASS, 'action': 'region'}]
    assert (tmp_path / 'work' / 'annotations.json').exists()
    assert list(report['readers']) == [ev.TODAYS]
    assert report['readers'][ev.TODAYS]['exact'][ev.ALL]['k'] == 4
    assert 'paired' not in report
    assert 'AB12CD' not in json.dumps(report)
    assert ev.passed(report) is False  # four photos are far from R7's 444-photo interval


def test_two_readers_give_a_paired_difference(tmp_path: Path, data: Path) -> None:
    truth = ev.load_truth(data)
    api = FakeApi(truth, wrong={ev.TODAYS: {'us/p0', 'eu/p0'}})
    args = _args(tmp_path, data, _profile(tmp_path / 'profile.json', offers_line_reader=True))
    report = ev.run(args, api)
    assert list(report['readers']) == [ev.TODAYS, ev.LINE_READER]
    assert report['readers'][ev.LINE_READER]['r7_row'] == ev.DEFAULT_ROW
    pair = report['paired']
    assert (pair['only_first'], pair['only_second']) == (0, 2)
    assert pair['mcnemar_p'] == score.mcnemar_exact(0, 2)
    # one profile revision per reader: today's recogniser saved, then the line reader's as a revision of it
    assert [p['text_recognizer'] for p in api.profiles] == ['ocr', ev.LINE_READER]
    assert api.profiles[1]['text_line_reader_model'] == 'plate_reader'
    assert api.posted['expected_revision'] == 1
    assert api.calls.count(('PUT', f'/region_profiles/{SAVED}')) == 1
    assert len(api.rereads) == 2
    score.assert_no_plate_strings(report)


def test_the_import_names_the_paths_as_the_api_container_sees_them(
    tmp_path: Path, data: Path
) -> None:
    api = FakeApi(ev.load_truth(data), wrong={})
    args = _args(tmp_path, data, _profile(tmp_path / 'p.json'))
    args.ingest_root = '/data/source/gate/text'
    args.data_api_root = '/data/source/openalpr_endtoend'
    ev.run(args, api)
    source = api.posted['import']['source']
    assert source['path'] == '/data/source/gate/text'
    (annotation,) = source['coco_annotations']
    assert annotation == {
        'path': '/data/source/gate/text/annotations.json',
        'images_dir': '/data/source/openalpr_endtoend/endtoend',
    }
    # the file itself is still written where this script runs
    assert (tmp_path / 'work' / 'annotations.json').exists()


def test_without_the_mapping_flags_the_host_paths_are_sent(tmp_path: Path, data: Path) -> None:
    api = FakeApi(ev.load_truth(data), wrong={})
    ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    source = api.posted['import']['source']
    assert source['path'] == str(tmp_path / 'work')
    assert source['coco_annotations'][0]['images_dir'] == str(data / 'endtoend')


def test_a_library_is_refused_before_anything_is_written(tmp_path: Path, data: Path) -> None:
    api = FakeApi(ev.load_truth(data), wrong={}, kind='library')
    with pytest.raises(ev.ProjectRefusedError, match='workspace'):
        ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    assert [c for c in api.calls if c[0] != 'GET'] == []


def test_a_segmenter_only_profile_gets_the_ready_detector_so_it_has_a_candidate_source(
    tmp_path: Path, data: Path
) -> None:
    api = FakeApi(ev.load_truth(data), wrong={})
    ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    assert api.posted['profile']['body']['detector_model'] == 'proposer'


def test_a_profile_that_names_a_detector_keeps_it_and_asks_for_no_model_list(
    tmp_path: Path, data: Path
) -> None:
    path = _profile(tmp_path / 'p.json')
    named = json.loads(path.read_text()) | {'detector_model': 'mine'}
    path.write_text(json.dumps(named))
    api = FakeApi(ev.load_truth(data), wrong={})
    ev.run(_args(tmp_path, data, path), api)
    assert api.posted['profile']['body']['detector_model'] == 'mine'
    assert ('GET', '/models/status') not in api.calls


def test_no_ready_detector_refuses_naming_the_segmenter(
    tmp_path: Path, data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(ev.load_truth(data), wrong={})
    api.models = [m for m in api.models if m['status'] != 'ready']
    with pytest.raises(SystemExit) as stopped:
        ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    assert stopped.value.code == 8
    assert 'OP_SEGMENTER_URL' in capsys.readouterr().err
    assert [c for c in api.calls if c[0] == 'POST' and c[1] == '/region_profiles'] == []


def test_a_refused_route_prints_the_answer_body(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    request = httpx.Request('POST', 'http://api/region_profiles')
    refusal = httpx.Response(
        422,
        request=request,
        json={'error': 'validation_failed', 'reasons': ['no_candidate_source']},
    )

    def refuse(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise httpx.HTTPStatusError('422 Unprocessable Content', request=request, response=refusal)

    monkeypatch.setattr(ev, 'run', refuse)
    code = ev.main(['--profile', 'p.json', '--work', 'w', '--data', 'd'])
    assert code == ev.EXIT_ROUTE
    assert 'no_candidate_source' in capsys.readouterr().err


def test_the_project_defaults_to_a_workspace_slug_and_the_mapping_flags_parse() -> None:
    args = ev.build_parser().parse_args(
        ['--profile', 'p.json', '--work', 'w', '--data', 'd', '--ingest-root', '/x']
    )
    assert args.project == ev.DEFAULT_PROJECT
    assert args.ingest_root == '/x'
    assert args.data_api_root is None


def test_policy_422_stops_with_its_own_code(tmp_path: Path, data: Path) -> None:
    api = FakeApi(ev.load_truth(data), wrong={}, policy_status=422)
    with pytest.raises(ev.PolicyRefusedError):
        ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    assert ('POST', '/datasets/imports') not in api.calls


def test_unmatched_boxes_fail_closed(tmp_path: Path, data: Path) -> None:
    truth = ev.load_truth(data)
    api = FakeApi(truth[:-1], wrong={})
    with pytest.raises(ev.MatchRefusedError):
        ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)


def test_the_shared_client_puts_a_json_body_under_the_projects_prefix() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={'revision': 1})

    api = ev.HttpApi('http://api', 'proj')
    api._client = httpx.Client(base_url='http://api', transport=httpx.MockTransport(handler))

    assert api.put('/privacy', {'plate_mode': 'raw', 'expected_revision': 0}) == {'revision': 1}
    (request,) = seen
    assert (request.method, request.url.path) == (
        'PUT',
        '/curation/projects/proj/privacy',
    )
    assert json.loads(request.content) == {'plate_mode': 'raw', 'expected_revision': 0}


def test_the_import_is_a_suggestion_and_the_matched_boxes_are_accepted_before_the_reread(
    tmp_path: Path, data: Path
) -> None:
    api = FakeApi(ev.load_truth(data), wrong={})
    ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    assert api.posted['import']['options']['label_trust'] == 'suggestion'
    (accept,) = api.accepts
    assert accept['state'] == 'accepted'
    assert sorted(t['crop_id'] for t in accept['targets']) == sorted(
        f'c-{t.id}' for t in ev.load_truth(data)
    )
    assert {t['box_id'] for t in accept['targets']} == {'b1'}
    posts = [c for c in api.calls if c[0] == 'POST']
    assert posts.index(('POST', '/regions/batch_box_state')) < posts.index(
        ('POST', '/region_text/reread')
    )


def test_the_region_stage_is_paused_from_the_import_until_the_hand_boxes_are_accepted(
    tmp_path: Path, data: Path
) -> None:
    """A profile with a detector (the shipped plate profile) runs the region stage on the imported vehicles,
    and a newer generation of machine boxes hides the import's proposed ones (ch18 gate B4: 6 of 48 matched).
    Paused across the import and the accept, the hand boxes are accepted first; the stage then resumes and a
    closed box set keeps them."""
    api = FakeApi(ev.load_truth(data), wrong={})
    args = _args(tmp_path, data, _profile(tmp_path / 'p.json', offers_line_reader=True))
    report = ev.run(args, api)
    assert api.stage_log == ['pause', 'import', 'accept', 'resume']
    assert not api.superseded
    assert report['readers'][ev.TODAYS]['exact'][ev.ALL]['k'] == 4


def test_the_region_stage_is_resumed_when_the_match_is_refused(tmp_path: Path, data: Path) -> None:
    api = FakeApi(ev.load_truth(data)[:-1], wrong={})
    with pytest.raises(ev.MatchRefusedError):
        ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    assert api.stage_log == ['pause', 'import', 'resume']
    assert api.stage_paused is False


def test_the_accept_goes_once_for_the_first_reader_in_chunks_of_the_served_limit(
    tmp_path: Path, data: Path
) -> None:
    api = FakeApi(ev.load_truth(data), wrong={}, batch_limit=3)
    args = _args(tmp_path, data, _profile(tmp_path / 'p.json', offers_line_reader=True))
    ev.run(args, api)
    assert [len(a['targets']) for a in api.accepts] == [3, 1]
    assert api.calls.count(('GET', '/regions/vocabulary')) == 1
    assert len(api.rereads) == 2


@pytest.mark.parametrize('key', ['conflicts', 'invalid'])
def test_an_accept_that_names_a_conflict_or_an_invalid_box_is_a_route_refusal(
    tmp_path: Path, data: Path, key: str, capsys: pytest.CaptureFixture[str]
) -> None:
    answer: dict[str, Any] = {'updated': 0, 'conflicts': [], 'invalid': []}
    answer[key] = [{'crop_id': 'c'}]
    api = FakeApi(ev.load_truth(data), wrong={}, accept_answer=answer)
    with pytest.raises(ev.RouteRefusedError, match=key):
        ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    assert api.rereads == []


def test_a_reread_run_that_read_no_box_stops_with_the_job_code(
    tmp_path: Path, data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    truth = ev.load_truth(data)
    api = FakeApi(truth, wrong={}, boxes_read=0)
    monkeypatch.setattr(ev, 'HttpApi', lambda *_a, **_k: api)
    code = ev.main(
        [
            '--profile',
            str(_profile(tmp_path / 'p.json')),
            '--work',
            str(tmp_path / 'work'),
            '--data',
            str(data),
        ]
    )
    assert code == ev.EXIT_JOB
    assert 'read 0 of 4' in capsys.readouterr().err


def test_a_run_that_read_fewer_boxes_than_matched_is_refused(tmp_path: Path, data: Path) -> None:
    api = FakeApi(ev.load_truth(data), wrong={}, boxes_read=3)
    with pytest.raises(ev.ReadRefusedError, match='3 of 4'):
        ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)


def test_the_run_is_found_by_the_jobs_id_not_by_being_newest(tmp_path: Path, data: Path) -> None:
    api = FakeApi(ev.load_truth(data), wrong={})
    assert ev.run_of_job(api, 'j-read')['counts'] == {'boxes_read': 4}
    with pytest.raises(ev.ReadRefusedError, match='no re-read run'):
        ev.run_of_job(api, 'j-vote')  # a vote run is not a re-read run


def test_no_active_profile_is_a_route_refusal_not_a_key_error() -> None:
    class NoProfile:
        def get(self, path: str) -> dict[str, Any]:
            assert path == '/regions/vocabulary'
            return {'region_profile': None}

    with pytest.raises(ev.RouteRefusedError, match='no active region profile'):
        ev.box_write_limit(fake_as(ev.HttpApi, NoProfile()))


def test_a_region_stage_box_never_stands_in_for_a_truth_box(tmp_path: Path, data: Path) -> None:
    truth = ev.load_truth(data)
    api = FakeApi(truth, wrong={})
    api.extra_boxes = True
    report = ev.run(_args(tmp_path, data, _profile(tmp_path / 'p.json')), api)
    assert report['readers'][ev.TODAYS]['exact'][ev.ALL]['k'] == 4  # never the 'REGION' text
    assert {t['box_id'] for a in api.accepts for t in a['targets']} == {'b1'}

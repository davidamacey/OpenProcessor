"""The helpers of the UI acceptance run (`e2e/live/test_ui_label_train.py`), without a backend.

The run needs a live stack, a hosted model and a GPU, so only its pure helpers are tested here:
the contact sheet a cluster's crops are written to (in the file layout of the sheet exchange the
research judge uses), the verdict a judge writes back and how it is refused, the run settings read
from the environment, and the multipart body of an ingest call that repeats the `images` field.

The helpers live in `e2e/live/`, which is not on the stubbed tier's import path (its modules import
the live conftest), so they are loaded by file path.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image


LIVE_DIR = Path(__file__).resolve().parents[1] / 'live'


def _load(name: str):
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, LIVE_DIR / f'{name}.py')
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


sheets = _load('ui_acceptance_sheets')
api = _load('ui_acceptance_api')


def _png(colour: tuple[int, int, int], size: tuple[int, int] = (80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', size, colour).save(buf, format='PNG')
    return buf.getvalue()


def _crops(n: int) -> list[tuple[str, bytes]]:
    return [(f'crop-{i}', _png((10 * i, 40, 200 - 10 * i))) for i in range(1, n + 1)]


def _manifest(n: int = 8) -> dict:
    return sheets.build_sheet('c01-abcd', _crops(n), {'cluster_uid': 'cl-1'}).manifest


# -- the sheet ----------------------------------------------------------------


def test_sheet_has_one_cell_per_crop_and_a_prompt_that_asks_the_three_questions():
    sheet = sheets.build_sheet('c01-abcd', _crops(8), {'cluster_uid': 'cl-1'})

    assert [c['cell'] for c in sheet.manifest['cells']] == list(range(1, 9))
    assert [c['crop_id'] for c in sheet.manifest['cells']] == [f'crop-{i}' for i in range(1, 9)]
    assert sheet.manifest['sheet_id'] == 'c01-abcd'
    assert sheet.manifest['cluster_uid'] == 'cl-1'
    for ask in ('object type', 'outliers', 'split'):
        assert ask in sheet.prompt
    assert '8 numbered cells' in sheet.prompt
    for key in ('"class_name"', '"outliers"', '"split"'):
        assert key in sheet.prompt


def test_the_default_prompt_names_no_image_domain_and_the_configured_level_replaces_it():
    default = sheets.build_sheet('c01-abcd', _crops(2)).prompt
    for word in ('vehicle', 'car', 'make', 'model'):
        assert word not in default.lower()

    custom = sheets.build_sheet('c01-abcd', _crops(2), level='species', subject='animal').prompt
    assert 'crop of one animal' in custom
    assert 'species' in custom
    assert 'object type' not in custom


def test_a_small_crop_is_enlarged_to_fill_its_cell_and_a_large_one_is_reduced():
    small = sheets._thumb('s', _png((200, 10, 10), (20, 40)))
    # the cell is square; the enlarged crop is pasted in the middle, so its coloured area is the
    # part that is not the background
    box = small.point(lambda v: 255 if v else 0).convert('L').getbbox()
    assert box is not None
    width, height = box[2] - box[0], box[3] - box[1]
    assert height >= sheets.THUMB_PX - 2
    assert width >= 96

    large = sheets._thumb('l', _png((10, 200, 10), (900, 600)))
    assert large.size == (sheets.THUMB_PX, sheets.THUMB_PX)


@pytest.mark.parametrize('n', [1, 5, 6, 7, 24])
def test_sheet_image_holds_exactly_the_grid_the_manifest_names(n):
    sheet = sheets.build_sheet('c01-abcd', _crops(n))
    cols, rows = sheet.manifest['grid']

    assert cols * rows >= n > cols * (rows - 1)
    with Image.open(io.BytesIO(sheet.png)) as img:
        assert img.size == (cols * sheets.THUMB_PX, rows * sheets.THUMB_PX)


def test_sheet_refuses_no_crops_too_many_crops_and_bytes_that_are_not_an_image():
    with pytest.raises(ValueError, match='no crops'):
        sheets.build_sheet('c01-abcd', [])
    with pytest.raises(ValueError, match='at most'):
        sheets.build_sheet('c01-abcd', _crops(sheets.MAX_CELLS + 1))
    with pytest.raises(ValueError, match='crop-bad'):
        sheets.build_sheet('c01-abcd', [('crop-bad', b'not an image')])


def test_write_sheet_uses_the_exchange_layout_and_keeps_crop_ids_off_the_judge_files(tmp_path):
    sheet = sheets.build_sheet('c01-abcd', _crops(3))
    sheets.write_sheet(tmp_path, sheet)

    assert (tmp_path / 'pending' / 'c01-abcd.png').read_bytes() == sheet.png
    assert (tmp_path / 'pending' / 'c01-abcd.prompt.txt').read_text() == sheet.prompt + '\n'
    assert json.loads((tmp_path / 'manifests' / 'c01-abcd.json').read_text()) == sheet.manifest
    assert 'crop-1' not in (tmp_path / 'pending' / 'c01-abcd.prompt.txt').read_text()
    assert sorted(p.name for p in (tmp_path / 'pending').iterdir()) == [
        'c01-abcd.png',
        'c01-abcd.prompt.txt',
    ]


# -- the verdict ---------------------------------------------------------------


def test_verdict_maps_outlier_cells_back_to_crop_ids():
    verdict = sheets.parse_verdict(
        _manifest(), '{"class_name": "Toyota Corolla", "outliers": [3, 5], "split": false}'
    )

    assert verdict.class_name == 'Toyota Corolla'
    assert verdict.class_slug == 'toyota_corolla'
    assert verdict.outlier_crop_ids == ('crop-3', 'crop-5')
    assert verdict.split is False


def test_verdict_accepts_a_reply_in_a_code_fence_and_dedupes_outlier_cells():
    verdict = sheets.parse_verdict(
        _manifest(),
        'Here you go:\n```json\n{"class_name": "Ford F-150", "outliers": [2, 2, 1], "split": true}\n```',
    )

    assert verdict.class_slug == 'ford_f_150'
    assert verdict.outlier_crop_ids == ('crop-1', 'crop-2')
    assert verdict.split is True


@pytest.mark.parametrize(
    ('reply', 'message'),
    [
        ('{"class_name": "", "outliers": [], "split": false}', 'class_name'),
        ('{"class_name": "   ", "outliers": [], "split": false}', 'class_name'),
        ('{"class_name": "!!!", "outliers": [], "split": false}', 'class_name'),
        ('{"outliers": [], "split": false}', 'class_name'),
        ('{"class_name": 7, "outliers": [], "split": false}', 'class_name'),
        ('{"class_name": "A B", "outliers": [0], "split": false}', 'outliers'),
        ('{"class_name": "A B", "outliers": [9], "split": false}', 'outliers'),
        ('{"class_name": "A B", "outliers": ["2"], "split": false}', 'outliers'),
        ('{"class_name": "A B", "outliers": [true], "split": false}', 'outliers'),
        ('{"class_name": "A B", "outliers": 2, "split": false}', 'outliers'),
        (
            '{"class_name": "A B", "outliers": [1, 2, 3, 4, 5, 6, 7, 8], "split": true}',
            'every cell',
        ),
        ('{"class_name": "A B", "outliers": []}', 'split'),
        ('{"class_name": "A B", "outliers": [], "split": "no"}', 'split'),
        ('no json here', 'JSON'),
        ('{"class_name": ', 'JSON'),
    ],
)
def test_verdict_is_refused_with_a_message_naming_the_field(reply, message):
    with pytest.raises(sheets.VerdictError, match=message):
        sheets.parse_verdict(_manifest(8), reply)


def test_read_verdict_waits_for_the_judge_then_reads_the_file_and_refuses_a_bad_one(tmp_path):
    sheet = sheets.build_sheet('c01-abcd', _crops(4), {'cluster_uid': 'cl-1'})
    sheets.write_sheet(tmp_path, sheet)

    assert sheets.read_verdict(tmp_path, 'c01-abcd') is None

    (tmp_path / 'verdicts').mkdir()
    (tmp_path / 'verdicts' / 'c01-abcd.json').write_text(
        '{"class_name": "Kia Rio", "outliers": [4], "split": false}'
    )
    verdict = sheets.read_verdict(tmp_path, 'c01-abcd')
    assert verdict is not None and verdict.outlier_crop_ids == ('crop-4',)

    (tmp_path / 'verdicts' / 'c01-abcd.json').write_text(
        '{"class_name": "Kia Rio", "outliers": [5], "split": false}'
    )
    with pytest.raises(sheets.VerdictError, match='c01-abcd'):
        sheets.read_verdict(tmp_path, 'c01-abcd')


def test_class_slug_is_the_registry_name_rule():
    assert sheets.class_slug(' BMW 3-Series (E90) ') == 'bmw_3_series_e90'
    assert sheets.class_slug('traffic light') == 'traffic_light'
    assert sheets.class_slug('---') == ''


# -- run settings ---------------------------------------------------------------


@pytest.mark.parametrize('stage', [None, '', 'train', 'PREPARE', ' apply '])
def test_no_stage_or_an_unknown_one_means_the_run_is_skipped(stage):
    environ = {} if stage is None else {'OP_UI_ACCEPTANCE_STAGE': stage}
    environ['OP_UI_ACCEPTANCE_RUN'] = 'w4-run'

    assert api.run_config(environ) is None


def test_a_stage_needs_a_run_name_and_the_run_folder_follows_it(tmp_path):
    environ = {
        'OP_UI_ACCEPTANCE_STAGE': 'prepare',
        'OP_UI_ACCEPTANCE_DIR': str(tmp_path),
        'OP_UI_ACCEPTANCE_DATA_ROOT': str(tmp_path / 'photos'),
    }
    with pytest.raises(api.ConfigError, match='OP_UI_ACCEPTANCE_RUN'):
        api.run_config(environ)
    with pytest.raises(api.ConfigError, match='OP_UI_ACCEPTANCE_RUN'):
        api.run_config({**environ, 'OP_UI_ACCEPTANCE_RUN': '../escape'})

    cfg = api.run_config({**environ, 'OP_UI_ACCEPTANCE_RUN': 'w4-run'})
    assert cfg is not None
    assert (cfg.stage, cfg.run, cfg.run_dir) == ('prepare', 'w4-run', tmp_path / 'w4-run')
    assert cfg.train_gpu != '1'
    assert cfg.manifest == tmp_path / 'photos' / 'manifests' / 'setp200.txt'


def test_no_folder_is_built_in_and_the_sample_folder_is_needed_only_to_prepare(tmp_path):
    base = {'OP_UI_ACCEPTANCE_STAGE': 'apply', 'OP_UI_ACCEPTANCE_RUN': 'w4-run'}
    with pytest.raises(api.ConfigError, match='OP_UI_ACCEPTANCE_DIR'):
        api.run_config(base)

    base['OP_UI_ACCEPTANCE_DIR'] = str(tmp_path)
    assert api.run_config(base) is not None
    with pytest.raises(api.ConfigError, match='OP_UI_ACCEPTANCE_DATA_ROOT'):
        api.run_config({**base, 'OP_UI_ACCEPTANCE_STAGE': 'prepare'})


def test_the_training_gpu_one_is_refused():
    environ = {
        'OP_UI_ACCEPTANCE_STAGE': 'apply',
        'OP_UI_ACCEPTANCE_RUN': 'w4-run',
        'OP_UI_ACCEPTANCE_TRAIN_GPU': '1',
    }
    with pytest.raises(api.ConfigError, match='GPU'):
        api.run_config(environ)


# -- the training GPU, split coverage and class names --------------------------


def _gpus(*options: tuple[str, bool]) -> dict:
    return {
        'options': [
            {'value': v, 'gpu_ids': [int(x) for x in v.split(',')], 'default': d}
            for v, d in options
        ],
        'allowed_ids': [],
        'unrestricted': False,
    }


def test_the_training_gpu_is_the_served_default_when_none_is_asked_for():
    served = _gpus(('0', False), ('2', True))
    assert api.choose_train_gpu(None, served) == '2'


def test_an_asked_for_gpu_wins_and_the_first_served_one_is_used_without_a_default():
    assert api.choose_train_gpu('0', _gpus(('2', True))) == '0'
    assert api.choose_train_gpu(None, _gpus(('2', False), ('0', False))) == '2'


def test_no_served_gpu_or_only_gpu_one_is_refused_with_a_clear_message():
    with pytest.raises(api.ConfigError, match='serves no GPU'):
        api.choose_train_gpu(None, _gpus())
    with pytest.raises(api.ConfigError, match='serves no GPU'):
        api.choose_train_gpu(None, _gpus(('1', True)))


def _report(*gaps: tuple[int, str]) -> dict:
    return {
        'blocked': bool(gaps),
        'checks': [
            {'name': 'export_has_val', 'severity': 'ok', 'message': 'fine', 'detail': None},
            {
                'name': 'export_class_split_coverage',
                'severity': 'block' if gaps else 'ok',
                'message': 'too few validation examples',
                'detail': {'classes': [{'class_id': i, 'class_name': n} for i, n in gaps]},
            },
        ],
    }


def test_split_coverage_block_drops_only_the_named_classes_and_keeps_the_reason():
    spec = {'include_classes': [3, 4, 5], 'single_cls': False, 'profile': 'probe'}
    kept, dropped, reason = api.drop_uncovered_classes(spec, _report((4, 'bus')))

    assert kept['include_classes'] == [3, 5]
    assert dropped == [{'class_id': 4, 'class_name': 'bus'}]
    assert reason == 'too few validation examples'
    assert spec['include_classes'] == [3, 4, 5]


def test_no_block_changes_nothing_and_every_class_blocked_is_refused():
    spec = {'include_classes': [3], 'single_cls': True}
    assert api.drop_uncovered_classes(spec, _report()) == (spec, [], '')
    with pytest.raises(AssertionError, match='no class'):
        api.drop_uncovered_classes(spec, _report((3, 'bus')))


def test_one_class_left_after_dropping_trains_as_a_single_class():
    spec = {'include_classes': [3, 4], 'single_cls': False}
    kept, _, _ = api.drop_uncovered_classes(spec, _report((4, 'bus')))
    assert kept['single_cls'] is True


def test_served_model_classes_are_compared_by_name_not_by_position():
    assert api.check_model_class_names(['truck', 'bus'], ['bus', 'truck']) == 2
    with pytest.raises(AssertionError, match='car'):
        api.check_model_class_names(['truck', 'bus'], ['bus', 'car'])
    with pytest.raises(AssertionError, match='bus'):
        api.check_model_class_names(['truck'], ['bus', 'truck'])


def test_keep_on_fail_and_level_are_read_from_the_environment():
    base = {
        'OP_UI_ACCEPTANCE_STAGE': 'apply',
        'OP_UI_ACCEPTANCE_RUN': 'w4-run',
        'OP_UI_ACCEPTANCE_DIR': '/x',
    }
    plain = api.run_config(base)
    assert plain.train_gpu is None
    assert plain.keep_on_fail is False
    assert plain.level is None
    custom = api.run_config(
        {**base, 'OP_UI_ACCEPTANCE_KEEP_ON_FAIL': '1', 'OP_UI_ACCEPTANCE_LEVEL': 'species'}
    )
    assert custom.keep_on_fail is True
    assert custom.level == 'species'


# -- the ingest call -------------------------------------------------------------


def test_multipart_body_repeats_the_images_field_and_carries_the_source():
    body, content_type = api.multipart_body(
        [('a.jpg', b'AAA'), ('b.jpg', b'BBB')], {'source': 'ui-acceptance'}
    )
    boundary = content_type.split('boundary=')[1]

    assert content_type.startswith('multipart/form-data; boundary=')
    assert body.count(f'--{boundary}\r\n'.encode()) == 3
    assert body.endswith(f'--{boundary}--\r\n'.encode())
    assert body.count(b'name="images"; filename=') == 2
    assert b'filename="a.jpg"' in body and b'filename="b.jpg"' in body
    assert b'name="source"\r\n\r\nui-acceptance\r\n' in body
    assert b'AAA' in body and b'BBB' in body


def test_a_poll_returns_the_first_truthy_probe_and_fails_after_its_bound():
    seen = iter([None, 0, 'ready'])
    assert api.poll('x', lambda: next(seen), timeout_s=5.0, step_s=0.0) == 'ready'

    with pytest.raises(AssertionError, match='waiting for never'):
        api.poll('never', lambda: None, timeout_s=0.05, step_s=0.01)


def _registry_row(validated: int, adequacy: str) -> dict:
    return {'validated_count': validated, 'adequacy': adequacy}


def _coverage(**photos: int) -> dict[str, dict]:
    return {name: {'class_name': name, 'photos': n} for name, n in photos.items()}


def test_a_labeled_class_the_registry_already_held_is_trained_by_name():
    """A workspace seeds the detector's classes, so a verdict naming `car` labels a class that was
    not created by the run; it is trained all the same, and a class under the floor is not."""
    held = {
        'car': _registry_row(39, 'ok'),
        'person': _registry_row(3, 'block'),
        'blue_sign': _registry_row(25, 'warn'),
        'airplane': _registry_row(0, 'block'),
    }
    trained, counts, concentrated = api.trainable_classes(
        held, {'car', 'person', 'blue_sign', 'missing'}, _coverage(car=12, blue_sign=9), 2
    )
    assert sorted(c['validated_count'] for c in trained) == [25, 39]
    assert counts == {'car': 39, 'person': 3, 'blue_sign': 25}
    assert concentrated == {}


def test_classes_spread_over_more_photos_come_first_and_a_concentrated_one_is_named():
    """22 broccoli crops from one photo cannot give a training and a validation photo: the run
    names the class now and trains the ones that are spread out, the most spread first."""
    held = {
        'broccoli': _registry_row(22, 'warn'),
        'car': _registry_row(30, 'warn'),
        'pedestrian': _registry_row(54, 'warn'),
    }
    trained, _counts, concentrated = api.trainable_classes(
        held,
        {'broccoli', 'car', 'pedestrian'},
        _coverage(broccoli=1, car=6, pedestrian=31),
        2,
    )
    assert [c['validated_count'] for c in trained] == [54, 30]
    assert concentrated == {'broccoli': 1}


def test_the_cluster_wait_covers_the_settle_window_a_tick_and_a_run():
    assert api.cluster_refresh_wait_s({}) == 2 * 120 + api.CLUSTER_RUN_S
    assert api.cluster_refresh_wait_s({'OP_CLUSTER_REFRESH_INTERVAL_S': '30'}) == (
        60 + api.CLUSTER_RUN_S
    )
    assert api.cluster_refresh_wait_s({}) > 120.0


class _Resp:
    def __init__(self, status: int, body: dict) -> None:
        self.status, self._body = status, body

    def json(self) -> dict:
        return self._body

    def text(self) -> str:
        return json.dumps(self._body)


class _ClusterApi:
    """The routes `ensure_clusters` calls; the cluster list serves `after` items once `serving`."""

    def __init__(self, *, serving: bool, run_serves: bool = True) -> None:
        self.serving, self.run_serves = serving, run_serves
        self.posts: list[str] = []
        self.puts: list[str] = []

    def get(self, url: str) -> _Resp:
        if '/clusters?' in url:
            return _Resp(200, {'items': [{'cluster_uid': 'c1', 'size': 3}] if self.serving else []})
        return _Resp(
            200,
            {'status': 'completed', 'result': {'serving': self.run_serves, 'partition_id': 'p1'}},
        )

    def post(self, url: str, data: dict | None = None) -> _Resp:
        self.posts.append(url)
        self.serving = self.serving or self.run_serves
        return _Resp(202, {'job_id': 'j1'})

    def put(self, url: str, data: dict | None = None) -> _Resp:
        self.puts.append(url)
        self.serving = True
        return _Resp(202, {'job_id': 'j2'})


def test_a_partition_the_product_served_is_recorded_and_the_harness_queues_nothing():
    cluster_api = _ClusterApi(serving=True)
    said: list[str] = []
    listed, served_by = api.ensure_clusters(cluster_api, '/p', refresh_wait_s=0.0, say=said.append)
    assert served_by == 'product'
    assert listed['items']
    assert cluster_api.posts == [] and cluster_api.puts == [] and said == []


def test_when_nothing_serves_after_the_wait_the_harness_runs_its_own_and_says_so():
    cluster_api = _ClusterApi(serving=False)
    said: list[str] = []
    listed, served_by = api.ensure_clusters(cluster_api, '/p', refresh_wait_s=0.0, say=said.append)
    assert served_by == 'harness'
    assert listed['items']
    assert cluster_api.posts == ['/p/clusters/runs']
    assert len(said) == 1 and 'served_by: harness' in said[0]


def test_a_harness_run_whose_partition_is_not_served_is_activated_and_still_credited_to_the_harness():
    cluster_api = _ClusterApi(serving=False, run_serves=False)
    _listed, served_by = api.ensure_clusters(
        cluster_api, '/p', refresh_wait_s=0.0, say=lambda _m: None
    )
    assert served_by == 'harness'
    assert cluster_api.puts == ['/p/clusters/activation']


class _HoldoutApi:
    """The routes of holdout and export: a freeze makes every near-duplicate level stale again and
    the export refuses (409 `near_dup_stale`) until a run makes them current."""

    def __init__(self) -> None:
        self.stale = False
        self.calls: list[str] = []

    def get(self, url: str) -> _Resp:
        if url.endswith('/near_duplicates/status'):
            reasons = ['holdout_changed'] if self.stale else []
            return _Resp(
                200,
                {
                    'levels': [
                        {'level': lv, 'stale_reasons': reasons, 'current_run': 'r1'}
                        for lv in ('image', 'item')
                    ]
                },
            )
        return _Resp(200, {'status': 'completed'})

    def post(self, url: str, data: dict | None = None) -> _Resp:
        self.calls.append(url.rsplit('/p/', 1)[-1])
        if '/test_holdout/freeze' in url:
            self.stale = True
            return _Resp(200, {'frozen': 15})
        if url.endswith('/near_duplicates/runs'):
            self.stale = False
            return _Resp(202, {'job_id': 'j1'})
        if url.endswith('/export/yolo'):
            if self.stale:
                return _Resp(409, {'detail': {'error': 'near_dup_stale'}})
            return _Resp(200, {})
        raise AssertionError(url)


def test_the_export_after_a_holdout_freeze_waits_for_current_near_duplicates():
    holdout_api = _HoldoutApi()
    api.freeze_holdout(holdout_api, '/p')
    api.export_yolo(holdout_api, '/p')
    assert holdout_api.calls[0].startswith('test_holdout/freeze')
    assert 'near_duplicates/runs' in holdout_api.calls[1:]


class _ScrollerPage:
    """A page whose content scrolls inside the shell's `main`: `overflow_px` is what lies below
    the first screen. The screenshot shows only as much as the viewport is tall."""

    def __init__(self, overflow_px: int, width: int = 430, height: int = 900) -> None:
        self.overflow_px = overflow_px
        self.viewport_size = {'width': width, 'height': height}
        self.shot_heights: list[int] = []

    def evaluate(self, _script: str) -> int:
        return self.overflow_px

    def set_viewport_size(self, size: dict) -> None:
        self.viewport_size = dict(size)

    def screenshot(self, path: str, full_page: bool = False) -> None:
        self.shot_heights.append(self.viewport_size['height'])


def test_a_shot_of_a_page_that_scrolls_inside_main_covers_all_of_it_and_restores_the_viewport():
    page = _ScrollerPage(overflow_px=1300)
    api.shoot_whole_page(page, 'out.png')
    assert page.shot_heights == [2200]
    assert page.viewport_size == {'width': 430, 'height': 900}


def test_a_page_that_fits_is_shot_at_the_viewport_it_has():
    page = _ScrollerPage(overflow_px=0)
    api.shoot_whole_page(page, 'out.png')
    assert page.shot_heights == [900]


def test_a_very_long_page_is_shot_up_to_the_bound_not_beyond():
    page = _ScrollerPage(overflow_px=100_000)
    api.shoot_whole_page(page, 'out.png')
    assert page.shot_heights == [api.MAX_SHOT_HEIGHT_PX]

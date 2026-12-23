"""The owner's end-goal check, through the real screens: label clusters by clicking, then train.

Opt-in and in two stages, chosen by `OP_UI_ACCEPTANCE_STAGE` (anything else skips), run as
`e2e/.venv/bin/pytest -c e2e/pytest.ini e2e/live -m ui_acceptance` with `OP_CROPWRIGHT_LIVE_URL`.
Settings: `OP_UI_ACCEPTANCE_RUN` (the run folder both stages share), `OP_UI_ACCEPTANCE_DIR` (the
private folder that holds run folders), `OP_UI_ACCEPTANCE_DATA_ROOT` (prepare: the sample photos),
and optionally `OP_UI_ACCEPTANCE_MANIFEST`, `OP_UI_ACCEPTANCE_TRAIN_GPU`,
`OP_UI_ACCEPTANCE_KEEP_ON_FAIL`, `OP_UI_ACCEPTANCE_LEVEL`, `OP_UI_ACCEPTANCE_SUBJECT`,
`OP_UI_ACCEPTANCE_TRAIN_EPOCHS`, `OP_UI_ACCEPTANCE_TRAIN_TIMEOUT_S` and `OP_BASE_URL` (the API
front `/detect` is called on). See `ui_acceptance_api.run_config`.

  prepare  makes a throwaway project, ingests the sample, waits for clusters and writes the
           contact sheets of each cluster (largest first, every crop) to `<run>/pending/`.
  (between) a hosted model reads each sheet and writes `<run>/verdicts/<sheet_id>.json` with
           `class_name`, `outliers` and `split`. It stands in for the person; it never writes labels.
  apply    applies each verdict with clicks on the cluster screen (ignore the outliers, label the
           cluster by typing the class name), then trains on the classes the clicks created only,
           promotes, runs one inference, and deletes the model and the project.

Only counts and seconds reach `<run>/report.json`; pictures and sheets stay in the run folder. The
screenshots in `<run>/shots/` are not proof until somebody has opened them.

The apply stage drives the plain `page` fixture, never the live tier's `guarded_page`: that one
aborts every write, and labelling is a write. The project is the test's own throwaway, deleted at
the end of apply, or of prepare if prepare fails; `OP_UI_ACCEPTANCE_KEEP_ON_FAIL=1` keeps it when a
stage fails so the failure can be looked at.

Playwright patterns used: locators and web-first assertions
(https://playwright.dev/python/docs/locators, https://playwright.dev/python/docs/test-assertions),
no fixed waits on the page.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pytest
from conftest import _auth_headers
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from ui_acceptance_api import (
    MAX_CLUSTERS,
    check_model_class_names,
    class_photo_spread,
    cluster_crops,
    create_project,
    crop_image,
    delete_model,
    delete_project,
    detections_on,
    ensure_clusters,
    export_yolo,
    freeze_holdout,
    holdout_photos,
    largest_clusters,
    load_state,
    preflight_spec,
    promote,
    refresh_near_duplicates,
    registry,
    run_config,
    sample_files,
    save_state,
    seed_and_auto_label,
    served_class_names,
    served_train_gpu,
    shoot_whole_page,
    train,
    train_spec,
    trainable_classes,
    upload_photos,
    validated_in_cluster,
    wait_ingested,
)
from ui_acceptance_sheets import CELL_PX, MIN_CROP_PX, build_sheets, read_verdict, write_sheet


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from ui_acceptance_api import RunConfig
    from ui_acceptance_sheets import Verdict


pytestmark = pytest.mark.ui_acceptance

MIN_CLUSTERS = 10
LABEL_JOB_TIMEOUT_MS = 180_000


class Clock:
    """Seconds of each named stage."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        start = time.monotonic()
        try:
            yield
        finally:
            self.seconds[name] = round(self.seconds.get(name, 0.0) + time.monotonic() - start, 1)


@pytest.fixture(scope='module')
def api(playwright: Any, live_url: str) -> Iterator[Any]:
    ctx = playwright.request.new_context(base_url=live_url, extra_http_headers=_auth_headers())
    yield ctx
    ctx.dispose()


def _stage_config(stage: str) -> RunConfig:
    cfg = run_config(os.environ)
    if cfg is None or cfg.stage != stage:
        pytest.skip(
            f'set OP_UI_ACCEPTANCE_STAGE={stage} (and OP_UI_ACCEPTANCE_RUN) to run this stage'
        )
    return cfg


@pytest.fixture
def prepare_config() -> RunConfig:
    return _stage_config('prepare')


@pytest.fixture
def apply_config() -> RunConfig:
    return _stage_config('apply')


# -- prepare -------------------------------------------------------------------------------


def _write_sheets(
    api: Any, prefix: str, cfg: RunConfig, clusters: list[dict[str, Any]]
) -> list[dict]:
    sheets = []
    for rank, card in enumerate(clusters, start=1):
        uid = card['cluster_uid']
        crops = cluster_crops(api, prefix, uid)
        cells = [
            (c['crop_id'], crop_image(api, prefix, c['crop_id'], MIN_CROP_PX, CELL_PX))
            for c in crops
        ]
        words = {k: v for k, v in (('level', cfg.level), ('subject', cfg.subject)) if v}
        tag = f'c{rank:02d}-{uid[:8]}'
        pages = build_sheets(tag, cells, {'cluster_uid': uid}, **words)
        for page in pages:
            write_sheet(cfg.run_dir, page)
        sheets.append(
            {
                'tag': tag,
                'cluster_uid': uid,
                'size': card['size'],
                'sheet_ids': [page.sheet_id for page in pages],
            }
        )
    return sheets


def test_prepare(prepare_config: RunConfig, api: Any, live_url: str) -> None:
    cfg, clock = prepare_config, Clock()
    files = sample_files(cfg)
    slug = f'ui-acc-{uuid.uuid4().hex[:8]}'
    with clock('create'):
        prefix = create_project(api, slug)
    prepared = False
    try:
        with clock('ingest'):
            uploaded = upload_photos(live_url, _auth_headers(), prefix, files)
            assert uploaded['failed'] == 0, uploaded
            boxes = wait_ingested(api, prefix, len(files) - uploaded['duplicates'])
        with clock('cluster'):
            seed_and_auto_label(api, prefix)
            listed, clusters_served_by = ensure_clusters(api, prefix)
        clusters = largest_clusters(listed, MAX_CLUSTERS)
        assert len(listed['items']) >= MIN_CLUSTERS, (
            f'{len(listed["items"])} clusters: fewer than {MIN_CLUSTERS}; '
            'run again with the larger sample manifest (setp2k.txt)'
        )
        with clock('sheets'):
            sheets = _write_sheets(api, prefix, cfg, clusters)
        save_state(
            cfg.run_dir,
            {
                'slug': slug,
                'prefix': prefix,
                'sheets': sheets,
                'prepare': {
                    'photos': len(files),
                    'photos_uploaded': uploaded['successful'],
                    'duplicates': uploaded['duplicates'],
                    'boxes': boxes,
                    'clusters': len(listed['items']),
                    'clusters_served_by': clusters_served_by,
                    'clusters_on_sheets': len(sheets),
                    'sheets': sum(len(s['sheet_ids']) for s in sheets),
                    'seconds': clock.seconds,
                },
            },
        )
        prepared = True
    finally:
        if not prepared and not cfg.keep_on_fail:
            delete_project(api, slug)
        elif not prepared:
            print(f'OP_UI_ACCEPTANCE_KEEP_ON_FAIL: project {slug} kept for diagnosis')


# -- apply: the clicks -----------------------------------------------------------------------


def _shot(page: Any, shots: Path, name: str) -> None:
    shoot_whole_page(page, str(shots / f'{name}.png'))


def _open_cluster(page: Any, live_url: str, slug: str, uid: str) -> None:
    page.goto(
        f'{live_url}/p/{slug}/workspace?view=clusters&scope=cluster:{uid}',
        wait_until='domcontentloaded',
    )
    expect(page.locator('[data-crop-id]').first).to_be_visible()
    expect(page.get_by_test_id('label-cluster')).to_be_enabled()


def _crop(page: Any, crop_id: str) -> Any:
    return page.locator(f'[data-crop-id="{crop_id}"]')


def _load_card(page: Any, crop_id: str) -> Any:
    """The card of a crop, scrolling the grid on until its page of cards is loaded."""
    cards, card = page.locator('[data-crop-id]'), _crop(page, crop_id)
    while card.count() == 0:
        loaded = cards.count()
        cards.last.scroll_into_view_if_needed()
        # a grid that has no more cards fails here, by the assertion's own timeout
        expect(cards.nth(loaded)).to_be_attached()
    return card


def _ignore_outliers(page: Any, crop_ids: tuple[str, ...], shots: Path, tag: str) -> None:
    n = len(crop_ids)
    for crop_id in crop_ids:
        _load_card(page, crop_id).click(modifiers=['ControlOrMeta'])
    expect(page.get_by_test_id('bulk-count')).to_have_text(f'{n} selected')
    _shot(page, shots, f'{tag}-1-outliers-selected')
    page.get_by_test_id('ignore-selected').click()
    dialog = page.get_by_role('dialog', name='Ignore matching items')
    expect(dialog.get_by_test_id('selection-count')).to_contain_text(re.compile(rf'change {n}\b'))
    dialog.get_by_role('button', name='Apply').click()
    expect(page.get_by_text(f'Ignored {n}.', exact=True).first).to_be_visible()


def _pick_class(page: Any, slug: str, exists: bool) -> None:
    picker = page.get_by_role('dialog', name='Search classes')
    picker.get_by_role('combobox', name='Search classes').fill(slug)
    if exists:
        row = picker.get_by_role('option').filter(
            has_text=re.compile(rf'(^|\s){re.escape(slug)}(\s|$)')
        )
        row.click()
    else:
        picker.get_by_test_id('class-picker-create').click()


def _label_cluster(page: Any, verdict: Verdict, exists: bool, shots: Path, tag: str) -> int:
    page.get_by_test_id('label-cluster').click()
    _pick_class(page, verdict.class_slug, exists)
    dialog = page.get_by_role('dialog', name='Label matching items')
    chosen = dialog.get_by_test_id('selection-class').locator('option:checked')
    expect(chosen).to_have_text(verdict.class_slug)
    count = dialog.get_by_test_id('selection-count')
    expect(count).to_contain_text(re.compile(r'change \d+'))
    asked = int(re.search(r'change (\d+)', count.inner_text()).group(1))  # type: ignore[union-attr]
    assert asked > 0, f'{tag}: the server counts nothing to label'
    dialog.get_by_test_id('open-next-after-label').set_checked(False)
    _shot(page, shots, f'{tag}-2-label-dialog')
    dialog.get_by_role('button', name='Apply').click()
    toast = page.get_by_text(re.compile(r'^Labeled \d+\.$')).first
    expect(toast).to_be_visible(timeout=LABEL_JOB_TIMEOUT_MS)
    labelled = int(re.search(r'\d+', toast.inner_text()).group(0))  # type: ignore[union-attr]
    assert labelled == asked, f'{tag}: the dry run said {asked}, the label changed {labelled}'
    return labelled


def _apply_verdict(
    page: Any,
    api: Any,
    live_url: str,
    state: dict[str, Any],
    sheet: dict[str, Any],
    verdict: Verdict,
    shots: Path,
) -> dict[str, Any]:
    slug, prefix, uid, tag = state['slug'], state['prefix'], sheet['cluster_uid'], sheet['tag']
    start = time.monotonic()
    _open_cluster(page, live_url, slug, uid)
    _shot(page, shots, f'{tag}-0-opened')
    if verdict.outlier_crop_ids:
        _ignore_outliers(page, verdict.outlier_crop_ids, shots, tag)
        _open_cluster(page, live_url, slug, uid)
        for crop_id in verdict.outlier_crop_ids:
            expect(_crop(page, crop_id)).to_have_count(0)
    exists = verdict.class_slug in registry(api, prefix)
    labelled = _label_cluster(page, verdict, exists, shots, tag)
    _open_cluster(page, live_url, slug, uid)
    _shot(page, shots, f'{tag}-3-labelled')
    assert validated_in_cluster(api, prefix, uid) == labelled, f'{tag}: validated count differs'
    return {
        'cluster': tag,
        'labelled': labelled,
        'outliers_excluded': len(verdict.outlier_crop_ids),
        'class_created': not exists,
        'split': verdict.split,
        'seconds': round(time.monotonic() - start, 1),
    }


# -- apply: training and clean-up --------------------------------------------------------------


def _train_and_use(
    api: Any, cfg: RunConfig, state: dict[str, Any], trained: list[dict[str, Any]], clock: Clock
) -> tuple[dict[str, Any], str]:
    """Holdout, export, training, promotion and one inference; the numbers and the served model name."""
    prefix = state['prefix']
    with clock('holdout_export'):
        refresh_near_duplicates(api, prefix)
        frozen = freeze_holdout(api, prefix)
        export_yolo(api, prefix)
    gpu = served_train_gpu(api, prefix, cfg)
    spec, dropped, reason = preflight_spec(
        api, prefix, train_spec(cfg, [c['class_id'] for c in trained], gpu)
    )
    trained_names = [c['class_name'] for c in trained if c['class_id'] in spec['include_classes']]
    with clock('train'):
        done = train(api, prefix, spec, cfg.train_timeout_s)
    started = time.monotonic()
    with clock('promote'):
        model = promote(api, prefix, done['job_id'], f'acc_{state["slug"].replace("-", "_")}')
    state['model'] = model
    save_state(cfg.run_dir, state)
    with clock('infer'):
        photos = holdout_photos(api, prefix)
        detections = detections_on(api, cfg.base_url, model, photos)
    served_names = served_class_names(api, prefix, model)
    return (
        {
            'train_gpu': gpu,
            'classes_dropped_for_split_coverage': dropped,
            'split_coverage_reason': reason,
            'model_class_names_checked': check_model_class_names(served_names, trained_names),
            'holdout_frozen': frozen.get('n_frozen'),
            'held_out_photos': len(photos),
            'held_out_detections': detections,
            'promote_seconds': round(time.monotonic() - started, 1),
        },
        model,
    )


def _trainable(
    api: Any, prefix: str, names: set[str]
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    """The labeled classes the trainer will take (the most spread over photos first), every
    labeled class's validated count and the classes whose objects sit on too few photos."""
    coverage, min_photos = class_photo_spread(api, prefix)
    return trainable_classes(registry(api, prefix), names, coverage, min_photos)


def _verdicts(cfg: RunConfig, state: dict[str, Any]) -> list[tuple[dict[str, Any], Verdict]]:
    found = []
    for sheet in state['sheets']:
        verdict = read_verdict(cfg.run_dir, sheet['sheet_ids'])
        if verdict is not None:
            found.append((sheet, verdict))
    if not found:
        pytest.fail(f'no verdicts in {cfg.run_dir / "verdicts"}: the judge step has not run')
    return found


def test_apply(
    apply_config: RunConfig, api: Any, live_url: str, request: pytest.FixtureRequest
) -> None:
    cfg, clock = apply_config, Clock()
    state = load_state(cfg.run_dir)
    verdicts = _verdicts(cfg, state)
    page = request.getfixturevalue('page')
    page.set_default_timeout(ACTION_TIMEOUT_MS)
    page_errors: list[str] = []
    page.on('pageerror', lambda exc: page_errors.append(str(exc)))
    shots = cfg.run_dir / 'shots'
    shots.mkdir(parents=True, exist_ok=True)
    prefix, slug = state['prefix'], state['slug']
    report: dict[str, Any] = {**state['prepare'], 'verdicts': len(verdicts)}
    failed = True
    try:
        known = set(registry(api, prefix))
        with clock('clicks'):
            applied = [_apply_verdict(page, api, live_url, state, s, v, shots) for s, v in verdicts]
        # The classes the clicks labeled, by name: a class the registry already held (a workspace
        # seeds the detector's classes) is trained like one the run created.
        labelled = {v.class_slug for _, v in verdicts}
        created = labelled - known
        trained, validated, concentrated = _trainable(api, prefix, labelled)
        report.update(
            clusters_labelled_by_clicks=len(applied),
            classes_created=len(created),
            clusters_split_by_verdict=sum(1 for a in applied if a['split']),
            outliers_excluded=sum(a['outliers_excluded'] for a in applied),
            crops_labelled=sum(a['labelled'] for a in applied),
            validated_per_labelled_class=sorted(validated.values(), reverse=True),
            classes_trained=len(trained),
            classes_too_concentrated=concentrated,
        )
        assert not page_errors, f'page errors during the clicks: {page_errors[:3]}'
        assert trained, (
            'no labeled class reaches the trainer floor; validated counts: '
            f'{validated}; classes on too few photos for a training and a validation split: '
            f'{concentrated}'
        )
        used, _ = _train_and_use(api, cfg, state, trained, clock)
        report.update(used)
        report['training_seconds'] = clock.seconds['train']
        failed = False
    finally:
        if failed and cfg.keep_on_fail:
            report['kept_project'] = slug
        report['seconds'] = {**state['prepare']['seconds'], **clock.seconds}
        (cfg.run_dir / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
        with clock('cleanup'):
            if state.get('model'):
                delete_model(api, prefix, state['model'])
            if failed and cfg.keep_on_fail:
                print(f'OP_UI_ACCEPTANCE_KEEP_ON_FAIL: project {slug} kept for diagnosis')
            else:
                delete_project(api, slug)
    assert report['held_out_photos'] > 0, 'the holdout served no photo to read the model on'

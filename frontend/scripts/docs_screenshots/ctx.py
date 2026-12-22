"""What a capture state needs: the target, the project it reads from, the
fixed public-sample projects, and a settle wait."""

from __future__ import annotations

import contextlib
import json
import os
import urllib.request

from docs_screenshots import signin


def api_get(base: str, path: str) -> dict:
    """A plain GET against the API (used only to look up ids for the states)."""
    base = base.rstrip('/')
    req = urllib.request.Request(base + path, headers=signin.live_auth.sign_in_headers(base))
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


class Ctx:
    """What a state function needs: the target, the projects to read from and the slugs declared
    public."""

    def __init__(
        self,
        base: str,
        project: str,
        import_project: str,
        public: frozenset[str],
    ) -> None:
        self.base = base.rstrip('/')
        self.project = project
        self.import_project = import_project
        self.public = public

    def url(self, path: str) -> str:
        return f'{self.base}/p/{self.project}{path}'

    def api(self, path: str) -> dict:
        return api_get(self.base, f'/curation/projects/{self.project}{path}')


def clusters(base: str, project: str) -> list[dict]:
    """The first page of a project's clusters, as the Workspace lists them."""
    return api_get(base, f'/curation/projects/{project}/clusters?page_size=100')['items']


def open_cluster(page, base: str, project: str, uid: str) -> None:
    """One cluster in the Workspace's Clusters view."""
    page.goto(
        f'{base}/p/{project}/workspace?view=clusters&scope=cluster:{uid}',
        wait_until='domcontentloaded',
        timeout=30_000,
    )
    page.wait_for_selector("[data-testid='cluster-scope-header']", timeout=20_000)
    _settle(page, 2500)


def open_reprocess(page, scopes: tuple[int, ...]) -> None:
    """The Reprocess dialog over the first crops of the open cluster, with its dry-run counts. At
    most twelve: over 20 the server runs detection as a background job and asks for one scope at a
    time, which is a different dialog."""
    cards = page.locator("button[aria-pressed][aria-label^='Select crop']")
    cards.nth(0).click()
    cards.nth(min(cards.count(), 12) - 1).click(modifiers=['Shift'])  # a range, anchor to here
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('reprocess-open').click()
    dialog = "[role='dialog'][aria-label='Reprocess']"
    page.wait_for_selector(dialog, timeout=10_000)
    for scope in scopes:  # choosing scopes only enables the dry-run button
        page.locator(f'{dialog} input[type=checkbox]').nth(scope).check()
    page.get_by_role('button', name='Check what would run').click()
    page.wait_for_selector("[data-testid='reprocess-dry-run']", timeout=30_000)
    _settle(page, 800)


def _settle(page, ms: int = 1500) -> None:
    with contextlib.suppress(Exception):
        page.wait_for_load_state('networkidle', timeout=10_000)
    page.wait_for_timeout(ms)


# The throwaway public projects docs_screenshots/seed.py creates on an isolated stack.
MAIN_PROJECT = 'coco-sample'  # the 200-image COCO sample, class-labelled
VEHICLES_PROJECT = 'coco-vehicles'  # COCO cars with a wheel region profile and worker-made boxes
IMPORT_PROJECT = 'coco-import'  # the labeled-dataset import fixture, imported
EDITORS_PROJECT = 'coco-editors'  # holds the editable prompt pack and region profile
VLM_OFF_PROJECT = 'coco-vlm-off'  # VLM explicitly off, no run yet
SEEDED_PROJECTS = (MAIN_PROJECT, VEHICLES_PROJECT, IMPORT_PROJECT, EDITORS_PROJECT, VLM_OFF_PROJECT)
PACK_NAME = 'docs_pack'
PROFILE_NAME = 'docs_wheels'
VEHICLES_PROFILE = 'coco_vehicle_wheels'
# Server path of the dataset the import wizard previews. Unset, the wizard previews the dataset the
# import project already imported.
IMPORT_PREVIEW_PATH = os.environ.get('IMPORT_PREVIEW_PATH', '')

SHARE_OWNER = os.environ.get('SHARE_OWNER_PROJECT', 'model-demo-owner')
SHARE_CONSUMER = os.environ.get('SHARE_CONSUMER_PROJECT', 'model-demo-consumer')
SHARE_MODEL = os.environ.get('SHARE_MODEL', 'model-demo-owner__model_demo_car')


# LIFE_PROJECT is a throwaway `cwlife-<epoch>-x` project (see states_region_embedding.py).
LIFE_PROJECT = os.environ.get('LIFE_PROJECT', '')


def _life() -> str:
    if not LIFE_PROJECT.startswith('cwlife-'):
        raise RuntimeError('set LIFE_PROJECT to the throwaway cwlife-<epoch>-x project')
    return LIFE_PROJECT


# Throwaway cwlife-* projects docs_screenshot_fixtures.py creates (see states_ingest.py).
BULK_RUN_PROJECT = os.environ.get('BULK_RUN_PROJECT', '')
BULK_FAIL_PROJECT = os.environ.get('BULK_FAIL_PROJECT', '')


def _cwlife(slug: str) -> str:
    if not slug.startswith('cwlife-'):
        raise RuntimeError(
            f'{slug!r} is not a throwaway cwlife-* project (set it from the fixtures output)'
        )
    return slug

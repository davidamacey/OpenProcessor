"""Fixtures + the safety guard for the live verification suite.

Nothing in this package may run against anything but the disposable
harness. The guard below is the first fixture every test depends on: it
refuses to run when the API endpoint looks like a real deployment.

Run the suite with::

    docker compose -p op-live-verify -f docker/test/compose.yml up -d --wait
    python -m pytest tests/live -q --no-cov -m live
    docker compose -p op-live-verify -f docker/test/compose.yml down -v --remove-orphans
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx
import pytest
import yaml

from ._run import run_logged
from ._totals import KnownTotalsClient


if TYPE_CHECKING:
    import subprocess


REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / 'docker' / 'test' / 'compose.yml'


def compose_overlay_names(env: Mapping[str, str]) -> list[str]:
    """The overlay file names ``VERIFY_COMPOSE_OVERLAYS`` lists (comma separated)."""
    return [n for n in (n.strip() for n in env.get('VERIFY_COMPOSE_OVERLAYS', '').split(',')) if n]


def _overlay_files(env: Mapping[str, str]) -> list[Path]:
    """The overlay files ``VERIFY_COMPOSE_OVERLAYS`` names, each checked to be a file of docker/test."""
    overlays = []
    for name in compose_overlay_names(env):
        overlay = COMPOSE_FILE.parent / name
        if overlay.parent != COMPOSE_FILE.parent or not overlay.is_file():
            msg = f'VERIFY_COMPOSE_OVERLAYS names {name!r}, which is not a file of docker/test'
            raise ValueError(msg)
        overlays.append(overlay)
    return overlays


def compose_file_args(env: Mapping[str, str]) -> list[str]:
    """``-f`` arguments for every compose call: the base file, the built-image overlay when
    ``OP_TEST_IMAGE_TAG`` is set, then each file named in ``VERIFY_COMPOSE_OVERLAYS`` (comma
    separated, names inside ``docker/test``, e.g. ``compose.s3.yml``).

    A stack started with an overlay (the S3 settings of ``compose.s3.yml``) loses it on the first
    recreate that names fewer files, so the test process takes the list from the one variable that
    the person (or script) starting the stack sets, and every call carries it."""
    files = [COMPOSE_FILE]
    if env.get('OP_TEST_IMAGE_TAG'):
        files.append(COMPOSE_FILE.parent / 'compose.built.yml')
    files.extend(_overlay_files(env))
    return [arg for f in files for arg in ('-f', str(f))]


def compose_profile_args(env: Mapping[str, str]) -> list[str]:
    """``--profile`` arguments for every profile a service of a named overlay declares itself.

    An overlay's own profiled services belong to the stack it describes (``minio`` and the one-shot
    ``store-bucket-setup`` of the S3 overlays, profile ``s3test``), and the stack is started with
    that profile. Compose drops a service whose profiles are all inactive from the project, and a
    started service that ``depends_on`` it then makes every call fail as an invalid project
    (https://docs.docker.com/compose/how-tos/profiles/), so each call names the same profiles
    the start did. Profiles of the base file (``region-worker``) stay opt-in."""
    profiles: list[str] = []
    for overlay in _overlay_files(env):
        services = (yaml.safe_load(overlay.read_text(encoding='utf-8')) or {}).get('services') or {}
        for service in services.values():
            for profile in (service or {}).get('profiles') or ():
                if profile not in profiles:
                    profiles.append(profile)
    return [arg for p in profiles for arg in ('--profile', p)]


# Global compose options (files, then profiles) that precede the subcommand of every call.
COMPOSE_ARGS = [*compose_file_args(os.environ), *compose_profile_args(os.environ)]
# Overridable so a second harness (own project + container prefix) can run beside
# another one without sharing fixed container names.
COMPOSE_PROJECT = os.environ.get('VERIFY_COMPOSE_PROJECT', 'op-live-verify')
# The host side of the harness's /verify-data mount: compose.yml reads the same variable, so each
# stack of a sharded run (scripts/dev/live_shards.sh) has its own directory. A relative value is
# relative to docker/test, as compose resolves it.
VERIFY_DATA_DIR = (COMPOSE_FILE.parent / os.environ.get('VERIFY_DATA_DIR', 'verify-data')).resolve()

API_URL = os.environ.get('VERIFY_API_URL', 'http://localhost:14701')
FAKE_VLM_URL = os.environ.get('VERIFY_FAKE_VLM_URL', 'http://localhost:14704')

# The curation prefix is fixed.
API_PREFIX = os.environ.get('VERIFY_API_PREFIX', '/curation')
# Every curation route lives under the project prefix.
PROJECT_SLUG = os.environ.get('VERIFY_PROJECT', 'default')
PROJECT_PREFIX = f'{API_PREFIX}/projects/{PROJECT_SLUG}'
# The only curation routes outside a project.
_GLOBAL_PATHS = ('/projects', '/health', '/events')
# Items, boxes, classes, configs and settings live in PostgreSQL; the tests read them through the
# API (``_record.py`` and ``_ingest_support.py`` read the record where no route serves a fact).

# Ports a real deployment on this host is known to use. Hitting any of
# them means the harness is mis-wired and must not be written to.
FORBIDDEN_PORTS = {4600, 4601, 4602, 4603, 4604, 4605, 4606, 4607, 4608, 9200}

# Seeded cohorts (see scripts/curation/seed_live_harness.py::COHORTS).
CLASS_NAMES = ('box', 'envelope', 'tube', 'crate', 'pallet', 'drum', 'sack', 'canister')
REGION_CLUSTER_ID = 1
FP_REGION_CLUSTER_ID = -100
# Classes are addressed by name; the registry hands out the ids (the region class is seeded first,
# so a name's position in CLASS_NAMES is not its id). The `class_ids` fixture maps name -> id.
MERGE_SOURCE_CLASS = CLASS_NAMES[7]
MERGE_TARGET_CLASS = CLASS_NAMES[6]
FROZEN_CLASS = CLASS_NAMES[2]


def compose(
    *args: str,
    stdin: str | None = None,
    check: bool = True,
    timeout: int = 300,
    extra_files: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a docker compose subcommand against the harness project.

    ``extra_files`` are overlays added after the harness's own files (the scale overlay of
    ``_scale.py``). A failure raises an error whose message carries the command and its stderr.
    """
    files = [arg for f in extra_files for arg in ('-f', str(f))]
    return run_logged(
        ['docker', 'compose', '-p', COMPOSE_PROJECT, *COMPOSE_ARGS, *files, *args],
        stdin=stdin, check=check, timeout=timeout, cwd=REPO_ROOT, env=env,
    )  # fmt: skip


def docker_ps_snapshot() -> str:
    """Stable, sorted `docker ps` view of this harness's project, to prove the GPU arbiter no-ops.

    Scoped to the compose project: other stacks on a shared host start and stop containers at any
    time, which is not the arbiter's doing.
    """
    proc = run_logged(
        [
            'docker',
            'ps',
            '--filter',
            f'label=com.docker.compose.project={COMPOSE_PROJECT}',
            '--format',
            '{{.Names}}\t{{.Status}}\t{{.Image}}',
        ],
        timeout=60,
    )
    # Status carries an uptime counter ("Up 3 minutes") which ticks on its
    # own; strip it so the comparison is about container membership, which
    # is what a container-stopping arbiter would change.
    names = sorted(line.split('\t')[0] for line in proc.stdout.splitlines() if line.strip())
    return '\n'.join(names)


def wait_for_state(
    fetch: Any,
    done: Any,
    *,
    timeout: float = 120.0,
    interval: float = 1.0,
) -> Any:
    """Poll ``fetch()`` until ``done(state)`` holds; return the last state.

    Returns the final (possibly still-not-done) state rather than raising,
    so the caller's assertion can show what it actually saw.
    """
    deadline = time.monotonic() + timeout
    state = fetch()
    while time.monotonic() < deadline:
        if done(state):
            return state
        time.sleep(interval)
        state = fetch()
    return state


def request_when_free(
    send: Any,
    *,
    busy: str,
    on_active: Any = None,
    timeout: float = 120.0,
    interval: float = 2.0,
) -> Any:
    """Send a request, and send it again while the API answers ``409`` with error ``busy``.

    A route that shares an exclusivity group with background work (a class merge behind a rename's
    projection sync) or that refuses while a worker drains (``project_busy``: "retry") is answered
    409 until that work ends. ``on_active`` is called with the ``active_job_id`` the answer names,
    to wait on that served job. Returns the last response at the deadline, busy or not, so the
    caller's assertion shows what it saw.
    """

    def is_busy(resp: Any) -> bool:
        if resp.status_code != 409:
            return False
        detail = resp.json().get('detail')
        return isinstance(detail, dict) and detail.get('error') == busy

    def attempt() -> Any:
        resp = send()
        if on_active is not None and is_busy(resp):
            active = resp.json()['detail'].get('active_job_id')
            if active:
                on_active(active)
        return resp

    return wait_for_state(
        attempt, lambda resp: not is_busy(resp), timeout=timeout, interval=interval
    )


def wait_until(predicate: Any, *, timeout: float = 60.0, interval: float = 0.5) -> Any:
    """Poll ``predicate`` until it returns something truthy."""
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    return last


JOB_TERMINAL = ('completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted')


def wait_job(
    api_client: Any,
    job_id: str,
    *,
    timeout: float = 120.0,
    prefix: str = '',
    through_maintenance: bool = False,
) -> dict[str, Any]:
    """Poll ``GET /jobs/{job_id}`` until the job is terminal; return its last view.

    ``api_client`` adds the project prefix itself; a raw client names its project in ``prefix``.

    A job route answers 202 with a queued job; the worker finishes it afterwards. Returns the last
    view even when the deadline passes, so the caller's assertion shows what it saw.

    A restore holds the install ``offline`` while it swaps databases, and the front answers every route but a few
    with the documented ``503`` (error ``maintenance``). ``through_maintenance`` keeps asking through that answer;
    the job is read again when the swap is done (the restore writes its own row into the database it brings in).
    """

    def fetch() -> dict[str, Any]:
        resp = api_client.get(f'{prefix}/jobs/{job_id}')
        if through_maintenance and resp.status_code == 503 and 'maintenance' in resp.text:
            return {'status': 'in_maintenance'}
        assert resp.status_code == 200, resp.text
        return resp.json()

    job = wait_for_state(fetch, lambda job: job['status'] in JOB_TERMINAL, timeout=timeout)
    if job['status'] == 'queued':
        pytest.fail(
            f'job {job_id} still queued after {timeout:.0f} s; {worker_states_note()}\n{job}',
            pytrace=False,
        )
    return job


def worker_states_note() -> str:
    """Compose state of the services that run jobs, for a failure message (one call, never per poll)."""
    from tests.live._heal import STACK_SERVICES, service_table

    try:
        from tests.live._compose import service_states

        return 'worker services:\n' + service_table(service_states(), STACK_SERVICES)
    except Exception as exc:
        return f'worker services unknown ({type(exc).__name__}: {exc})'


def all_crops(api: Any, prefix: str, *, page: int = 200, **params: Any) -> list[dict[str, Any]]:
    """Every crop ``GET {prefix}/crops`` lists for ``params``, following the cursor."""
    crops: list[dict[str, Any]] = []
    cursor = None
    while True:
        query = {**params, 'limit': page, **({'cursor': cursor} if cursor else {})}
        resp = api.get(f'{prefix}/crops', params=query)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        crops.extend(body['crops'])
        cursor = body['next_cursor']
        if cursor is None:
            return crops


def probe_vlm_endpoint(api: Any, name: str) -> None:
    """Record a successful probe of ``name`` against the harness VLM.

    A VLM job runs only while an endpoint's latest probe is ok (``vlm_available``); a forced
    activation records none (docs/design/curation_api_contract.md, VLM endpoints: ``force`` bypasses
    ``vlm_not_probed`` only).
    """
    probed = api.post(f'{API_PREFIX}/vlm/endpoints/{name}/probe')
    assert probed.status_code == 200, probed.text
    assert probed.json()['ok'] is True, probed.text


# 120 s failed the classes freeze and merge in three gate runs under host load 8-19 (they pass alone).
NEAR_DUPLICATES_SETTLE_S = 360.0


def run_near_duplicates(api: Any, prefix: str = PROJECT_PREFIX) -> None:
    """Build the image- then item-level near-duplicate groups and wait until neither is stale.

    The first holdout freeze needs a current item-level run, and the item level takes its scope
    from a current image run (docs/design/curation_api_contract.md, "Near-duplicates"). A run is
    followed by a projection-sync job in the same exclusivity group, so the next start waits for
    the active job (409 ``job_busy`` names it) instead of racing it.
    """

    def wait(job_id: str) -> dict[str, Any]:
        def fetch() -> dict[str, Any]:
            resp = api.get(f'{prefix}/jobs/{job_id}')
            assert resp.status_code == 200, resp.text
            return resp.json()

        return wait_for_state(fetch, lambda j: j['status'] in JOB_TERMINAL, timeout=180.0)

    for level in ('image', 'item'):
        started = request_when_free(
            lambda level=level: api.post(
                f'{prefix}/near_duplicates/runs', json={'level': level, 'mode': 'full'}
            ),
            busy='job_busy',
            on_active=wait,
            timeout=600.0,
            interval=1.0,
        )
        assert started.status_code == 202, started.text
        job = wait(started.json()['job_id'])
        assert job['status'] == 'completed', job

    def settled() -> bool:
        status = api.get(f'{prefix}/near_duplicates/status').json()
        return all(not lv['stale_reasons'] for lv in status['levels'])

    assert wait_until(settled, timeout=NEAR_DUPLICATES_SETTLE_S), api.get(
        f'{prefix}/near_duplicates/status'
    ).text


def create_project(
    api: Any, slug: str, display_name: str, *, kind: str | None = None, timeout: float = 180.0
) -> None:
    """Create a project (of ``kind``, else the route's default) and wait until it is ``active``.

    ``POST /projects`` claims the slug and answers 202 with the ``building`` record and the
    ``job_id`` of the create job (docs/design/curation_api_contract.md, "Create and clone").
    """
    body = {'slug': slug, 'display_name': display_name, **({'kind': kind} if kind else {})}
    created = api.post(f'{API_PREFIX}/projects', json=body)
    assert created.status_code == 202, created.text
    job_id = created.json()['job_id']

    def fetch() -> dict[str, Any]:
        resp = api.get(f'{API_PREFIX}/jobs/{job_id}')
        assert resp.status_code == 200, resp.text
        return resp.json()

    job = wait_for_state(fetch, lambda j: j['status'] in JOB_TERMINAL, timeout=timeout)
    assert job['status'] == 'completed', job
    listed = api.get(f'{API_PREFIX}/projects').json()['projects']
    assert next(p for p in listed if p['slug'] == slug)['status'] == 'active', listed
    turn_features_on(api, slug)
    activate_harness_region_profile(api, slug)


HARNESS_REGION_PROFILE = REPO_ROOT / 'docker' / 'test' / 'region_profile.json'


def activate_harness_region_profile(api: Any, slug: str) -> None:
    """Store and activate the harness region profile (``docker/test/region_profile.json``) in the project: the region
    routes 409 without an active region profile and the text routes need a text-bearing one. It is the project's own
    document, as the environment's profile no longer exists (plan 25 card E9a)."""
    url = f'{API_PREFIX}/projects/{slug}/region_profiles'
    raw = json.loads(HARNESS_REGION_PROFILE.read_text(encoding='utf-8'))
    name = raw['name']
    body = {k: v for k, v in raw.items() if k != 'name' and not k.startswith('_')}
    created = api.post(url, json={'name': name, 'body': body})
    assert created.status_code in {201, 409}, created.text
    current = api.get(f'{url}/active')
    current.raise_for_status()
    held = current.json()['active']
    if held is not None and held['name'] == name:
        return
    activated = api.post(f'{url}/{name}/activate', json={'expected_active': held})
    assert activated.status_code == 200, activated.text


def turn_features_on(api: Any, slug: str) -> None:
    """Three write endpoints are off for a new project; without this the harness would "exercise" them and only
    ever see 400. They are a project's features (plan 25 card E8), not environment variables."""
    url = f'{API_PREFIX}/projects/{slug}/settings/features'
    current = api.get(url)
    assert current.status_code == 200, current.text
    changed = api.patch(
        url,
        json={
            'expected_revision': current.json()['revision'],
            'scores': 'on',
            'select_diverse': True,
            'viz_projection': True,
        },
    )
    assert changed.status_code == 200, changed.text


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        'markers',
        'live_s3: live tests that need the S3 overlays of docker/test (compose.s3.yml, and for the bucket '
        'store compose.store-s3.yml); set by tests/live/conftest.py from _classes.NEEDS_S3_OVERLAY; tier '
        "py-live-s3 selects them with live_direct, tier py-live runs -m 'live and not live_s3 and not live_direct'",
    )
    config.addinivalue_line(
        'markers',
        'live_direct: live tests of direct upload into the bucket store (OP_UPLOAD_DIRECT=true, a public S3 '
        'address); set by tests/live/conftest.py from _classes.NEEDS_DIRECT_UPLOAD; run by tier py-live-s3',
    )
    config.addinivalue_line(
        'markers',
        'live_burn: live tests that burn video in media-transcode-worker on a card and read video set V '
        '(VIDEO_SET_V_ROOT); set by tests/live/conftest.py from _classes.NEEDS_MEDIA_GPU; run by tier py-live-burn '
        '(docker/test/compose.media-gpu.yml), deselected from py-live and py-live-serial',
    )
    config.addinivalue_line(
        'markers',
        'live_engine: live tests of the shared service on the real frame engine (docker/test/compose.real-engine.yml); '
        'set by tests/live/conftest.py from _classes.NEEDS_REAL_ENGINE; run by tier py-gpu, deselected elsewhere',
    )


@pytest.hookimpl(specname='pytest_collection_modifyitems')
def pytest_deselect_real_engine_tests(config: pytest.Config, items: list[pytest.Item]) -> None:
    """A run that does not name ``live_engine`` runs on the stub engine: its real-engine tests are
    deselected. A second hook of its own, after the one that sets the markers."""
    from _tiers import deselect_unless_asked

    deselect_unless_asked(config, items, 'live_engine')


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every live test whose module is not classified isolated ``live_serial``, the modules that
    need an S3 stack ``live_s3`` or ``live_direct``, and those that need a card in the media worker ``live_burn``.

    ``-m 'live and not live_serial'`` is the part that may run on several xdist workers; see
    ``_classes.py``. Runs first so the ``-m`` expression sees the markers. A module that needs a stack
    the run lacks is deselected by its tier's expression, never skipped. The modules that leave the stack
    scaled go last (``ON_SCALE_OVERLAY``).
    """
    from tests.live._classes import (
        ISOLATED,
        NEEDS_DIRECT_UPLOAD,
        NEEDS_MEDIA_GPU,
        NEEDS_REAL_ENGINE,
        NEEDS_S3_OVERLAY,
        ON_SCALE_OVERLAY,
    )

    live_dir = Path(__file__).parent
    for item in items:
        if item.path.parent == live_dir and item.path.stem not in ISOLATED:
            item.add_marker(pytest.mark.live_serial)
        if item.path.stem in NEEDS_S3_OVERLAY:
            item.add_marker(pytest.mark.live_s3)
        if item.path.stem in NEEDS_DIRECT_UPLOAD:
            item.add_marker(pytest.mark.live_direct)
        if item.path.stem in NEEDS_MEDIA_GPU:
            item.add_marker(pytest.mark.live_burn)
        if item.path.stem in NEEDS_REAL_ENGINE:
            item.add_marker(pytest.mark.live_engine)

    def on_the_overlay(item: pytest.Item) -> int:
        if item.path.parent != live_dir or item.path.stem not in ON_SCALE_OVERLAY:
            return 0
        return 1 + ON_SCALE_OVERLAY.index(item.path.stem)

    items.sort(key=on_the_overlay)  # stable: every other test keeps its place


@pytest.fixture(scope='session', autouse=True)
def harness_safety_guard() -> None:
    """Refuse to touch anything that is not the disposable harness."""
    parsed = urlparse(API_URL)
    if parsed.hostname not in ('localhost', '127.0.0.1'):
        pytest.exit(f'live suite refuses a non-local api host: {API_URL}', returncode=3)
    if parsed.port in FORBIDDEN_PORTS:
        pytest.exit(
            f'live suite refuses api port {parsed.port} — that band belongs '
            f'to a real deployment, not the harness ({API_URL})',
            returncode=3,
        )
    if not (14700 <= int(parsed.port or 0) <= 14799):
        pytest.exit(
            f'live suite expects the harness api on a 147xx port, got {API_URL}',
            returncode=3,
        )


@pytest.fixture(scope='session', autouse=True)
def engine_normal_for_the_run(harness_safety_guard: None) -> Any:
    """A run that died inside ``engine_refuses`` must not leave the engine refusing for this one."""
    from tests.live._engine import engine_normal

    engine_normal()
    yield
    engine_normal()


@pytest.fixture(scope='session', autouse=True)
def stack_restored_after_scale_overlay(harness_safety_guard: None) -> Any:
    """A run that used the scale overlay leaves the stack unscaled for the next run on it."""
    yield
    from tests.live._scale import restore_base_stack  # circular at import time

    restore_base_stack()


@pytest.fixture(autouse=True)
def stack_healthy_around_stack_acting_tests(request: pytest.FixtureRequest) -> Iterator[None]:
    """A stack-acting test starts and ends on a healthy stack, or the session ends (return code 4)."""
    from tests.live._classes import STACK_ACTING
    from tests.live._heal import require_healthy_stack

    if request.module.__name__.rsplit('.', 1)[-1] not in STACK_ACTING:
        yield
        return
    require_healthy_stack(where=f'before {request.node.nodeid}')
    yield
    require_healthy_stack(where=f'after {request.node.nodeid}')


_LIVE_AUTH = REPO_ROOT / 'frontend' / 'e2e' / 'fixtures' / 'live_auth.py'


@lru_cache(maxsize=1)
def _live_auth() -> Any:
    """The one sign-in reader of every live tool (``frontend/e2e/fixtures/live_auth.py``, standard library
    only), loaded by path: ``frontend/e2e`` is not a package of this suite."""
    spec = importlib.util.spec_from_file_location('live_auth', _LIVE_AUTH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def live_sign_in_headers() -> dict[str, str]:
    """The credential every live client sends: the owner's key (``OP_API_KEY``), else the session the
    gate's bootstrap row made (``OP_LIVE_SESSION_FILE``), else a sign-in once with ``OP_LIVE_OWNER_EMAIL`` and
    the password in ``OP_LIVE_OWNER_PASSWORD_FILE`` (``live_auth.sign_in_headers``). Made once per run;
    callers copy it. A harness with no login at all stops the run: every route needs a person."""
    auth = _live_auth()
    try:
        headers: dict[str, str] = auth.sign_in_headers(API_URL)
    except auth.LiveAuthError as exc:
        pytest.exit(f'the live harness could not sign in as the owner: {exc}', returncode=3)
    if not headers:
        pytest.exit(
            'the live harness signs in as the owner: set OP_API_KEY, OP_LIVE_SESSION_FILE or '
            'OP_LIVE_OWNER_EMAIL with OP_LIVE_OWNER_PASSWORD_FILE (see docker/test/README.md)',
            returncode=3,
        )
    return headers


def signed_in_client() -> httpx.Client:
    """An HTTP client bound to the harness API (synchronous by design), signed in as the owner."""
    return KnownTotalsClient(base_url=API_URL, timeout=180.0, headers=live_sign_in_headers())


@pytest.fixture(scope='session')
def api(harness_safety_guard: None) -> Any:
    """The session's client of the harness API, signed in as the owner (:func:`signed_in_client`)."""
    with signed_in_client() as client:
        try:
            client.get('/live').raise_for_status()
        except Exception as exc:
            pytest.exit(f'harness API not reachable at {API_URL}: {exc}', returncode=3)
        yield client


@pytest.fixture(scope='session')
def fake_vlm(harness_safety_guard: None) -> Any:
    with httpx.Client(base_url=FAKE_VLM_URL, timeout=30.0) as client:
        client.post('/__reset')
        yield client
        client.post('/__reset')


def _seed_harness(api: Any) -> dict[str, Any]:
    """Wipe + reseed the harness, inside the API container.

    Running the seeder in-container (rather than from the host) keeps a
    single source of truth for every configured path: the photo rows record
    exactly the ``image_path`` the API will later resolve, and the class
    registry is written to the same file the API reads.
    """
    proc = compose(
        'exec',
        '-T',
        'api',
        'python3',
        '/app/scripts/curation/seed_live_harness.py',
        '--wipe',
        check=False,
        timeout=900,
    )
    if proc.returncode != 0:
        pytest.exit(
            f'seeding failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}',
            returncode=3,
        )
    # Imported here: _ingest_support imports this module, so a top-level import would be a cycle.
    from ._ingest_support import wait_for_rows

    count = wait_for_rows(PROJECT_SLUG, 'items', 400, timeout_s=30.0)
    # A probe request after seeding makes sure the API has read the seeded registry before the
    # first assertion-bearing call.
    api.get(f'{PROJECT_PREFIX}/classes').raise_for_status()
    turn_features_on(api, PROJECT_SLUG)
    activate_harness_region_profile(api, PROJECT_SLUG)
    # A project calls no VLM until it activates one; the harness VLM is the `env` endpoint
    # (OP_VLM_URL in docker/test/compose.yml). The wipe resets the project's record and the data mount, not
    # the activation stored in PostgreSQL, so a later session sends the activation it read.
    current = api.get(f'{PROJECT_PREFIX}/vlm/endpoints/active')
    current.raise_for_status()
    activated = api.post(
        f'{PROJECT_PREFIX}/vlm/endpoints/env/activate',
        json={
            'force': True,
            'acknowledge_external': True,
            'expected_active': current.json()['active'],
        },
    )
    assert activated.status_code == 200, activated.text
    probe_vlm_endpoint(api, 'env')
    return {'items': count, 'stdout': proc.stdout}


@pytest.fixture(scope='session', autouse=True)
def seeded(api: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Wipe + reseed the harness once per run, also when pytest-xdist runs several workers.

    A session fixture runs once in every xdist worker, and a second wipe would delete what the
    others already use. The first worker to take the lock seeds and records the answer; the others
    wait for the lock and read it (the recipe of
    https://pytest-xdist.readthedocs.io/en/stable/how-to.html, "Making session-scoped fixtures
    execute only once", with the standard library's ``fcntl`` instead of a lock package).
    """
    if os.environ.get('PYTEST_XDIST_WORKER') is None:
        return _seed_harness(api)
    shared = tmp_path_factory.getbasetemp().parent
    with (shared / 'seeded.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = shared / 'seeded.json'
        if done.exists():
            return json.loads(done.read_text())
        result = _seed_harness(api)
        done.write_text(json.dumps(result))
        return result


@pytest.fixture(scope='session')
def api_client(api: Any) -> Any:
    """Prefix-aware helper: ``api_client.get('/crops')`` hits
    ``{PROJECT_PREFIX}/crops``; the global routes stay at ``{API_PREFIX}``."""

    class _Prefixed:
        def __getattr__(self, name: str) -> Any:
            method = getattr(api, name)

            def call(path: str, *args: Any, **kwargs: Any) -> Any:
                is_global = path.split('?', 1)[0] in _GLOBAL_PATHS or path.startswith('/projects/')
                return method(
                    f'{API_PREFIX if is_global else PROJECT_PREFIX}{path}', *args, **kwargs
                )

            return call

    return _Prefixed()


@pytest.fixture(scope='session')
def class_ids(api_client: Any) -> dict[str, int]:
    """Registry class name -> id, read through the API after the seed."""
    resp = api_client.get('/classes')
    resp.raise_for_status()
    return {c['class_name']: c['class_id'] for c in resp.json()['classes']}


@pytest.fixture
def own_registry(api: Any) -> Iterator[Any]:
    """A client for a project created for this test, so its class registry is empty.

    The shared registry has every hotkey letter held after the other tests ran, so a test about
    hotkeys cannot find a free one there and must not take one from a class it did not create."""
    slug = f'live-hotkeys-{uuid.uuid4().hex[:8]}'
    create_project(api, slug, 'Hotkey registry')
    prefix = f'{API_PREFIX}/projects/{slug}'

    class _Own:
        def __getattr__(self, name: str) -> Any:
            method = getattr(api, name)
            return lambda path, *args, **kwargs: method(f'{prefix}{path}', *args, **kwargs)

    yield _Own()
    deleted = api.delete(f'{API_PREFIX}/projects/{slug}', params={'confirm': slug})
    assert deleted.status_code == 202, deleted.text

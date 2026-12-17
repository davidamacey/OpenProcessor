"""Who a config save names, through every route that saves a config document (issue 497; pending the wave run).

A person signed in saves through the real route: the stored row keeps their key beside the label ``user``, the
revision row keeps it as its author, and a document whose wire carries ``updated_by`` shows the person's public
id. The same save made by the test owner, who acts as the system (a script or a worker), stores no key and shows
the label ``system``. An activation stores ``activated_by_user_key`` of ``config_activations``.

The wire of an ingest profile and of an open-vocabulary set has no ``updated_by`` today, so those two are read
from the stored rows only. The offline tier is ``tests/config_store/test_actor_label.py``; the repository tier is
``tests/config_store/test_actor_label_pg.py``.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import psycopg
import pytest
from _config_author_world import LIBRARY_SLUG, SLUG, Person, app_as, make_world
from curation._ingest_profile_world import Pool, body as ingest_body
from curation.cross_project_leak._library_running_rows import rule_body
from fastapi.testclient import TestClient

from src.services.config_store.store import reset_config_stores
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK
from src.services.projects.registry import ProjectRegistry, set_project_registry


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'api_async_engine')]

PROJECT = f'/curation/projects/{SLUG}'
LIBRARY = f'/curation/projects/{LIBRARY_SLUG}'
SERVING: dict[str, Any] = {
    'servers': [
        {
            'name': 'gpu0',
            'grpc_url': 'engine:4601',
            'metrics_url': 'engine:4602',
            'gpu_uuids': ['GPU-aaaa'],
            'numa_node': 0,
        }
    ],
    'load_list': {'gpu0': ['yolo11n']},
    'instances': {'yolo11n': 1},
    'image_prep': {
        'instances': 1,
        'workers': 1,
        'max_in_flight': 8,
        'device_budget_mib': 1024,
        'min_megapixels': 0,
    },
    'priorities': {'interactive': 10, 'bulk': 1},
}
CLUSTER: dict[str, Any] = {
    'target': 'item',
    'level': 'item',
    'embedding_field': 'pe_embedding',
    'method': 'ivf',
    'refresh': {'growth_threshold': 0.2, 'max_deferral_s': 1800, 'retry_backoff_s': 600},
}
PRESET: dict[str, Any] = {'budget': {'max_vlm_crops': 3000}}
VLM_BODY: dict[str, Any] = {'base_url': 'http://vlm:8000/v1', 'model': 'm'}


@dataclass(frozen=True)
class Save:
    """One save route: the request, the name the document is stored under and whether its wire names the author."""

    kind: str
    method: str
    path: str
    json: Callable[[str], dict[str, Any]]
    name: Callable[[str], str] = lambda tag: tag
    wire: bool = True
    prepare: Callable[[pytest.MonkeyPatch], None] | None = None
    ok: int = 200
    served_revision: bool = False
    """The body's ``expected_revision`` is the one a ``GET`` of the path serves (a one-document kind that an
    earlier test may have saved already)."""


def _research(kind: str, path: str, body: dict[str, Any], *, deployment: bool = False) -> Save:
    return Save(
        kind,
        'PUT',
        f'/curation/{path}/{{name}}' if deployment else f'{PROJECT}/{path}/{{name}}',
        lambda _tag: {'body': body, 'expected_revision': None},
    )


def _no_url_policy_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.services.labeling.vlm_url_policy as policy

    monkeypatch.setattr(policy, '_resolve', lambda host: ['172.18.0.9'] if host == 'vlm' else [])
    monkeypatch.setattr(policy, '_docker_gateway_addresses', frozenset)
    policy.reset_policy_caches()


def _ready_models(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.models.model_control import ModelControlService

    async def index(_self: Any) -> list[dict[str, str]]:
        return [
            {'name': n, 'state': 'READY', 'version': '1'}
            for n in ('my_detector', 'paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8')
        ]

    monkeypatch.setattr(ModelControlService, 'get_repository_index', index)


def _region_body() -> dict[str, Any]:
    from dataclasses import asdict

    from src.config import DetectionProfile

    raw = asdict(DetectionProfile(name='p'))
    raw.pop('name')
    for key, value in raw.items():
        if isinstance(value, frozenset):
            raw[key] = sorted(value)
        elif isinstance(value, tuple):
            raw[key] = list(value)
    raw.update(
        text_reader='none',
        detector_model='my_detector',
        display_name='X',
        display_name_singular='x',
    )
    return raw


def _pack_body() -> dict[str, Any]:
    body = GENERIC_ITEM_PACK.to_dict()
    body.pop('name')
    return body


def _segmenter_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    async def health() -> tuple[str, str | None]:
        return 'ready', None

    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter.invalid:8000')
    monkeypatch.setattr(
        'src.services.detection.segmenter_health.configured_segmenter_health', health
    )


def _ingest_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('src.app.resources.get_async_triton_pool', Pool)


RULE_ID = str(uuid.uuid4())

# Every kind of CONFIG_KINDS that a route saves, with the route. `memories_ranking` has none that writes from a
# fresh library (its PATCH writes only an offered fit); see the hand-back of lane v8-issue-db-tests.
SAVES: dict[str, Save] = {
    'prompt_pack': Save(
        'prompt_pack',
        'POST',
        f'{PROJECT}/prompt_packs',
        lambda tag: {'name': tag, 'description': 'd', 'body': _pack_body()},
        ok=201,
    ),
    'region_profile': Save(
        'region_profile',
        'POST',
        f'{PROJECT}/region_profiles',
        lambda tag: {'name': tag, 'description': 'd', 'body': _region_body()},
        prepare=_ready_models,
        ok=201,
    ),
    'open_vocab_set': Save(
        'open_vocab_set',
        'POST',
        f'{PROJECT}/open_vocab',
        lambda tag: {
            'name': tag,
            'description': 'd',
            'body': {
                'display_name': 'Street',
                'targets': [{'prompt': 'traffic cone', 'class_name': 'traffic cone'}],
            },
        },
        wire=False,
        prepare=_segmenter_ready,
        ok=201,
    ),
    'ingest_profile': Save(
        'ingest_profile',
        'POST',
        f'{PROJECT}/ingest_profiles',
        lambda tag: {'name': tag, 'description': 'd', 'body': ingest_body()},
        wire=False,
        prepare=_ingest_pool,
        ok=201,
    ),
    'vlm_endpoint': Save(
        'vlm_endpoint',
        'POST',
        '/curation/vlm/endpoints',
        lambda tag: {'name': tag, 'description': 'd', 'body': VLM_BODY},
        prepare=_no_url_policy_lookup,
        ok=201,
    ),
    'serving_profile': _research('serving_profile', 'serving_profiles', SERVING, deployment=True),
    'cluster_profile': _research('cluster_profile', 'cluster_profiles', CLUSTER),
    'assist_loop_preset': _research('assist_loop_preset', 'assist_loop_presets', PRESET),
    'near_dup_profile': _research('near_dup_profile', 'near_dup_profiles', {}),
    'culling_profile': _research('culling_profile', 'culling_profiles', {}),
    'memories_profile': _research('memories_profile', 'memories_profiles', {}),
    'meaning_set': _research('meaning_set', 'meaning_sets', {'meanings': []}),
    'library_automation': Save(
        'library_automation',
        'PUT',
        f'{LIBRARY}/library/automations/{RULE_ID}',
        lambda _tag: rule_body(),
        name=lambda _tag: RULE_ID,
        wire=False,
    ),
    'export_template': Save(
        'export_template',
        'PUT',
        f'{LIBRARY}/library/exports/template',
        lambda _tag: {
            'creator': 'A. Person',
            'rights': None,
            'credit': None,
            'usage_terms': None,
        },
        name=lambda _tag: 'default',
        wire=False,
        served_revision=True,
    ),
}


@pytest.fixture(scope='module')
def world(pg: Any) -> Person:
    return make_world(pg)


@pytest.fixture(autouse=True)
def _registry_of_the_world(
    world: Person, _requests_start_unbound: None, bound_async_engine: Any
) -> None:
    """The project registry reads the ``default`` row ``make_world`` made, so its record has the database id
    that a person's membership is looked up by (the suite's stand-in registry holds a record with no id, which
    no member can reach: a person's request would answer 404 ``project_not_found``)."""
    del world, bound_async_engine
    registry = ProjectRegistry()
    set_project_registry(registry)
    asyncio.run(registry.ensure_fresh())


@pytest.fixture(autouse=True)
def _fresh_stores():
    reset_config_stores()
    yield
    reset_config_stores()


def _stored(pg: Any, kind: str, name: str) -> list[tuple[Any, ...]]:
    """The document's author columns and its latest revision's author, read past row-level security."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT d.updated_by, d.updated_by_user_key, r.created_by, r.created_by_user_key '
            'FROM config_documents d JOIN config_revisions r '
            'ON r.config_id = d.id AND r.revision = d.current_revision '
            'WHERE d.kind = %s AND d.name = %s',
            (kind, name),
        ).fetchall()


def _save(app: Any, case: Save, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Any]:
    if case.prepare is not None:
        case.prepare(monkeypatch)
    tag = f'a{uuid.uuid4().hex[:10]}'
    path = case.path.replace('{name}', tag)
    client = TestClient(app)
    body = case.json(tag)
    if case.served_revision:
        served = client.get(path)
        assert served.status_code == 200, f'{case.kind}: {served.status_code} {served.text}'
        body['expected_revision'] = served.json()['revision']
    response = client.request(case.method, path, json=body)
    assert response.status_code == case.ok, f'{case.kind}: {response.status_code} {response.text}'
    return case.name(tag), response.json()


@pytest.mark.parametrize('kind', list(SAVES))
def test_a_save_by_a_person_stores_their_key_and_shows_their_public_id(
    kind: str, pg: Any, world: Person, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = SAVES[kind]
    name, wire = _save(app_as(world), case, monkeypatch)

    assert _stored(pg, kind, name) == [('user', world.user_key, 'user', world.user_key)]
    if case.wire:
        assert wire['updated_by'] == world.public_id


ONE_DOCUMENT = ('library_automation', 'export_template')


@pytest.mark.parametrize('kind', [k for k in SAVES if k not in ONE_DOCUMENT])
def test_a_machine_save_stores_no_key_and_shows_the_system_label(
    kind: str, pg: Any, world: Person, monkeypatch: pytest.MonkeyPatch
) -> None:
    del world  # the project and its owner must exist; the owner of the test app acts as the system
    case = SAVES[kind]
    name, wire = _save(app_as(None), case, monkeypatch)

    assert _stored(pg, kind, name) == [('system', None, 'system', None)]
    if case.wire:
        assert wire['updated_by'] == 'system'


def test_the_two_one_document_kinds_show_a_machine_save_after_a_person_s(
    pg: Any, world: Person, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The automation rule and the export template are saved again as the system: the key goes back to none."""
    machine = app_as(None)
    rule = SAVES['library_automation']
    _save(app_as(world), rule, monkeypatch)
    renamed = TestClient(machine).put(rule.path, json=rule_body('By a script'))
    assert renamed.status_code == 200, renamed.text
    assert _stored(pg, 'library_automation', RULE_ID) == [('system', None, 'system', None)]

    template = SAVES['export_template']
    _name, saved = _save(app_as(world), template, monkeypatch)
    again = TestClient(machine).put(
        template.path,
        json={
            'creator': 'A script',
            'rights': None,
            'credit': None,
            'usage_terms': None,
            'expected_revision': saved['revision'],
        },
    )
    assert again.status_code == 200, again.text
    assert _stored(pg, 'export_template', 'default') == [('system', None, 'system', None)]


def test_an_activation_by_a_person_stores_their_key(
    pg: Any, world: Person, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = app_as(world)
    pack, _ = _save(app, SAVES['prompt_pack'], monkeypatch)
    activated = TestClient(app).post(f'{PROJECT}/prompt_packs/{pack}/activate', json={})
    assert activated.status_code == 200, activated.text

    endpoint, _ = _save(app, SAVES['vlm_endpoint'], monkeypatch)
    vlm = TestClient(app).post(
        f'{PROJECT}/vlm/endpoints/{endpoint}/activate',
        json={'revision': 1, 'force': True, 'acknowledge_external': True},
    )
    assert vlm.status_code == 200, vlm.text

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT a.axis, a.activated_by, a.activated_by_user_key FROM config_activations a '
            'JOIN projects p ON p.id = a.project_id WHERE p.slug = %s AND a.axis IN (%s, %s)',
            (SLUG, 'prompt_pack', 'vlm'),
        ).fetchall()
    assert sorted(rows) == [
        ('prompt_pack', 'user', world.user_key),
        ('vlm', 'user', world.user_key),
    ]

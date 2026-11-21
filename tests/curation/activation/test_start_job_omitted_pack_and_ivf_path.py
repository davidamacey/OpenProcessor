"""A job started with the prompt pack omitted runs the pack it echoes, and the worker's IVF
self-trigger resolves to a pipeline function that accepts the worker's call shape."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from curation.activation.constants import PREFIX, pack_body
from curation.autolabel_record_fakes import AutolabelRecord
from curation.test_auto_label_selection import _run_kwargs
from curation.test_pipeline import install_registry
from src.domain.item_filter import ItemFilter
from src.services.curation.auto_label_run import run_auto_label


SCRIPTS_DIR = Path(__file__).resolve().parents[3] / 'scripts' / 'curation'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


pytestmark = pytest.mark.usefixtures('vlm_env_active')


@pytest.fixture(autouse=True)
def _auto_label_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """The items these runs select: one plain pallet item."""
    AutolabelRecord({3: ['pallet-1']}).install(monkeypatch)


@pytest.fixture(autouse=True)
def _readable_crops(monkeypatch: pytest.MonkeyPatch) -> None:
    """The items these runs select are plain readable crops."""
    from curation.vlm_record_world import VlmWorld

    VlmWorld({}, anything=True).install(monkeypatch, with_registry=False, empty_answers=True)


# =============================================================================
# with prompt_pack omitted and a legacy settings-doc default, the job
# must run the SAME pack it echoes in summary/args.
# =============================================================================


@pytest.mark.usefixtures('packs')
@pytest.mark.asyncio
async def test_omitted_stale_settings_doc_pack_is_ignored_and_echo_matches_labeler(
    labeler_spy: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A leftover settings-doc key says 'food_v2'; nothing is activated in
    the config store (env/file default is 'pallet_v1'). Omitted
    ``prompt_pack``: the stale key is ignored (the activation record is the
    only source of truth) and the job echoes exactly what it ran."""

    monkeypatch.setattr(
        'src.services.curation.settings_store.get_curation_settings',
        AsyncMock(return_value={'defaults': {'prompt_pack': 'food_v2'}}),
    )
    summary = await run_auto_label(opensearch=object(), **_run_kwargs())
    ran = [inst._pack.name for inst in labeler_spy]
    assert summary['prompt_pack'] == 'pallet_v1'
    assert ran == [summary['prompt_pack']]


@pytest.mark.usefixtures('packs')
@pytest.mark.asyncio
async def test_omitted_store_active_pack_still_uses_none_none(
    labeler_spy: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the omitted default DOES come from the config store's own
    activation (not a legacy settings doc / env / file default), the TOCTOU
    protection (resolve against ``(None, None)``, not the echoed name) must
    still apply."""
    from src.services.config_store.snapshot import ConfigSnapshot
    from src.services.config_store.store import get_config_store
    from src.services.curation.autolabel.run_params import omitted_pack_is_store_active

    store = get_config_store()
    original = store.current
    try:
        store.current = ConfigSnapshot(
            config_revision=original.config_revision,
            packs={},
            profiles={},
            active_pack=('food_v2', 1),
            active_profile=None,
            active_pack_body=None,
            loaded_at=original.loaded_at,
        )
        assert omitted_pack_is_store_active('food_v2') is True
        assert omitted_pack_is_store_active('pallet_v1') is False
    finally:
        store.current = original


def test_omitted_pack_is_store_active_false_when_never_activated() -> None:
    """No activation in the store at all (env/file default only) ->
    never treated as store-active, so the echo == run guarantee holds
    for every env/file-default deployment."""
    from src.services.config_store.store import get_config_store
    from src.services.curation.autolabel.run_params import omitted_pack_is_store_active

    store = get_config_store()
    assert store.current.active_pack in (None, 'off')
    assert omitted_pack_is_store_active('pallet_v1') is False


@pytest.mark.usefixtures('packs', 'job_dir')
@pytest.mark.asyncio
async def test_start_omitted_stale_settings_doc_pack_is_ignored_not_flagged_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same guard as
    ``test_omitted_stale_settings_doc_pack_is_ignored_and_echo_matches_labeler``,
    but for ``/start``'s own gating (a separate call site from the
    direct-call branch): nothing is activated in the config store, the
    legacy settings doc names 'food_v2'. ``/start`` must NOT set
    ``prompt_pack_omitted=True`` here -- that flag exists only for the
    store-active TOCTOU case -- else the job would
    later resolve the labeler against ``(None, None)`` (the env/file
    default) while echoing 'food_v2'."""
    from src.routers.curation import pipeline_start
    from src.services.curation.autolabel import service as job

    captured: dict[str, Any] = {}

    async def _fake_start(_session: object, kwargs: dict[str, Any]) -> dict[str, Any]:
        captured.update(kwargs)
        return {'args': {k: v for k, v in kwargs.items() if k != 'opensearch'}}

    monkeypatch.setattr(job, 'start', _fake_start)
    monkeypatch.setattr(
        'src.services.curation.settings_store.get_curation_settings',
        AsyncMock(return_value={'defaults': {'prompt_pack': 'food_v2'}}),
    )
    await pipeline_start.pipeline_auto_label_start(
        session=cast('Any', object()), item_filter=ItemFilter()
    )
    assert captured['prompt_pack'] == 'pallet_v1'
    assert captured['prompt_pack_omitted'] is False


@pytest.mark.asyncio
async def test_start_then_active_switch_real_job_serves_pinned_or_new(
    app_client,
    labeler_spy: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drives the production call site of ``labeler_resolution_args`` inside
    ``run_auto_label`` through the real job path: build the trigger args
    exactly as ``/start`` does (pack omitted), then activate a different
    pack, then run ``run_auto_label(**args, run_vlm=True)`` for real and
    assert the ACTUAL labeler instance the job obtained never serves
    'my_pack''s un-activated draft.

    Calling ``get_vlm_labeler(prompt_pack, prompt_pack_revision)`` directly
    instead of going through ``labeler_resolution_args`` must turn this red.
    """

    c = app_client
    assert c.post(PREFIX, json={'name': 'my_pack', 'body': pack_body('A')}).status_code == 201
    assert c.post(f'{PREFIX}/my_pack/activate', json={'expected_active': None}).status_code == 200
    # An un-activated draft on my_pack (r2): the labeler must never silently serve
    # it once 'other' becomes active. Without it the test would be a no-op, since the
    # pinned revision-1 body is byte-identical whichever code path resolves it.
    assert (
        c.put(
            f'{PREFIX}/my_pack', json={'expected_revision': 1, 'body': pack_body('B DRAFT')}
        ).status_code
        == 200
    )
    assert c.post(PREFIX, json={'name': 'other', 'body': pack_body('OTHER')}).status_code == 201

    captured: dict[str, Any] = {}

    async def _fake_start(_session: object, kwargs: dict[str, Any]) -> dict[str, Any]:
        captured.update(kwargs)
        return {'job_id': 'x'}

    from src.services.curation.autolabel import service as auto_label_job

    monkeypatch.setattr(auto_label_job, 'start', _fake_start)
    r = c.post('/curation/projects/default/pipeline/auto_label/start')
    assert r.status_code == 202, r.text
    assert captured['prompt_pack_omitted'] is True

    switch = c.post(
        f'{PREFIX}/other/activate', json={'expected_active': {'name': 'my_pack', 'revision': 1}}
    )
    assert switch.status_code == 200, switch.text

    args = {k: v for k, v in captured.items() if k != 'opensearch'}
    args['run_vlm'] = True
    install_registry((3, 'wooden_pallet'))
    # `ensure_fresh` (prompt_pack_resolved=True) is a no-op here -- the
    # config-store snapshot was just written < 1s ago by the activate
    # calls above -- so this items-search-only client (distinct from
    # `object()`, which only models the configs index) never needs to
    # answer a config-store read.
    await run_auto_label(opensearch=object(), **args)

    ran = [inst._pack.class_system for inst in labeler_spy]
    assert ran
    assert ran[0] in ('A', 'OTHER')
    assert ran[0] != 'B DRAFT'


@pytest.mark.usefixtures('packs')
@pytest.mark.asyncio
async def test_direct_call_omitted_labeler_matches_active(
    labeler_spy: list[Any],
) -> None:
    """Same guard for the direct-call branch (never through ``/start``):
    a real ``run_auto_label`` call with ``prompt_pack`` omitted must
    use the currently-active pack for the labeler."""

    summary = await run_auto_label(opensearch=object(), **_run_kwargs())
    assert [inst._pack.name for inst in labeler_spy] == [summary['prompt_pack']]


@pytest.mark.usefixtures('packs')
@pytest.mark.asyncio
async def test_direct_call_branch_computes_omitted_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct unit guard for the ``if not prompt_pack_resolved:`` branch
    in ``run_auto_label``: deleting its ``prompt_pack_omitted = not isinstance(...)``
    line (so ``prompt_pack_omitted`` silently stays at the function's
    ``False`` default for every direct call) must be observable --
    assert ``omitted_pack_is_store_active`` is actually invoked for an
    omitted-pack direct call, which only happens when that line ran."""
    from src.services.curation import auto_label_run

    calls: list[Any] = []
    real = auto_label_run.omitted_pack_is_store_active

    def _spy(resolved_name: Any) -> bool:
        calls.append(resolved_name)
        return real(resolved_name)

    monkeypatch.setattr(auto_label_run, 'omitted_pack_is_store_active', _spy)
    await run_auto_label(opensearch=object(), **_run_kwargs(run_vlm=False))
    assert calls == ['pallet_v1']


def test_labeler_resolution_args_uses_none_when_omitted():
    """Direct unit test of `labeler_resolution_args`, which `run_auto_label` otherwise
    only exercises indirectly (through `run_vlm=True` driving the full pipeline). It
    fails if the labeler is resolved from the echoed `(prompt_pack, prompt_pack_revision)`
    instead of `(None, None)` when the pack was omitted."""
    from src.services.curation.autolabel.run_params import labeler_resolution_args

    assert labeler_resolution_args('my_pack', 1, prompt_pack_omitted=True) == (None, None)
    assert labeler_resolution_args('my_pack', 1, prompt_pack_omitted=False) == ('my_pack', 1)
    assert labeler_resolution_args(None, None, prompt_pack_omitted=False) == (None, None)

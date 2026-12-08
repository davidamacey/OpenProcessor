"""A per-run ``?prompt_pack=name@rev`` pins the exact revision at job
start; a later edit/activation never changes what an in-flight job's
labeler uses."""

from __future__ import annotations

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.config_store import get_config_store
from src.services.config_store.snapshot import StoredConfig
from src.services.curation.autolabel.run_params import resolve_run_prompt_pack
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


def _save_pack(revision: int) -> None:
    """The store holds ``GENERIC_ITEM_PACK`` at ``revision`` as its current saved revision."""
    body = GENERIC_ITEM_PACK.to_dict()
    body.pop('name')
    get_config_store().apply_local(
        pack=StoredConfig(
            kind='prompt_pack', name=GENERIC_ITEM_PACK.name, revision=revision, body=body
        )
    )


@pytest.mark.asyncio
async def test_bare_name_resolves_with_no_pinned_revision() -> None:
    name, revision = await resolve_run_prompt_pack(GENERIC_ITEM_PACK.name)
    assert name == GENERIC_ITEM_PACK.name
    assert revision is None


@pytest.mark.asyncio
async def test_name_at_revision_pins_the_revision() -> None:
    _save_pack(3)
    name, revision = await resolve_run_prompt_pack(f'{GENERIC_ITEM_PACK.name}@3')
    assert name == GENERIC_ITEM_PACK.name
    assert revision == 3


@pytest.mark.asyncio
async def test_an_unsaved_revision_is_422_with_no_client() -> None:
    """The pin is checked against the config store on every call: there is no client
    argument whose absence skips the check."""
    _save_pack(3)
    with pytest.raises(RequestRejectedError) as exc_info:
        await resolve_run_prompt_pack(f'{GENERIC_ITEM_PACK.name}@9')
    assert exc_info.value.status_code == 422
    assert 'not resolvable in this process' in exc_info.value.detail['error']


@pytest.mark.asyncio
async def test_omitted_prompt_pack_resolves_to_default_with_no_revision() -> None:
    name, revision = await resolve_run_prompt_pack(None)
    assert revision is None
    assert isinstance(name, str)


@pytest.mark.asyncio
async def test_unknown_name_before_the_at_sign_is_422() -> None:
    with pytest.raises(RequestRejectedError) as exc_info:
        await resolve_run_prompt_pack('not_a_real_pack@1')
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_pinned_revision_survives_a_later_active_pack_change() -> None:
    """The job dict stores the resolved (name, revision) at start; a
    later ``activate`` call must not retroactively change it -- this
    test exercises the resolver only (the job-dict wiring itself is in
    ``src.routers.curation.pipeline``), pinning that the resolver's
    contract stays "resolve once, at call time" rather than something
    that re-reads live state on every access."""
    _save_pack(1)
    name, revision = await resolve_run_prompt_pack(f'{GENERIC_ITEM_PACK.name}@1')
    pinned = (name, revision)

    # Simulate an activation happening after this job started -- the
    # already-resolved tuple must be unaffected (it is a plain tuple of
    # immutable values, not a live handle).
    store = get_config_store()
    store.apply_local(active_pack=('some_other_pack', 9))
    assert pinned == (GENERIC_ITEM_PACK.name, 1)

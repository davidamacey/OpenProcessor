"""Live tier (writes): the documents the read-only route sweep needs a real id of.

Three pages of the app open by the name or id of a document the deployment may not have yet: a smart
album (`/library/smart-albums/[id]`, in the library project), an open-vocab set and a region profile
(`/settings/open-vocab/[name]`, `/settings/region-profiles/[name]`, in the workspace project). This
module makes sure each exists, through the public API and by name (`fixtures/live_seeds.py`): a
document that is already there is reused, so running it twice creates nothing the second time.

Run it before the read-only sweep, in the same writes step as the other live writes:

    OP_CROPWRIGHT_LIVE_URL=... npm run test:live -- -m writes -k seed_sweep
"""

from __future__ import annotations

from typing import Any

import pytest
from fixtures import live_seeds


pytestmark = pytest.mark.writes


def _get(api: Any) -> live_seeds.Get:
    def get(path: str) -> Any:
        response = api.get(path)
        assert response.status == 200, f'GET {path} answered {response.status}: {response.text()}'
        return response.json()

    return get


def _post(api: Any) -> live_seeds.Post:
    def post(path: str, body: dict[str, Any]) -> tuple[int, str]:
        response = api.post(path, data=body)
        return response.status, response.text()

    return post


def _seed(api: Any, seed: live_seeds.Seed, project: dict[str, Any]) -> None:
    prefix = project['prefix']
    live_seeds.ensure_seed(seed, prefix, _get(api), _post(api))
    assert seed.name in live_seeds.existing_names(seed, prefix, _get(api)), (
        f'the {seed.label} {seed.name!r} is not listed under {project["slug"]} after creating it'
    )


def test_a_smart_album_exists_in_the_library_project(
    api: Any, live_library: dict[str, Any]
) -> None:
    _seed(api, live_seeds.SMART_ALBUM, live_library)


def test_an_open_vocab_set_exists_in_the_workspace_project(
    api: Any, live_workspace: dict[str, Any]
) -> None:
    _seed(api, live_seeds.OPEN_VOCAB, live_workspace)


def test_a_region_profile_exists_in_the_workspace_project(
    api: Any, live_workspace: dict[str, Any]
) -> None:
    _seed(api, live_seeds.REGION_PROFILE, live_workspace)

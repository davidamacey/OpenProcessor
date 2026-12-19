"""Live tier (writes): the documents the read-only route sweep needs a real id of.

Five pages of the app open by the name or id of a document the deployment may not have yet: a smart
album (`/library/smart-albums/[id]`, in the library project), a share link with a custom address
(`/s/[slug]`), an open-vocab set, an ingest profile and a region profile (`/settings/open-vocab/[name]`,
`/settings/ingest-profiles/[name]`, `/settings/region-profiles/[name]`, in the workspace project). This
module makes sure each exists, through the public API and by name (`fixtures/live_seeds.py`): a
document that is already there is reused, so running it twice creates nothing the second time.

Run it before the read-only sweep, in the same writes step as the other live writes:

    OP_CROPWRIGHT_LIVE_URL=... npm run test:live -- -m writes -k seed_sweep
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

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


def test_an_ingest_profile_exists_in_the_workspace_project(
    api: Any, live_workspace: dict[str, Any]
) -> None:
    _seed(api, live_seeds.INGEST_PROFILE, live_workspace)


def test_a_region_profile_exists_in_the_workspace_project(
    api: Any, live_workspace: dict[str, Any]
) -> None:
    _seed(api, live_seeds.REGION_PROFILE, live_workspace)


def test_a_share_link_with_a_custom_address_exists_in_the_library_project(
    api: Any, live_library: dict[str, Any]
) -> None:
    prefix = live_library['prefix']
    get = _get(api)
    months = get(f'{prefix}/library/timeline/buckets?granularity=month')['buckets']
    month = next(b['key'] for b in months if b.get('count', 0) > 0)
    photos = get(f'{prefix}/library/timeline/photos?bucket={quote(str(month), safe="")}&limit=1')
    created = live_seeds.ensure_share_link(prefix, photos['photos'][0]['image_id'], get, _post(api))
    links = get(f'{prefix}{live_seeds.SHARE_LINKS_PATH}?limit=100')['links']
    assert live_seeds.SHARE_SLUG in [link.get('slug') for link in links], (
        f'the share link {live_seeds.SHARE_SLUG!r} is not listed after creating it ({created})'
    )

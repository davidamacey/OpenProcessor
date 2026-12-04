"""Stub data for the owner's sharing screens (the album's Share dialog, the links and partners
page, the shared-people panel), shaped like the wire models' examples
(`contracts/openapi/library_models.json`, through `library_model`). `serve_sharing(stub)` serves a
library with albums (the collections stub) and every owner route of chapter 15; it returns a
`Sharing` the test reads and changes: what is served and every write the screens made.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))

from collections_stub import PORTUGAL_ID, serve_collections
from fixtures.wire import library_model
from people_stub import serve_people


# The library stubs are reached through this module, so one import sets their path.
__all__ = ['KEY_URL', 'PORTUGAL_ID', 'SHARE_ID', 'library_model', 'serve_people', 'serve_sharing']

SHARE_ID = '7c1e9a40-3b52-4d68-9e07-5a2f8b1c4d30'
SAM = {'user_id': 'u-sam', 'display_name': 'Sam', 'address_hint': 's***@example.org'}
ALEX = {'user_id': 'u-alex', 'display_name': 'Alex', 'address_hint': None}
KEY_URL = 'https://photos.example.org/s/#example-link-key-0000000000000000000000000'


def details_choices(*, refuse_keep: bool = False) -> list[dict[str, Any]]:
    words = [
        ('keep', 'Everything', 'Date, place, position, camera and file name.'),
        ('coarse', 'Blur the place', 'The town and above; the position is rounded.'),
        ('drop', 'No place', 'Date and camera, no place at all.'),
        ('strip', 'Only the picture', 'Nothing but the picture.'),
    ]
    return [
        {
            'value': v,
            'label': label,
            'help': help_,
            'allowed': not (refuse_keep and v == 'keep'),
            'reason': 'Your library keeps places private.' if refuse_keep and v == 'keep' else None,
            'default': v == 'coarse',
        }
        for v, label, help_ in words
    ]


def link(link_id: str, title: str, **over: Any) -> dict[str, Any]:
    return library_model(
        'ShareLink',
        **{'link_id': link_id, 'title': title, 'album_title': title, 'slug': None, **over},
    )


@dataclass
class Sharing:
    choices: dict[str, Any]
    share: dict[str, Any]
    links: list[dict[str, Any]] = field(default_factory=list)
    partners: list[dict[str, Any]] = field(default_factory=list)
    person_links: list[dict[str, Any]] = field(default_factory=list)
    writes: list[tuple[str, str, Any]] = field(default_factory=list)


def _not_shared() -> dict[str, Any]:
    return library_model(
        'NotShared',
        reasons=[],
        total=12,
        unknown=False,
        sentence='12 photos are not shared: hidden or kept out by your rules.',
    )


def serve_sharing(stub: Any, *, refuse_keep: bool = False) -> Sharing:
    collections = serve_collections(stub)
    s = Sharing(
        choices=library_model(
            'ShareChoices',
            roles=[
                library_model('RoleChoice', value='viewer', label='Viewer', help='Can look.'),
                library_model(
                    'RoleChoice', value='contributor', label='Contributor', help='Can add photos.'
                ),
                library_model('RoleChoice', value='editor', label='Editor', help='Can edit.'),
            ],
            details=details_choices(refuse_keep=refuse_keep),
        ),
        share=library_model(
            'AlbumShare',
            album_id=PORTUGAL_ID,
            shared=False,
            share_id=None,
            grants=[],
            not_shared=_not_shared(),
        ),
        links=[link('l-open', 'Portugal 2019', has_password=True)],
        partners=[library_model('PartnerShare', partner_id='p-alex', display_name='Alex')],
    )
    s.collections = collections  # type: ignore[attr-defined]

    def write(method: str, what: str, body: Any = None) -> None:
        s.writes.append((method, what, body))

    def grant(body: dict[str, Any]) -> dict[str, Any]:
        who = SAM if body.get('user_id') else {'display_name': 'Family'}
        return library_model(
            'Grant',
            grant_id=f'g-{len(s.share["grants"]) + 1}',
            user_id=body.get('user_id'),
            group_id=body.get('group_id'),
            name=who['display_name'],
            role=body['role'],
            n_members=2 if body.get('group_id') else None,
        )

    def add_grant(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        write('POST', 'grants', body)
        s.share['grants'].append(grant(body))
        s.share.update(shared=True, share_id=SHARE_ID)
        return s.share

    def edit_grant(request: Any, m: Any) -> Any:
        body = request.post_data_json
        write('PATCH', m.group(1), body)
        for g in s.share['grants']:
            if g['grant_id'] == m.group(1):
                g['role'] = body['role']
        return s.share

    def drop_grant(_request: Any, m: Any) -> Any:
        write('DELETE', m.group(1))
        s.share['grants'] = [g for g in s.share['grants'] if g['grant_id'] != m.group(1)]
        return s.share

    def put_share(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        write('PUT', 'share', body)
        s.share['settings'] = body
        s.share.update(shared=True, share_id=SHARE_ID)
        return s.share

    def stop(_request: Any, _m: Any) -> Any:
        write('DELETE', 'share')
        s.share.update(shared=False, share_id=None, grants=[])
        return 204, '', 'text/plain'

    stub.on('GET', r'/library/shares/choices$', lambda _r, _m: s.choices)
    stub.on('GET', r'/library/albums/[^/]+/share$', lambda _r, _m: s.share)
    stub.on('PUT', r'/library/albums/[^/]+/share$', put_share)
    stub.on('DELETE', r'/library/albums/[^/]+/share$', stop)
    stub.on('POST', r'/library/albums/[^/]+/share/grants$', add_grant)
    stub.on('PATCH', r'/library/albums/[^/]+/share/grants/([^/]+)$', edit_grant)
    stub.on('DELETE', r'/library/albums/[^/]+/share/grants/([^/]+)$', drop_grant)

    def people(request: Any, _m: Any) -> Any:
        q = request.url.split('q=')[-1].lower()
        return library_model(
            'UserPicks', picks=[p for p in (SAM, ALEX) if p['display_name'].lower().startswith(q)]
        )

    stub.on('GET', r'/account/people$', people)
    stub.on(
        'GET',
        r'/account/groups$',
        library_model(
            'UserGroups',
            groups=[
                library_model(
                    'UserGroup',
                    group_id='grp-family',
                    name='Family',
                    n_members=2,
                    members=[SAM, ALEX],
                )
            ],
        ),
    )

    def links_page(_request: Any, _m: Any) -> Any:
        return library_model('ShareLinks', links=s.links, next_cursor=None)

    def make_link(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        write('POST', 'links', body)
        made = link(f'l-new-{len(s.links) + 1}', 'Portugal 2019', slug=body.get('slug'))
        s.links.insert(0, made)
        s.share.update(shared=True, share_id=SHARE_ID)
        return 201, library_model('ShareLinkCreated', link=made, url=KEY_URL)

    def rotate(_request: Any, m: Any) -> Any:
        write('POST', f'{m.group(1)}/rotate')
        return library_model('ShareLinkCreated', link=s.links[0], url=KEY_URL)

    def revoke(_request: Any, m: Any) -> Any:
        write('DELETE', m.group(1))
        for row in s.links:
            if row['link_id'] == m.group(1):
                row['state'] = 'revoked'
        return 204, '', 'text/plain'

    stub.on('GET', r'/library/shares/links$', links_page)
    stub.on('POST', r'/library/shares/links$', make_link)
    stub.on('POST', r'/library/shares/links/([^/]+)/rotate$', rotate)
    stub.on('DELETE', r'/library/shares/links/([^/]+)$', revoke)

    def partners(_request: Any, _m: Any) -> Any:
        return library_model('PartnerShares', partners=s.partners)

    def add_partner(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        write('POST', 'partners', body)
        made = library_model(
            'PartnerShare', partner_id='p-sam', display_name='Sam', user_id=body['user_id']
        )
        s.partners.append(made)
        return 201, made

    def revoke_partner(_request: Any, m: Any) -> Any:
        write('DELETE', m.group(1))
        s.partners[:] = [p for p in s.partners if p['partner_id'] != m.group(1)]
        return 204, '', 'text/plain'

    stub.on('GET', r'/library/partners$', partners)
    stub.on('POST', r'/library/partners$', add_partner)
    stub.on('DELETE', r'/library/partners/([^/]+)$', revoke_partner)

    def person_links(_request: Any, _m: Any) -> Any:
        return library_model('PersonLinks', links=s.person_links, sentence=None)

    def decide(state: str) -> Any:
        def handler(_request: Any, m: Any) -> Any:
            write('POST', f'{m.group(1)}/{state}')
            for row in s.person_links:
                if row['link_id'] == m.group(1):
                    row['state'] = 'accepted' if state == 'accept' else 'refused'
            return person_links(None, None)

        return handler

    stub.on('GET', r'/library/people/[^/]+/links$', person_links)
    stub.on('POST', r'/library/people/[^/]+/links/([^/]+)/accept$', decide('accept'))
    stub.on('POST', r'/library/people/[^/]+/links/([^/]+)/refuse$', decide('refuse'))
    return s

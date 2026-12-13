"""Account and sharing (weight 1): sign-in on the cookie path, account screens, the link visitor and shared albums (plan 18 6.3).

``@env:NAME`` in a body or a fixed path value is read from the environment of the load run: the credentials of the load
account and the key of a share link made for the run.
"""

from __future__ import annotations

from scripts.bench.sqlaudit.load.steps import Persona, get, post


_LINK = {'link_id': '@env:OP_LOAD_LINK_ID'}

STEPS = (
    # main path: the session probe, the account, a link visitor's photos
    post(
        '/curation/auth/login',
        2,
        body={'email': '@env:OP_LOAD_EMAIL', 'password': '@env:OP_LOAD_PASSWORD'},  # nosec B105 - an @env reference, no secret
    ),
    get('/curation/auth/session', 24, main=True),
    get('/curation/auth/status', 2),
    get('/curation/account', 24, main=True),
    post(
        '/curation/s/open',
        2,
        body={'key': '@env:OP_LOAD_LINK_KEY', 'slug': '@env:OP_LOAD_LINK_SLUG'},
    ),
    get('/curation/s/{link_id}', 2, fixed=_LINK),
    get(
        '/curation/s/{link_id}/photos',
        24,
        main=True,
        params={'limit': '60'},
        fixed=_LINK,
        walk=2,
        harvest={'image_id': 'image_id'},
    ),
    get('/curation/s/{link_id}/photos/{image_id}/thumbnail', 2, fixed=_LINK),
    get('/curation/shared', 24, main=True, harvest={'share_id': 'share_id'}),
    get('/curation/shared/albums/{share_id}', 2),
    get(
        '/curation/shared/albums/{share_id}/photos',
        24,
        main=True,
        params={'limit': '60'},
        walk=2,
        harvest={'image_id': 'image_id'},
    ),
    # account screens
    get('/curation/account/api_keys', 1),
    get('/curation/account/passkeys', 1),
    get('/curation/account/sessions', 1),
    get('/curation/account/usage', 1),
    get('/curation/account/activity', 1),
    get('/curation/account/groups', 1),
    get('/curation/account/ui_preferences', 1),
    get('/curation/account/notifications', 1),
    get('/curation/account/people', 1, params={'q': 'a'}),
    get('/curation/shared/partners', 1),
    get('/curation/shared/albums/{share_id}/photos/{image_id}/thumbnail', 1),
    get('/curation/shared/albums/{share_id}/activity', 1),
    # administration
    get('/curation/admin/users', 1, params={'limit': '50'}),
    get('/curation/admin/audit', 1, params={'limit': '50'}),
    get('/curation/admin/source_roots', 1),
    # phone sync reads
    get('{L}/phone/config', 1),
    get('{L}/phone/connect', 1),
    get('{L}/phone/photos/{image_id}/thumbnail', 1, use={'image_id': 'image_id'}),
)

PERSONA = Persona('account_sharing', weight=1, users=2, rate=9.0, steps=STEPS)

"""Who may call each route: every route of the app is in exactly one class (chapter 13, INTERFACE section 6).

``ROUTE_ACCESS`` names routes one by one (method and path template); ``PREFIX_ACCESS`` names the
families that are one decision (every route under ``/curation/projects/{project}/`` is ``member``).
An exact entry beats a prefix, the longest prefix beats a shorter one. A route in neither is
unclassified: ``tests/auth/test_route_access.py`` walks ``app.routes`` (``Route`` and ``Mount``
entries too) and fails on it, and ``authenticate`` treats it as ``admin`` so a route nobody decided
on is closed, never open. A later lane adds its routes' lines here (append only) next to the route.

The classes and the scopes a key needs come from ``src.domain.access`` (``CLASS_SCOPES``,
``PUBLIC_ROUTES``): one copy of the words.
"""

from __future__ import annotations

from typing import Final

from src.domain.access import ADMIN_CHECK_ROUTE, PUBLIC_ROUTES, RouteClass


SAFE_METHODS: Final = frozenset({'GET', 'HEAD', 'OPTIONS'})
PROJECT_PREFIX: Final = '/curation/projects/{project}'
LIBRARY_SEGMENT: Final = f'{PROJECT_PREFIX}/library'
EVENT_PUBLISH_ROUTE: Final = ('POST', f'{PROJECT_PREFIX}/events/publish')
"""The one member route a service key with ``events.publish`` (and no ``curation.write``) may call:
the detection worker's event publish."""


def _v1(*paths: str) -> tuple[str, ...]:
    """Each path and its ``/v1`` twin (the inference API is served under both)."""
    return tuple(p for path in paths for p in (path, f'/v1{path}'))


def _routes(klass: RouteClass, method: str, *paths: str) -> dict[tuple[str, str], RouteClass]:
    return {(method, path): klass for path in paths}


_PUBLIC_MOUNTS: Final[tuple[str, ...]] = ('/docs-assets',)
"""Static files of the API docs: the vendored swagger and redoc bundles, no data."""

_USER = {
    **_routes(
        'user',
        'GET',
        '/curation/auth/session',
        '/curation/embedding/models',
        '/curation/events',
        '/curation/health',
        '/curation/jobs/{job_id}',
        '/curation/projects',
        '/curation/projects/combine/{job_id}',
        '/curation/serving_profiles',
        '/curation/serving_profiles/active',
        '/curation/serving_profiles/schema',
        '/curation/serving_profiles/{name}',
        '/curation/system/capabilities',
        '/curation/system/status',
        '/curation/vlm/catalog',
        '/curation/vlm/endpoints',
        '/curation/vlm/endpoints/schema',
        '/curation/vlm/endpoints/{name}',
        '/curation/vlm/endpoints/{name}/revisions',
        '/curation/vlm/endpoints/{name}/revisions/{revision}',
        '/curation/vlm/local',
        f'{PROJECT_PREFIX}',
        f'{PROJECT_PREFIX}/stats',
        '/docs',
        '/docs/oauth2-redirect',
        '/openapi.json',
        '/redoc',
        *_v1('/models/', '/models/{model_name}/status', '/models/{model_name}/suppression'),
    ),
    **_routes(
        'user',
        'POST',
        '/curation/projects',
        '/curation/projects/combine',
        '/curation/projects/combine/preview',
        '/curation/projects/combine/{job_id}/cancel',
        '/curation/projects/combine/{job_id}/resume',
        '/curation/vlm/endpoints/validate',
        f'{PROJECT_PREFIX}/archive',
        f'{PROJECT_PREFIX}/unarchive',
        f'{PROJECT_PREFIX}/clone_settings',
    ),
    **_routes('user', 'PATCH', PROJECT_PREFIX),
    **_routes('user', 'DELETE', PROJECT_PREFIX),
    # chapter 15's user groups and people directory (lane L-UG); a key is refused under /curation/account/
    **_routes('user', 'GET', '/curation/account/groups', '/curation/account/people'),
    **_routes('user', 'POST', '/curation/account/groups'),
    **_routes('user', 'PATCH', '/curation/account/groups/{group_id}'),
    **_routes('user', 'DELETE', '/curation/account/groups/{group_id}'),
    **_routes('user', 'PUT', '/curation/account/groups/{group_id}/members'),
    # chapter 15's libraries shared with me as a partner (lane L-PA): the list reads no single share
    **_routes('user', 'GET', '/curation/shared/partners'),
}

_ADMIN = {
    **_routes(
        'admin',
        'GET',
        '/jobs',
        '/health/pe_text',
        '/connection_pool_info',
        ADMIN_CHECK_ROUTE,
        '/curation/admin/source_roots',
        '/curation/backup',
        '/curation/backup/targets/{target_id}/runs',
        '/curation/backup/targets/{target_id}/restore_points',
        *_v1('/models/exports', '/models/export/{task_id}'),
    ),
    **_routes(
        'admin',
        'POST',
        '/curation/serving_profiles/{name}/activate',
        '/curation/vlm/endpoints',
        '/curation/vlm/endpoints/{name}/clone',
        '/curation/vlm/endpoints/{name}/probe',
        '/curation/vlm/local/select',
        '/curation/backup/restore',
        '/curation/backup/restore/undo',
        '/curation/backup/restore/discard_previous',
        '/curation/backup/targets/{target_id}/run',
        '/curation/backup/targets/{target_id}/verify',
        *_v1(
            '/models/upload',
            '/models/{model_name}/export',
            '/models/{model_name}/load',
            '/models/{model_name}/unload',
        ),
    ),
    **_routes('admin', 'PATCH', '/curation/backup/targets/{target_id}'),
    **_routes(
        'admin',
        'PUT',
        *_v1('/models/{model_name}/suppression'),
        '/curation/admin/users/{user_id}/source_roots',
        '/curation/serving_profiles/{name}',
        '/curation/vlm/endpoints/{name}',
    ),
    **_routes(
        'admin',
        'DELETE',
        '/curation/serving_profiles/{name}',
        '/curation/vlm/endpoints/{name}',
        '/curation/vlm/local/select',
        *_v1('/models/{model_name}'),
    ),
}

_ADMIN_USERS = {
    **_routes(
        'admin',
        'GET',
        '/curation/admin/users',
        '/curation/admin/users/{user_id}',
        '/curation/admin/users/{user_id}/sessions',
        '/curation/admin/audit',
    ),
    **_routes(
        'admin',
        'POST',
        '/curation/admin/users',
        '/curation/admin/users/{user_id}/setup_link',
        '/curation/admin/users/{user_id}/sessions/revoke',
        '/curation/admin/users/{user_id}/restore',
    ),
    **_routes('admin', 'PATCH', '/curation/admin/users/{user_id}'),
    **_routes('admin', 'DELETE', '/curation/admin/users/{user_id}'),
    # chapter 15's remote-access diagnostics (lane L-EX), classed at the join of chapters 13 and 15
    **_routes('admin', 'GET', '/curation/server/remote_access'),
    # the deployment-wide server settings (plan 25 card E2)
    **_routes('admin', 'GET', '/curation/admin/settings'),
    **_routes('admin', 'PATCH', '/curation/admin/settings'),
}

# chapter 15's album shares: the owner's dialog (lane L-AL). Under the member prefix already; listed one by one
# so the share tables name every route of section 11.
_ALBUM_SHARE = f'{LIBRARY_SEGMENT}/albums/{{album_id}}/share'
_SHARE_OWNER = {
    **_routes('member', 'GET', f'{LIBRARY_SEGMENT}/shares/choices', _ALBUM_SHARE),
    **_routes('member', 'PUT', _ALBUM_SHARE),
    **_routes('member', 'POST', f'{_ALBUM_SHARE}/grants'),
    **_routes('member', 'PATCH', f'{_ALBUM_SHARE}/grants/{{grant_id}}'),
    **_routes('member', 'DELETE', _ALBUM_SHARE, f'{_ALBUM_SHARE}/grants/{{grant_id}}'),
    # the owner's moderation of the album's activity (lane L-AC's rule, the owner's own route)
    **_routes('member', 'DELETE', f'{_ALBUM_SHARE}/activity/{{activity_id}}'),
}

# chapter 15's other owner routes, one line each so the share tables name every route of section 11:
# the library's links (lane L-SL), partners (lane L-PA) and the links of its people (lane L-SP).
_OWNER_LINKS = f'{LIBRARY_SEGMENT}/shares/links'
_PARTNERS = f'{LIBRARY_SEGMENT}/partners'
_PERSON = f'{LIBRARY_SEGMENT}/people/{{person_id}}'
_SHARE_OWNER_MORE = {
    **_routes(
        'member',
        'GET',
        _OWNER_LINKS,
        f'{_OWNER_LINKS}/{{link_id}}/uploads',
        _PARTNERS,
        f'{_PERSON}/links',
    ),
    **_routes(
        'member',
        'POST',
        _OWNER_LINKS,
        f'{_OWNER_LINKS}/{{link_id}}/rotate',
        _PARTNERS,
        f'{_PERSON}/links/find',
        f'{_PERSON}/links/{{link_id}}/accept',
        f'{_PERSON}/links/{{link_id}}/refuse',
    ),
    **_routes('member', 'PATCH', f'{_OWNER_LINKS}/{{link_id}}', f'{_PARTNERS}/{{partner_id}}'),
    **_routes(
        'member',
        'DELETE',
        f'{_OWNER_LINKS}/{{link_id}}',
        f'{_OWNER_LINKS}/{{link_id}}/uploads',
        f'{_PARTNERS}/{{partner_id}}',
        f'{_PERSON}/links/{{link_id}}',
    ),
    **_routes('member', 'PUT', f'{_PERSON}/share_optout'),
}

# chapter 15's recipient side of album shares (lane L-AL): the class says who may reach the route (a person whose
# share the guard finds live); the least role of each is in ``src/domain/share_roles.py``.
_SHARED_ROOT = '/curation/shared'
_SHARED_ALBUM = f'{_SHARED_ROOT}/albums/{{share_id}}'
_SHARED_PHOTO = f'{_SHARED_ALBUM}/photos/{{image_id}}'
_SHARE_RECIPIENT = {
    **_routes(
        'shared',
        'GET',
        _SHARED_ROOT,
        _SHARED_ALBUM,
        f'{_SHARED_ALBUM}/photos',
        _SHARED_PHOTO,
        f'{_SHARED_PHOTO}/thumbnail',
        f'{_SHARED_PHOTO}/preview',
        f'{_SHARED_PHOTO}/full',
        f'{_SHARED_PHOTO}/download',
        f'{_SHARED_ALBUM}/videos/{{image_id}}/playback',
        f'{_SHARED_ALBUM}/videos/{{image_id}}/file',
        f'{_SHARED_ALBUM}/videos/{{image_id}}/download',
    ),
    # chapter 17's phone: an album shared with the person, read from their own library's phone routes
    **_routes(
        'shared',
        'GET',
        f'{LIBRARY_SEGMENT}/phone/shared/{{share_id}}/photos/{{image_id}}/thumbnail',
        f'{LIBRARY_SEGMENT}/phone/shared/{{share_id}}/photos/{{image_id}}/preview',
        f'{LIBRARY_SEGMENT}/phone/shared/{{share_id}}/photos/{{image_id}}/download',
    ),
    **_routes('shared', 'PATCH', _SHARED_ALBUM),
    **_routes('shared', 'PUT', f'{_SHARED_ALBUM}/order'),
    **_routes('shared', 'DELETE', f'{_SHARED_ALBUM}/photos', f'{_SHARED_ALBUM}/membership'),
    **_routes('shared', 'POST', f'{_SHARED_ALBUM}/copy'),
    **_routes('shared', 'GET', f'{_SHARED_ALBUM}/copy/{{job_id}}'),
}

_SESSION = {
    **_routes('session', 'POST', '/curation/auth/logout', '/curation/auth/reauth'),
    **_routes('session', 'GET', '/curation/auth/oidc/reauth'),
    **_routes(
        'session',
        'GET',
        '/curation/account',
        '/curation/account/sessions',
        '/curation/account/activity',
        '/curation/account/usage',
        '/curation/account/ui_preferences',
    ),
    **_routes('session', 'PATCH', '/curation/account', '/curation/account/ui_preferences'),
    **_routes(
        'session', 'POST', '/curation/account/password', '/curation/account/sessions/revoke_others'
    ),
    **_routes('session', 'DELETE', '/curation/account/sessions/{session_id}'),
    **_routes('session', 'PUT', '/curation/account/pin'),
    **_routes(
        'session', 'POST', '/curation/account/locked/unlock', '/curation/account/locked/lock'
    ),
    **_routes('session', 'GET', '/curation/account/api_keys'),
    **_routes('session', 'POST', '/curation/account/api_keys'),
    **_routes('session', 'DELETE', '/curation/account/api_keys/{key_id}'),
    **_routes(
        'session', 'POST', '/curation/account/passkeys', '/curation/account/passkeys/options'
    ),
    **_routes(
        'session',
        'POST',
        '/curation/auth/reauth/passkey/options',
        '/curation/auth/reauth/passkey/verify',
    ),
    **_routes('session', 'GET', '/curation/account/passkeys'),
    **_routes('session', 'PATCH', '/curation/account/passkeys/{passkey_id}'),
    **_routes('session', 'DELETE', '/curation/account/passkeys/{passkey_id}'),
    # chapter 16's device connect (lane L-DC): a signed-in, freshly confirmed person hands a phone its one-time code
    **_routes('session', 'POST', '/curation/account/devices/connect'),
    # the pairing of a phone on the signed-in computer (lane c-pwsignin): make, read, approve or turn away
    **_routes(
        'session',
        'POST',
        '/curation/account/devices/pairings',
        '/curation/account/devices/pairings/{pairing_id}/approve',
        '/curation/account/devices/pairings/{pairing_id}/deny',
    ),
    **_routes('session', 'GET', '/curation/account/devices/pairings/{pairing_id}'),
    # chapter 15's email choices (lane L-EM)
    **_routes('session', 'GET', '/curation/account/notifications'),
    **_routes('session', 'PUT', '/curation/account/notifications'),
}

# chapter 15's share routes: one line per route, each lane appends its own
_SHARED = {
    # activity (lane L-AC)
    **_routes('shared', 'GET', '/curation/shared/albums/{share_id}/activity'),
    **_routes('shared', 'POST', '/curation/shared/albums/{share_id}/activity'),
    **_routes('shared', 'DELETE', '/curation/shared/albums/{share_id}/activity/{activity_id}'),
    # chapter 15's partner library and its pictures (lane L-PA): the guard finds the share live
    **_routes(
        'shared',
        'GET',
        '/curation/shared/partners/{partner_id}',
        '/curation/shared/partners/{partner_id}/photos',
        '/curation/shared/partners/{partner_id}/photos/{image_id}',
        '/curation/shared/partners/{partner_id}/photos/{image_id}/thumbnail',
        '/curation/shared/partners/{partner_id}/photos/{image_id}/preview',
        '/curation/shared/partners/{partner_id}/photos/{image_id}/full',
        '/curation/shared/partners/{partner_id}/photos/{image_id}/download',
        '/curation/shared/partners/{partner_id}/videos/{image_id}/playback',
        '/curation/shared/partners/{partner_id}/videos/{image_id}/file',
        '/curation/shared/partners/{partner_id}/videos/{image_id}/download',
    ),
}

_LINK = {
    # chapter 15's link visitor (lane L-SL): the cookie of the path's link is the only credential
    **_routes(
        'link',
        'GET',
        '/curation/s/{link_id}',
        '/curation/s/{link_id}/photos',
        '/curation/s/{link_id}/photos/{image_id}',
        '/curation/s/{link_id}/photos/{image_id}/thumbnail',
        '/curation/s/{link_id}/photos/{image_id}/preview',
        '/curation/s/{link_id}/photos/{image_id}/full',
        '/curation/s/{link_id}/photos/{image_id}/download',
        '/curation/s/{link_id}/videos/{image_id}/playback',
        '/curation/s/{link_id}/videos/{image_id}/file',
        '/curation/s/{link_id}/videos/{image_id}/download',
    ),
    **_routes('link', 'PUT', '/curation/s/{link_id}/me'),
    **_routes('link', 'POST', '/curation/s/{link_id}/zip'),
    **_routes(
        'link',
        'GET',
        '/curation/s/{link_id}/zip/{export_id}',
        '/curation/s/{link_id}/zip/{export_id}/file',
    ),
}

# chapter 15's uploads into a shared album (lane L-GU): the front calls these twice for each upload, forwarding the
# guest's link cookie or the person's session; the guard of the share is the authority
_SHARE_UPLOAD = {
    **_routes(
        'link',
        'POST',
        '/internal/ingest/v1/links/{link_id}/share_target',
        '/internal/ingest/v1/links/{link_id}/uploaded',
    ),
    **_routes(
        'shared',
        'POST',
        '/internal/ingest/v1/albums/{share_id}/share_target',
        '/internal/ingest/v1/albums/{share_id}/uploaded',
    ),
}

_INFERENCE = _routes('inference', 'POST', *_v1('/models/{model_name}/test'))

ROUTE_ACCESS: Final[dict[tuple[str, str], RouteClass]] = {
    **dict.fromkeys(PUBLIC_ROUTES, 'public'),
    **_USER,
    **_ADMIN,
    **_ADMIN_USERS,
    **_SHARE_OWNER,
    **_SHARE_OWNER_MORE,
    **_SHARE_RECIPIENT,
    **_SESSION,
    **_SHARED,
    **_LINK,
    **_SHARE_UPLOAD,
    **_INFERENCE,
}
"""(method, path template) to class, for the routes decided one by one. ``HEAD`` is read as ``GET``."""

PREFIX_ACCESS: Final[tuple[tuple[str, RouteClass], ...]] = (
    (f'{PROJECT_PREFIX}/', 'member'),
    ('/internal', 'internal'),
    *((p, 'inference') for p in _v1('/detect', '/embed', '/ocr', '/analyze')),
    *((p, 'inference') for p in _v1('/faces/detect', '/faces/recognize', '/faces/verify')),
    # Routes that store: they bind the built-in library, so they are member routes of it.
    *((p, 'member') for p in _v1('/search', '/query', '/persons', '/clusters', '/ingest')),
    *((p, 'member') for p in _v1('/faces/search', '/faces/identify')),
)
"""Families that are one decision, as (path prefix, class): a prefix matches itself and every path
below it (a slash after it), except the project prefix, which already ends in one."""


def _covers(prefix: str, path: str) -> bool:
    return (
        path.startswith(prefix)
        if prefix.endswith('/')
        else path == prefix or path.startswith(prefix + '/')
    )


def route_class(method: str, path_template: str) -> RouteClass | None:
    """The class of a route, or ``None`` when nobody classified it."""
    method = 'GET' if method == 'HEAD' else method
    exact = ROUTE_ACCESS.get((method, path_template))
    if exact is not None:
        return exact
    if path_template in _PUBLIC_MOUNTS or any(
        path_template.startswith(m + '/') for m in _PUBLIC_MOUNTS
    ):
        return 'public'
    best: tuple[int, RouteClass] | None = None
    for prefix, klass in PREFIX_ACCESS:
        if _covers(prefix, path_template) and (best is None or len(prefix) > best[0]):
            best = (len(prefix), klass)
    return None if best is None else best[1]


def required_scope(klass: RouteClass, method: str, path_template: str) -> str | None:
    """The scope a key needs for a route of this class (a cookie session holds every scope its role
    allows, so it never fails this). ``None`` when the class asks for none.

    Library routes ask ``library.read`` for GET and HEAD and ``library.write`` otherwise;
    other member and user routes ``curation.read`` and ``curation.write``; the front's upload pair
    ``upload``; the detection worker's event publish ``events.publish``. A ``shared`` route asks the library
    scope of its method; a ``link`` route takes no key (the visitor's cookie is the credential).
    """
    if klass in ('public', 'session', 'link'):
        return None
    if klass == 'admin':
        return 'admin'
    if klass == 'inference':
        return 'inference'
    if klass == 'internal':
        return 'upload'
    read = method in SAFE_METHODS
    if klass == 'shared':
        return 'library.read' if read else 'library.write'
    if klass == 'member':
        if (method, path_template) == EVENT_PUBLISH_ROUTE:
            return 'events.publish'
        if path_template.startswith(LIBRARY_SEGMENT + '/') or path_template == LIBRARY_SEGMENT:
            return 'library.read' if read else 'library.write'
    return 'curation.read' if read else 'curation.write'

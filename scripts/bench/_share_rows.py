"""The rows of the sharing evaluation, in the order ``--row all`` runs them (the erasure row last: it removes photos)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from scripts.bench import (
    _share_rows_access as access,
    _share_rows_privacy as privacy,
    _share_rows_roles as roles,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from scripts.bench._share_judge import RowResult
    from scripts.bench._share_run import Run

LOCKOUT: Final = (
    'password'  # the row of the link password and its lock (a name that is not a credential)
)
ROWS: Final[dict[str, Callable[[Run], RowResult]]] = {
    'authz': access.authz,
    'enumeration': access.enumeration,
    'ratelimit': access.ratelimit,
    'headers': access.headers,
    'exposure': access.exposure,
    'privacy': privacy.privacy,
    'details': privacy.details,
    'roles': roles.roles,
    'partner': roles.partner,
    'upload': roles.upload,
    'comments': roles.comments,
    'email': roles.email,
    'people': roles.people,
    LOCKOUT: access.password,
    'erase': privacy.erase,
}
ROW_HELP: Final[dict[str, str]] = {
    'authz': 'every share route x every caller kind: the class and least role decide the status; 404 never 403',
    'enumeration': '600 paced opens and 100 with forged X-Forwarded-For: 0 hits, identical 404s, equal answer times',
    'ratelimit': 'the open route per address with 429 and Retry-After; forged headers change nothing; Valkey down: 503',
    LOCKOUT: '10 wrong passwords lock the link for that address; a change ends every session; audit rows',
    'headers': 'D9 headers on every share answer and page; robots.txt',
    'exposure': 'the remote-access page and the https rule for links',
    'privacy': 'the planted set on every surface of every share kind, zips included',
    'erase': 'two photos erased: every surface, comments, old zips (run last)',
    'details': 'each details choice: JSON fields and ExifTool read-back of downloads and zip entries',
    'roles': 'viewer, contributor, editor, group member, leave',
    'partner': "the partner timeline against the owner's library under where_shared; revoke",
    'upload': 'guest and contributor uploads, limits, formats, removal, the dedupe probe, a contributor copy',
    'comments': '30 crafted inputs stored as plain text; over 2,000 characters refused',
    'email': 'Mailpit: invitation, headers, one-click unsubscribe, inactive person, header injection, SMTP failing',
    'people': 'commons_faces split in two libraries: proposal precision and what a proposal may show',
}

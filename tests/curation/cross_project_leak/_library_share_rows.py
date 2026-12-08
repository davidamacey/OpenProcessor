"""The sharing rows of the library world: a second person to share with, a partner share and a public link.

The owner's sharing routes (``partners``, ``shares/links``, ``rotate``) answer success against these rows, not
a served refusal: ``POST /partners`` shares with ``new_partner_user_id`` (an active person the library holds no
share with yet), ``PATCH``/``DELETE /partners/{partner_id}`` act on ``partner_id``, and the link routes act on
``link_id``, a key link that ``rotate`` can renew. The library's owner becomes an active person, whom the sharing routes are called as (the install owner is
pending and the database binds only active people).
"""

from __future__ import annotations

import uuid
from typing import Any

from _accounts_rows import person
from _sharing_rows import Library, link, partner


def seed_share_rows(conn: Any, project: uuid.UUID) -> dict[str, Any]:
    """Write the partner share and the link; return their wire ids and the id of the person to share with."""
    owner = person(conn)
    conn.execute(
        "UPDATE project_members SET user_key = %s WHERE project_id = %s AND role = 'owner'",
        (owner, project),
    )
    partnered = person(conn)
    free = person(conn)
    lib = Library(project, owner, 0, 0)
    partner(conn, lib, partnered)
    link(conn, lib)
    partner_id = conn.execute(
        'SELECT partner_id FROM partner_shares WHERE project_id = %s', (project,)
    ).fetchone()[0]
    link_id = conn.execute(
        'SELECT link_id FROM share_links WHERE project_id = %s', (project,)
    ).fetchone()[0]
    (free_id,) = conn.execute('SELECT id FROM users WHERE user_key = %s', (free,)).fetchone()
    return {
        'owner_user_key': owner,
        'partner_id': str(partner_id),
        'link_id': str(link_id),
        'new_partner_user_id': str(free_id),
    }


def sharing_witness(conn: Any, project: uuid.UUID) -> tuple[int, ...]:
    """What a sharing write moves: the partner shares and links, those with the download switched off, the
    links revoked, and a sum of the link keys' hashes (a rotation changes it)."""
    row = conn.execute(
        'SELECT (SELECT count(*) FROM partner_shares WHERE project_id = %(p)s), '
        '(SELECT count(*) FROM partner_shares WHERE project_id = %(p)s AND NOT allow_download), '
        '(SELECT count(*) FROM share_links WHERE project_id = %(p)s), '
        '(SELECT count(*) FROM share_links WHERE project_id = %(p)s AND NOT allow_download), '
        '(SELECT count(*) FROM share_links WHERE project_id = %(p)s AND revoked_at IS NOT NULL), '
        "(SELECT coalesce(sum(hashtext(encode(key_hash, 'hex'))::bigint), 0) FROM share_links "
        'WHERE project_id = %(p)s)',
        {'p': project},
    ).fetchone()
    return tuple(int(v) for v in row)

"""Plans of the album-share statements of ``src/db/repos/album_shares.py`` (pending the wave run: needs PostgreSQL 18).

On the sharing world of ``test_sharing_plans``. Each case runs one function against a recording session, so the
statement planned is the one it sends, and explains it as the application role under row-level security. A write
that arbitrates on a unique key names the key; a read or write by a key names the index it reads.
"""

from __future__ import annotations

import uuid

import pytest
import test_sharing_plans as sharing
from _site_plan import assert_plan, plan_of, plan_of_call

from src.db.repos import album_shares as repo


pytestmark = pytest.mark.db

PG_SEED = sharing.PG_SEED
world = sharing.world
GRANT = uuid.uuid4()
SHARE_PK = 'album_shares_pkey|pk_album_shares'


# (case, call(session, library, owner), the indexes (a|b: either) the plan reads, tables never read in full)
CASES = (
    (
        'ensure share',
        lambda s, lib: repo.ensure_share(s, lib.project, lib.album, details='', created_by=lib.owner),
        ('uq_album_shares_album',),
        ('album_shares',),
    ),
    (
        'update settings',
        lambda s, lib: repo.update_settings(
            s, lib.share, details='', allow_download=True, comments_enabled=True, include_plate_text=False
        ),
        (SHARE_PK,),
        ('album_shares',),
    ),
    ('delete share', lambda s, lib: repo.delete_share(s, lib.share), (SHARE_PK,), ('album_shares',)),
    (
        'put user grant',
        lambda s, lib: repo.put_grant(
            s, lib.project, lib.share, user_key=lib.owner, group_key=None, role='viewer', created_by=None
        ),
        ('uq_share_grants_user',),
        ('share_grants',),
    ),
    (
        'put group grant',
        lambda s, lib: repo.put_grant(
            s, lib.project, lib.share, user_key=None, group_key=1, role='viewer', created_by=None
        ),
        ('uq_share_grants_group',),
        ('share_grants',),
    ),
    (
        'set grant role',
        lambda s, lib: repo.set_grant_role(s, lib.share, GRANT, 'editor'),
        ('uq_share_grants_grant_id|ix_share_grants_share',),
        ('share_grants',),
    ),
    (
        'delete grant',
        lambda s, lib: repo.delete_grant(s, lib.share, GRANT),
        ('uq_share_grants_grant_id|ix_share_grants_share',),
        ('share_grants',),
    ),
    (
        'delete direct grant',
        lambda s, lib: repo.delete_direct_grant(s, lib.share, lib.owner),
        ('uq_share_grants_user|ix_share_grants_user',),
        ('share_grants',),
    ),
    (
        'put exit',
        lambda s, lib: repo.put_exit(s, lib.project, lib.share, lib.owner),
        ('Insert on share_grant_exits', 'Conflict Resolution: NOTHING'),
        (),
    ),
    (
        'forget contributions',
        lambda s, lib: repo.forget_contributions(s, lib.share, [1, 2, 3]),
        ('pk_share_contributions',),
        ('share_contributions',),
    ),
)  # fmt: skip


@pytest.mark.parametrize(
    ('call', 'uses', 'never'), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_a_share_statement_reads_or_arbitrates_on_its_key(world, call, uses, never) -> None:
    lib = world['lib']
    plan = plan_of_call(
        world['conn'],
        lambda s: call(s, lib),
        project=lib.project,
        row=(1,),
        tolerate=True,
        small=False,
    )
    assert_plan(plan, uses, never_scanned=never)


def test_the_group_grant_probe_reaches_the_grants_of_a_share_and_the_members_of_a_group_by_key(
    world,
) -> None:
    lib = world['lib']
    plan = plan_of(
        world['conn'], repo.group_grant_exists_stmt(lib.share, lib.owner), project=lib.project
    )
    assert_plan(
        plan,
        ('ix_share_grants_group|ix_share_grants_share|uq_share_grants_group',),
        never_scanned=('share_grants',),
    )

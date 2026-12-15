"""A person shares a promoted model only with projects they own (issue 490; database tier, pending the wave run).

Two people each own libraries. The share runs as the acting person, so the membership read is the real one, not
the offline stand-in of ``tests/auth/test_cross_project_acts.py``. The system, which acts for no person, names its
consumers itself.
"""

from __future__ import annotations

import psycopg
import pytest
from _accounts_rows import member, person
from fixtures.job_rows import make_project, sql
from promote.test_promote_job import promote

from src.db.session import bind_user_actor
from src.services.training import model_registry


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


async def share(owner, name, consumers):
    return await model_registry.set_sharing(
        owner, name, shared=True, expected_revision=1, consumers=consumers, requested_by='test'
    )


def shares_of(pg, name: str) -> list[tuple]:
    return sql(
        pg,
        'SELECT s.consumer_project_id FROM model_shares s JOIN models m ON m.id = s.model_id '
        'WHERE m.name = %s',
        name,
    )


@pytest.fixture
def two_people(pg) -> dict[str, object]:
    owner, mine, theirs = make_project(pg), make_project(pg), make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        alice, bob = person(conn), person(conn)
        member(conn, owner, alice)
        member(conn, mine, alice)
        member(conn, theirs, bob)
    return {'alice': alice, 'owner': owner, 'mine': mine, 'theirs': theirs}


async def test_a_person_cannot_share_a_model_with_another_persons_project(
    pg, job_env, two_people
) -> None:
    owner = two_people['owner']
    await promote(owner, 'own__owned_det', 1)

    with (
        bind_user_actor(two_people['alice']),
        pytest.raises(model_registry.ModelShareOtherOwnerError),
    ):
        await share(owner, 'own__owned_det', [two_people['mine'], two_people['theirs']])

    assert shares_of(pg, 'own__owned_det') == []  # refused before anything was written


async def test_a_person_shares_with_their_own_other_project(pg, job_env, two_people) -> None:
    owner = two_people['owner']
    await promote(owner, 'own__own_consumer_det', 1)

    with bind_user_actor(two_people['alice']):
        assert await share(owner, 'own__own_consumer_det', [two_people['mine']]) == 2

    assert shares_of(pg, 'own__own_consumer_det') == [(two_people['mine'],)]

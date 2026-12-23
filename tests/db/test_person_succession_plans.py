"""Query plans of following a person through the regroups of a library (``entities.successor_key``), on the people of
``test_sharing_plans``. Needs PostgreSQL 18."""

from __future__ import annotations

import pytest
import test_sharing_plans as sharing
from _plan_seed import analyse
from _site_plan import plan_of

from src.db.repos import person_links


pytestmark = pytest.mark.db

PG_SEED = sharing.PG_SEED  # the cached seed of the library world
world = sharing.world  # its fixture
people_world = sharing.people_world


def test_the_persons_before_and_after_a_regroup_are_read_by_key(people_world) -> None:
    owner = people_world['owner']
    conn, keys = people_world['conn'], people_world['keys']
    conn.execute(
        'UPDATE entities SET successor_key = entity_key - 1 WHERE project_id = %s AND entity_key %% 10 = 0 '
        "AND kind = 'person' AND EXISTS (SELECT 1 FROM entities n WHERE n.entity_key = entities.entity_key - 1)",
        (owner.project,),
    )
    analyse(conn, 'entities')
    bound = {'p': owner.project, 'max_depth': person_links.MAX_REGROUPS}
    earlier = plan_of(
        conn, person_links.EARLIER_PERSONS.bindparams(keys=keys, **bound), project=owner.project
    )
    assert 'ix_entities_successor_key' in earlier, earlier
    now = plan_of(
        conn, person_links.PERSON_NOW.bindparams(key=keys[0], **bound), project=owner.project
    )
    assert 'pk_entities' in now, now
    for plan in (earlier, now):
        assert 'Seq Scan on entities' not in plan, plan

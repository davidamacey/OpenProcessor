"""Plans of the statements a restore sends to keep a share from showing more (pending the wave run: needs
PostgreSQL 18).

``src/db/repos/backup_visibility.py`` reads the database being replaced and narrows the other one. Each case runs
one of its functions against a recording blocking session, so the statement planned is the one it sends, on the
library of 100,000 photos beside its neighbour. The reads of one row a library (policies, settings, the at most
200 keep-out rules a library, merged persons) read their table and are only named here.
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace

import pytest
from _plan_seed import analyse
from _site_plan import LIBRARY_SEED, assert_plan, library, plan_of_call, some

from src.db.repos import (
    backup_settings,
    backup_shares,
    backup_visibility as repo,
    gallery_state,
    jobs,
    photo_state,
)
from src.db.repos.claim_rows import draft_row
from src.domain.claim_builders_library_photo import hidden_set
from src.domain.tallies import timeline_deltas, timeline_key


pytestmark = pytest.mark.db

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
ID = uuid.uuid4()
KEY = 7
NOW = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)


@pytest.fixture(scope='module')
def decided(library):
    """The library with what its rules left behind, which the seed has none of: a decision on two photos in
    five, one in ten of them a release, and 200 running jobs, half of them asked to pause."""
    conn, project = library
    conn.execute(
        'INSERT INTO photo_exclusions (photo_key, project_id, rule_key, decision) '
        "SELECT p.photo_key, p.project_id, r.rule_key, CASE WHEN p.photo_key % 50 = 0 THEN 'released' ELSE 'forced' END "
        'FROM photos p JOIN exclusion_rules r USING (project_id) WHERE p.photo_key % 5 = 0'
    )
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, owner, lease_expires_at, '
        "pause_requested_at) SELECT %s, 'backlog', 'library', 'running', interval '1 hour', 'plan test', 'w', now(), "
        'CASE WHEN g %% 2 = 0 THEN now() END FROM generate_series(1, 200) g',
        (project,),
    )
    analyse(conn, 'photo_exclusions', 'jobs')
    return conn, project


def _call(function, *args):
    return lambda session: function(session, *args)


def _paged(function, *args):
    return lambda session: list(function(session, *args))


_STATE = {
    'b_key': KEY,
    **dict.fromkeys(repo.CARRIED),
    'hidden': True,
    'archived': False,
    'locked': False,
}
_DELTAS = timeline_deltas(None, timeline_key(None, None, True, False))
_CLAIM = {**draft_row(ID, hidden_set(KEY, value=True, op_id=None)), 'at': NOW}
_DECISION = {'photo_key': KEY, 'rule_key': KEY, 'project_id': ID, 'decision': 'forced'}
_CANDIDATE = {'project_id': ID, 'rule_key': KEY, 'photo_key': KEY, 'evidence': 'face', 'score': 1.0}
_RULE = {
    'project_id': ID,
    'rule_id': ID,
    'subject_kind': 'person',
    'subject': {'entity_key': KEY},
    'level': 'block',
    'enabled': True,
    'note': None,
    'revision': 1,
    'created_at': NOW,
    'updated_at': NOW,
}
_POLICY = {'project_id': ID, 'plate_mode': 'read', 'updated_by': 'plan'}
_LOCATION = {'project_id': ID, 'location_policy': 'drop', 'updated_by': 'restore'}


@pytest.mark.parametrize(
    ('call', 'uses', 'never', 'small'),
    [
        (_paged(repo.photo_pages), ('pk_photo_state',), ('photo_state', 'photos'), False),
        (_call(repo.set_state, [_STATE]), ('pk_photo_state',), ('photo_state',), False),
        (_call(gallery_state.recount_persons_of_photos_sync, [KEY]), (), ('faces',), False),
        (
            _paged(repo.album_photo_pages, ID, ID),
            ('uq_entities_entity_id',),
            ('membership_state', 'photos'),
            False,
        ),
        (_paged(repo.person_photo_pages, KEY), (), ('face_state', 'faces', 'photos'), False),
        (
            _paged(repo.decision_pages),
            ('pk_photo_exclusions',),
            ('photo_exclusions', 'photos'),
            False,
        ),
        (
            _call(repo.decisions_of, [KEY, KEY + 1]),
            ('pk_photo_exclusions',),
            ('photo_exclusions',),
            False,
        ),
        (_call(repo.put_decisions, [_DECISION]), ('pk_photo_exclusions',), (), True),
        (
            _paged(repo.candidate_pages),
            ('pk_exclusion_candidates',),
            ('exclusion_candidates', 'photos'),
            True,
        ),
        (
            _paged(repo.shared_member_pages),
            # the weight index leads with the same entity_key: the photos of the shared albums only
            ('pk_membership_state|ix_membership_state_weight',),
            ('membership_state', 'photos'),
            True,
        ),
        (
            _call(repo.members_held, [ID], [ID], [ID, uuid.uuid4()]),
            ('uq_entities_entity_id',),
            ('membership_state', 'photos'),
            False,
        ),
        (_call(repo.entity_keys, [ID], [ID]), ('uq_entities_entity_id',), ('entities',), False),
        (_call(repo.put_rules, [_RULE]), ('uq_exclusion_rules_rule_id',), (), False),
        (_call(repo.put_policies, [_POLICY]), ('pk_privacy_policies',), (), False),
        (_call(repo.put_locations, [_LOCATION]), ('pk_project_settings',), (), False),
        (
            _call(repo.unwithdrawn_claims, [KEY], 'capture_corrected'),
            ('ix_claims_photo',),
            ('claims',),
            True,
        ),
    ],
    ids=[
        'photo pages',
        'set state',
        'recount persons',
        'album photos',
        'person photos',
        'decision pages',
        'decisions of',
        'put decisions',
        'candidate pages',
        'shared members',
        'members held',
        'entity keys',
        'put rules',
        'put policies',
        'put locations',
        'claims that count',
    ],
)
def test_a_restore_visibility_statement_reads_its_index(decided, call, uses, never, small) -> None:
    conn, _project = decided
    plan = plan_of_call(conn, call, sync=True, small=small)
    assert_plan(plan, uses, never_scanned=never)


NAMED = (
    (
        'photos named',
        lambda k: _call(repo.photos_named, [k.project], k.images),
        'uq_photos_image_id',
        ('photos', 'photo_state'),
    ),
    (
        'candidates held',
        lambda k: _call(repo.candidates_held, [k.rule], k.photos),
        'uq_exclusion_candidates_rule_photo_evidence_face|ix_exclusion_candidates_photo',
        ('exclusion_candidates',),
    ),
    (
        'drop a release',
        lambda k: _call(repo.drop_releases, [{'b_photo': k.photos[0], 'b_rule': k.rule}]),
        'pk_photo_exclusions',
        ('photo_exclusions',),
    ),
    ('take back a pause', lambda k: _call(jobs.withdraw_pause, k.job), 'pk_jobs', ('jobs',)),
)


@pytest.mark.parametrize(
    ('call', 'uses', 'never'), [n[1:] for n in NAMED], ids=[n[0] for n in NAMED]
)
def test_a_restore_statement_that_names_rows_reads_them_by_their_key(
    decided, call, uses, never
) -> None:
    """With the keys of rows that exist: the planner prices a key of no row as cheap by any index."""
    conn, project = decided
    names = SimpleNamespace(
        project=project,
        images=some(conn, project, 'image_id', 'photos'),
        photos=some(conn, project, 'photo_key', 'exclusion_candidates'),
        rule=some(conn, project, 'rule_key', 'exclusion_candidates')[0],
        job=some(conn, project, 'id', 'jobs')[0],
    )
    assert_plan(plan_of_call(conn, call(names), sync=True), (uses,), never_scanned=never)


@pytest.mark.parametrize(
    ('nth', 'uses', 'never'),
    [(0, 'pk_membership_state', 'membership_state'), (1, 'pk_entity_state', 'entity_state')],
    ids=['the membership', 'the album count'],
)
def test_taking_a_photo_out_of_a_shared_album_reads_the_keys(library, nth, uses, never) -> None:
    conn, _project = library
    call = _call(repo.remove_members, [{'b_entity': KEY, 'b_photo': KEY}])
    assert_plan(plan_of_call(conn, call, sync=True, nth=nth), (uses,), never_scanned=(never,))


@pytest.mark.parametrize(
    'call',
    [
        _call(repo.project_ids),
        _call(repo.policy_rows),
        _call(repo.location_rows),
        _call(repo.rule_rows),
        _call(repo.rule_keys),
        _call(repo.merged_persons),
        _call(repo.append_claims, [_CLAIM]),
        _call(repo.add_candidates, [_CANDIDATE]),
        _call(backup_settings.features_edited, 'op-settings-import'),
        _call(photo_state.insert_timeline_sync, ID, _DELTAS),
    ],
    ids=[
        'projects',
        'policies',
        'locations',
        'rules',
        'rule keys',
        'merged persons',
        'claims',
        'candidates',
        'edited features',
        'timeline deltas',
    ],
)
def test_a_whole_read_or_an_insert_of_the_restore_is_one_statement_the_server_accepts(
    library, call
) -> None:
    conn, _project = library
    assert plan_of_call(conn, call, sync=True)


@pytest.mark.parametrize(
    ('nth', 'table'),
    [(0, 'photo_places'), (1, 'analysis_ledger')],
    ids=['the place words', 'the place job'],
)
def test_forgetting_a_moved_photos_place_reads_the_keys(library, nth, table) -> None:
    conn, _project = library
    plan = plan_of_call(conn, _call(repo.forget_places, [KEY]), sync=True, nth=nth)
    assert_plan(plan, (f'pk_{table}',), never_scanned=(table,))


def test_the_sharing_pages_walk_their_key(library) -> None:
    conn, _project = library
    shared = backup_shares.SHARE_ACTIVITY
    for call, index in (
        (
            lambda s: list(
                backup_shares.keyset_pages(s, repo._photo_states(), repo._STATE.c.photo_key)
            ),
            'pk_photo_state',
        ),
        (_call(backup_shares.live_rows, shared, [ID]), 'uq_share_activity_activity_id'),
        (_call(backup_shares.delete_rows, shared, [KEY]), 'pk_share_activity'),
    ):
        assert_plan(plan_of_call(conn, call, sync=True, small=True), (index,))

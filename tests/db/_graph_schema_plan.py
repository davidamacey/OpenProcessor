"""The objects of revision 0051_knowledge_graph, written by hand from ``docs/design/photo_library/knowledge_graph_plan.md`` section 6.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_knowledge_graph_offline.py`` compares the models and the rendered revision with these sets;
``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py`` merge them into the whole-schema
comparisons and compare the migrated database.
"""

from __future__ import annotations


TABLES = {'entity_relations', 'place_details', 'group_details', 'holiday_details'}

COLUMNS = {
    'entity_relations': (
        'project_id',
        'src_key',
        'relation',
        'dst_key',
        'weight',
        'basis',
        'n_events',
        'n_days',
        'n_photos',
        'first_at',
        'last_at',
        'support',
        'analyser_id',
        'built_on',
    ),
    'place_details': (
        'entity_key',
        'project_id',
        'analyser_id',
        'place_kind',
        'place_key',
        'centre_lat',
        'centre_lon',
        'radius_m',
        'first_seen',
        'last_seen',
        'visit_days',
        'active_from',
        'active_to',
        'source',
    ),
    'group_details': (
        'entity_key',
        'project_id',
        'analyser_id',
        'member_count',
        'n_gatherings',
        'n_days',
        'first_at',
        'last_at',
        'level',
    ),
    'holiday_details': (
        'entity_key',
        'project_id',
        'analyser_id',
        'holiday_key',
        'country_code',
        'subdivision',
    ),
}

# the column that says why an event or trip counts as away
ADDED_COLUMNS = {'event_details': ('away_evidence',)}

# the closed lists, as the plan fixes them
RELATIONS = (
    'present_at',
    'with',
    'at',
    'within',
    'member',
    'gathered_at',
    'celebrates',
    'birthday_of',
    'about',
)
BASES = ('located', 'estimated', 'timezone', 'inferred', 'setting')
PLACE_KINDS = ('locality', 'admin1', 'country', 'home', 'work', 'frequent')
PLACE_SOURCES = ('gazetteer', 'inferred', 'setting')
AWAY_EVIDENCE = ('located', 'estimated', 'timezone')

# the lists that grow: the table, the constraint, the values added to the list of revision 0050
WIDENED = {
    ('entities', 'ck_entities_kind'): ('frequent_place', 'social_group', 'holiday'),
    ('analysers', 'ck_analysers_kind'): ('graph',),
    ('memory_details', 'ck_memory_details_kind'): ('group', 'last_seen'),
}

# one index per planned query: the diff read and the top relations of a source (G2), the reverse reads and the
# cascade of a deleted target, the events a relation supports (G4), the details (G17), the groups list (G16)
BTREE_INDEXES = {
    'ix_entity_relations_src',
    'ix_entity_relations_dst',
    'ix_place_details_kind',
    'ix_group_details_list',
}
GIN_INDEXES = {'ix_entity_relations_support'}
UNIQUE_INDEXES = {'uq_place_details_key', 'uq_holiday_details_key'}
# the partial ones: the gazetteer key of a place, and the located photos (G5, G6), built concurrently
PARTIAL_INDEXES = {'uq_place_details_key', 'ix_photo_state_located_taken'}
# the whole-schema comparison's "plain" set: every one of these without a WHERE
PLAIN_INDEXES = BTREE_INDEXES | GIN_INDEXES | {'uq_holiday_details_key'}

NAMED_CHECKS = {
    'ck_entity_relations_relation',
    'ck_entity_relations_basis',
    'ck_entity_relations_not_self',
    'ck_entity_relations_counts',
    'ck_entity_relations_weight',
    'ck_place_details_place_kind',
    'ck_place_details_source',
    'ck_event_details_away_evidence',
}

POLICIES = {(t, f'p_{t}_project') for t in TABLES}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, a no action
FOREIGN_KEYS = {
    ('entity_relations', 'project_id', 'projects', 'c'),
    ('entity_relations', 'src_key', 'entities', 'c'),
    ('entity_relations', 'dst_key', 'entities', 'c'),
    ('entity_relations', 'analyser_id', 'analysers', 'a'),
    *(
        (t, 'project_id', 'projects', 'c')
        for t in ('place_details', 'group_details', 'holiday_details')
    ),
    *(
        (t, 'entity_key', 'entities', 'c')
        for t in ('place_details', 'group_details', 'holiday_details')
    ),
    *(
        (t, 'analyser_id', 'analysers', 'a')
        for t in ('place_details', 'group_details', 'holiday_details')
    ),
}

# the definer function that reads the GIN index for the bound project
FUNCTIONS = {'op_relations_touching'}

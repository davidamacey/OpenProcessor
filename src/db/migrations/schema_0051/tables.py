"""The four tables of revision 0051 (``docs/design/photo_library/knowledge_graph_plan.md`` section 6).

Each has ``project_id`` and the forced row-level-security policy of ``schema_0010``. The closed lists are copied
here, frozen (a released revision never reads a constant that may change); ``tests/storage/test_knowledge_graph_offline.py``
holds them equal to the model constants of the day. A relation or a detail row goes with its entities
(``ON DELETE CASCADE``), so forgetting a person or deleting an event takes its relations in the same
transaction.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, closed_set, pk


RELATIONS_0051 = (
    'present_at', 'with', 'at', 'within', 'member', 'gathered_at', 'celebrates', 'birthday_of', 'about',
)  # fmt: skip
BASES_0051 = ('located', 'estimated', 'timezone', 'inferred', 'setting')
PLACE_KINDS_0051 = ('locality', 'admin1', 'country', 'home', 'work', 'frequent')
PLACE_SOURCES_0051 = ('gazetteer', 'inferred', 'setting')

_ANALYSER = 'analyser_id integer NOT NULL -> analysers(analyser_id)'
_ENTITY = 'entity_key bigint NOT NULL -> entities(entity_key) CASCADE'

ENTITY_RELATIONS = Table(
    'entity_relations',
    (
        PROJECT,
        'src_key bigint NOT NULL -> entities(entity_key) CASCADE',
        'relation text NOT NULL',
        'dst_key bigint NOT NULL -> entities(entity_key) CASCADE',
        'weight real NOT NULL',
        'basis text NULL',
        'n_events integer NOT NULL DEFAULT 0',
        'n_days integer NOT NULL DEFAULT 0',
        'n_photos integer NOT NULL DEFAULT 0',
        'first_at timestamp without time zone NULL',
        'last_at timestamp without time zone NULL',
        "support bigint[] NOT NULL DEFAULT '{}'",
        _ANALYSER,
        'built_on date NOT NULL',
    ),
    (
        pk('src_key', 'relation', 'dst_key'),
        ck('relation', closed_set('relation', RELATIONS_0051)),
        ck('basis', f'basis IS NULL OR {closed_set("basis", BASES_0051)}'),
        ck('not_self', 'src_key <> dst_key'),
        ck('counts', 'n_events >= 0 AND n_days >= 0 AND n_photos >= 0'),
        ck('weight', 'weight >= 0'),
    ),
)

PLACE_DETAILS = Table(
    'place_details',
    (
        _ENTITY,
        PROJECT,
        _ANALYSER,
        'place_kind text NOT NULL',
        'place_key text NULL',
        'centre_lat double precision NULL',
        'centre_lon double precision NULL',
        'radius_m real NULL',
        'first_seen date NULL',
        'last_seen date NULL',
        'visit_days integer NOT NULL DEFAULT 0',
        'active_from date NULL',
        'active_to date NULL',
        'source text NOT NULL',
    ),
    (
        pk('entity_key'),
        ck('place_kind', closed_set('place_kind', PLACE_KINDS_0051)),
        ck('source', closed_set('source', PLACE_SOURCES_0051)),
    ),
)

GROUP_DETAILS = Table(
    'group_details',
    (
        _ENTITY,
        PROJECT,
        _ANALYSER,
        'member_count smallint NOT NULL',
        'n_gatherings integer NOT NULL',
        'n_days integer NOT NULL',
        'first_at date NULL',
        'last_at date NULL',
        'level smallint NOT NULL',
    ),
    (pk('entity_key'),),
)

HOLIDAY_DETAILS = Table(
    'holiday_details',
    (
        _ENTITY,
        PROJECT,
        _ANALYSER,
        'holiday_key text NOT NULL',
        'country_code char(2) NOT NULL',
        'subdivision text NULL',
    ),
    (pk('entity_key'),),
)

TABLES: tuple[Table, ...] = (ENTITY_RELATIONS, PLACE_DETAILS, GROUP_DETAILS, HOLIDAY_DETAILS)

# Each index is named for the query that needs it (plan section 9: G2 to G4 read ``entity_relations``, G17 the details).
INDEXES: tuple[str, ...] = (
    # G2: a stage's diff read of one relation by source key; a source's top relations (newest first); the
    # reunion read. Leads with the project, so it also covers the project foreign key.
    (
        'CREATE INDEX ix_entity_relations_src ON entity_relations '
        '(project_id, relation, src_key, last_at DESC)'
    ),
    # reverse reads (the groups of a person, the events at a place, the memories about an entity) and the
    # cascade of a deleted target
    'CREATE INDEX ix_entity_relations_dst ON entity_relations (dst_key, relation, last_at DESC)',
    # G4: the relations a changed or deleted event supported, ``support && :events``. Array overlap is not
    # leakproof, so the application role reads it through ``op_relations_touching`` (``definer.py``); the
    # project and relation lead as uuid and text operator classes of btree_gin.
    (
        'CREATE INDEX ix_entity_relations_support ON entity_relations '
        'USING gin (project_id, relation, support)'
    ),
    # G17: the place of a gazetteer key in the project, and the places of one kind
    (
        'CREATE UNIQUE INDEX uq_place_details_key ON place_details (project_id, place_key) '
        'WHERE place_key IS NOT NULL'
    ),
    'CREATE INDEX ix_place_details_kind ON place_details (project_id, place_kind, entity_key)',
    # G16, G17: the groups list, most days first, keyset
    (
        'CREATE INDEX ix_group_details_list ON group_details '
        '(project_id, n_days DESC, entity_key DESC)'
    ),
    # G17: the holiday of a key in the project
    'CREATE UNIQUE INDEX uq_holiday_details_key ON holiday_details (project_id, holiday_key)',
)

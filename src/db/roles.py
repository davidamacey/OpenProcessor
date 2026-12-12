"""Database roles, what only a superuser may create, and the grants.

The rule (02a section 1.5): the superuser bootstrap creates the roles and everything the schema
owner may not create; the owner role runs the migrations and grants. The owner has no ``CREATE`` on
the database (PostgreSQL 18, ``GRANT``: ``CREATE`` on a database allows new schemas and, with it,
installing even a trusted extension), so those two live here.

``ensure_roles`` runs as the bootstrap superuser, in the maintenance database, and is idempotent:
it creates the schema owner (not a superuser; ``BYPASSRLS`` only so ``pg_dump`` sees every row),
the application role (not the table owner, ``NOBYPASSRLS``) and the vector role (``op_vector``,
``NOBYPASSRLS``, granted to nobody, 15a section 6.1), the text-search role (``op_text_owner``: no
login, no attribute, 15b section 8) with the owner's membership ``WITH SET`` so a migration can
``SET ROLE`` to it, and sets the per-role session limits.
``prepare_database`` runs as the superuser in the target database: the owner takes ``public``, the
extensions ``pg_trgm``, ``btree_gin``, ``fuzzystrmatch``, ``vector``, ``pg_stat_statements`` and ``unaccent`` are installed, and the schemas ``vec`` (owned by
the owner role) and ``txt`` (owned by the text-search role) are created. ``apply_grants`` runs as the
owner after the schema is at head and re-applies the application role's rights, so a table a new
revision adds is covered without a default-privilege rule, and gives the vector role its schema and
its reference to ``projects`` and the application role its way into ``txt``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from psycopg import sql

from src.db import vector_ddl


if TYPE_CHECKING:
    from psycopg import Connection

    from src.config.database import DatabaseSettings

# Settings applied with ALTER ROLE so they hold for every new session of the role, wherever it
# connects from. The application role keeps short limits so a runaway request query ends in
# seconds; job workers raise their own at connect time.
APP_ROLE_SETTINGS = {
    'idle_in_transaction_session_timeout': '60s',
    'statement_timeout': '30s',
    # a request that waits for a lock is told 503 ``database_busy`` after this; it adds to the pool
    # waits (``src/db/engine.py`` POOL_TIMEOUT_S), and both together stay under the 6 s bar
    'lock_timeout': '2s',
    'timezone': 'UTC',
    # Every statement of the role is a short OLTP read or write. JIT is decided on the plan's cost
    # estimate, and "for short queries the added overhead of performing JIT compilation will often
    # be higher than the time it can save" (https://www.postgresql.org/docs/18/jit-decision.html):
    # a 2 ms timeline read whose estimate crossed jit_inline_above_cost spent 550-800 ms in LLVM,
    # which a statement_timeout does not interrupt.
    'jit': 'off',
    # A vchordrq scan needs one probe count per level of lists ("need 1 probes, but 0 probes provided"
    # otherwise). Every search sets its own for the transaction (src/services/vector_index/paths.py);
    # this default keeps any other ordered read of a vector table valid (Immich sets the same).
    'vchordrq.probes': '1',
}
OWNER_ROLE_SETTINGS = {
    'idle_in_transaction_session_timeout': '5min',
    'statement_timeout': '0',
    'lock_timeout': '60s',
    'timezone': 'UTC',
}


TEXT_OWNER = 'op_text_owner'
TEXT_SCHEMA = 'txt'


class BootstrapError(RuntimeError):
    """A step only the superuser can take cannot be taken: the database is not usable."""


# All installed by ``prepare_database``. ``pg_trgm``, ``btree_gin``, ``fuzzystrmatch``, ``pg_stat_statements``
# and ``unaccent`` ship with PostgreSQL (contrib; ``pg_trgm``, ``btree_gin``, ``fuzzystrmatch`` and
# ``unaccent`` are "trusted"; ``pg_stat_statements`` collects only when the compose file preloads it). ``vchord`` (VectorChord, the
# ``vchordrq`` index of every vector table) and pgvector's ``vector`` type it requires ship in the
# product's image (docker/postgres); ``CASCADE`` creates ``vector`` with it ("CASCADE also creates
# pgvector's vector extension", https://vchord.pgsty.com/docs/vchord/getting-started/installation/).
# VectorChord must be loaded at server start: ``CREATE EXTENSION vchord`` stops with "vchord must be
# loaded via shared_preload_libraries" otherwise, so the bootstrap checks the setting first and names it.
# A server that offers one fewer is not a server the record can run on.
# ``pg_stat_statements`` goes in schema ``stats``, owned by the superuser: its reset function is
# superuser-only, so in ``public`` the owner's GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public
# (apply_grants) would be refused for it. Members of pg_read_all_stats read the view
# (https://www.postgresql.org/docs/18/pgstatstatements.html).
STATS_SCHEMA = 'stats'
_REQUIRED_EXTENSIONS = (
    ('pg_trgm', 'the text-search indexes', 'public'),
    ('btree_gin', 'the project-led text-search indexes', 'public'),
    (
        'fuzzystrmatch',
        'the two-edit text search (levenshtein_less_equal of txt.near_folds)',
        'public',
    ),
    ('vchord', 'the per-space vector tables and their indexes', 'public'),
    ('pg_stat_statements', 'the per-statement statistics of the server', STATS_SCHEMA),
    ('unaccent', 'the accent-blind word search', 'public'),
)
_PRELOADED_EXTENSIONS = frozenset({'vchord'})
_IMAGE_HINT = 'run the image built from docker/postgres (docker-compose.yml, postgres service)'


def _role_exists(conn: Connection, name: str) -> bool:
    return conn.execute('SELECT 1 FROM pg_roles WHERE rolname = %s', (name,)).fetchone() is not None


def _upsert_role(conn: Connection, name: str, password: str, attributes: str) -> None:
    verb = 'ALTER' if _role_exists(conn, name) else 'CREATE'
    conn.execute(
        sql.SQL('{} ROLE {} WITH LOGIN {} PASSWORD {}').format(
            sql.SQL(verb), sql.Identifier(name), sql.SQL(attributes), sql.Literal(password)
        )
    )


def _apply_role_settings(conn: Connection, name: str, settings: dict[str, str]) -> None:
    for key, value in settings.items():
        conn.execute(
            sql.SQL('ALTER ROLE {} SET {} = {}').format(
                sql.Identifier(name), sql.Identifier(key), sql.Literal(value)
            )
        )


def _ensure_text_owner(conn: Connection, settings: DatabaseSettings) -> None:
    """The role that owns schema ``txt`` and the search copies; nothing can log in as it.

    The creating role gets ``ADMIN`` on a role it creates with ``SET FALSE`` (PostgreSQL 18, role
    attributes), so a non-superuser bootstrap (a managed service's master user) grants itself ``SET``
    before it creates the schema the role owns. The owner role gets ``SET`` and nothing else.
    """
    if not _role_exists(conn, TEXT_OWNER):
        conn.execute(
            sql.SQL(
                'CREATE ROLE {} NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS'
            ).format(sql.Identifier(TEXT_OWNER))
        )
    superuser = conn.execute(
        'SELECT rolsuper FROM pg_roles WHERE rolname = current_user'
    ).fetchone()
    if superuser is not None and not superuser[0]:
        conn.execute(
            sql.SQL('GRANT {} TO CURRENT_USER WITH SET TRUE').format(sql.Identifier(TEXT_OWNER))
        )
    conn.execute(
        sql.SQL('GRANT {} TO {} WITH ADMIN FALSE, INHERIT FALSE, SET TRUE').format(
            sql.Identifier(TEXT_OWNER), sql.Identifier(settings.owner_user)
        )
    )


def ensure_roles(conn: Connection, settings: DatabaseSettings) -> None:
    """Create or refresh the owner and application roles. ``conn`` is a superuser, autocommit."""
    _upsert_role(
        conn,
        settings.owner_user,
        settings.password('owner'),
        'NOSUPERUSER NOCREATEDB NOCREATEROLE BYPASSRLS',
    )
    _upsert_role(
        conn,
        settings.app_user,
        settings.password('app'),
        'NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS',
    )
    _upsert_role(
        conn,
        settings.user('vector'),
        settings.password('vector'),
        vector_ddl.ROLE_ATTRIBUTES,
    )
    _ensure_text_owner(conn, settings)
    _apply_role_settings(conn, settings.owner_user, OWNER_ROLE_SETTINGS)
    _apply_role_settings(conn, settings.app_user, APP_ROLE_SETTINGS)
    _apply_role_settings(conn, settings.user('vector'), vector_ddl.ROLE_SETTINGS)


def _extension_available(conn: Connection, name: str) -> bool:
    row = conn.execute('SELECT 1 FROM pg_available_extensions WHERE name = %s', (name,)).fetchone()
    return row is not None


def _preloaded_libraries(conn: Connection) -> set[str]:
    """The libraries the server loaded at start, by bare name (``vchord.so`` and ``"vchord"`` are ``vchord``)."""
    row = conn.execute("SELECT current_setting('shared_preload_libraries')").fetchone()
    names = (part.strip().strip('"') for part in str(row[0] if row else '').split(','))
    return {name.removesuffix('.so') for name in names if name}


def _install_extensions(conn: Connection) -> None:
    conn.execute(sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(sql.Identifier(STATS_SCHEMA)))
    preloaded = _preloaded_libraries(conn)
    for name, needed_for, schema in _REQUIRED_EXTENSIONS:
        if not _extension_available(conn, name):
            raise BootstrapError(
                f'the PostgreSQL server does not offer the extension {name}, which {needed_for} need: '
                f'{_IMAGE_HINT}'
            )
        if name in _PRELOADED_EXTENSIONS and name not in preloaded:
            raise BootstrapError(
                f'the PostgreSQL server did not load {name} at start, which {needed_for} need: add it '
                f'to shared_preload_libraries and restart the server ({_IMAGE_HINT}; its command '
                f'preloads it)'
            )
        conn.execute(
            sql.SQL('CREATE EXTENSION IF NOT EXISTS {} WITH SCHEMA {} CASCADE').format(
                sql.Identifier(name), sql.Identifier(schema)
            )
        )


def prepare_database(conn: Connection, settings: DatabaseSettings) -> None:
    """Take the steps the owner may not. Run as the superuser, in the target database.

    ``CREATE SCHEMA`` and ``CREATE EXTENSION`` need ``CREATE`` on the database
    (https://www.postgresql.org/docs/18/sql-createschema.html,
    https://www.postgresql.org/docs/18/sql-createextension.html), which the owner role does not
    have. ``vec`` is owned by the owner role (``AUTHORIZATION``), so the owner can grant on it and
    drop it; the vector role gets ``USAGE, CREATE`` from ``apply_grants``.
    """
    owner = sql.Identifier(settings.owner_user)
    conn.execute(sql.SQL('ALTER SCHEMA public OWNER TO {}').format(owner))
    for role in (settings.app_user, settings.user('vector')):
        conn.execute(
            sql.SQL('GRANT CONNECT ON DATABASE {} TO {}').format(
                sql.Identifier(settings.name), sql.Identifier(role)
            )
        )
    _install_extensions(conn)
    schema = sql.Identifier(vector_ddl.SCHEMA)
    conn.execute(sql.SQL('CREATE SCHEMA IF NOT EXISTS {} AUTHORIZATION {}').format(schema, owner))
    conn.execute(sql.SQL('ALTER SCHEMA {} OWNER TO {}').format(schema, owner))
    # The backups (pg_dump as the owner role) must read ``txt`` and ``vec`` tables the owner does not
    # own; the predefined role gives USAGE and SELECT on every schema and table, read only
    # (https://www.postgresql.org/docs/18/predefined-roles.html). Only a superuser can grant it,
    # so it belongs here and not in a migration; the bootstrap runs on every upgrade.
    conn.execute(sql.SQL('GRANT pg_read_all_data TO {}').format(owner))
    text_schema, text_owner = sql.Identifier(TEXT_SCHEMA), sql.Identifier(TEXT_OWNER)
    conn.execute(
        sql.SQL('CREATE SCHEMA IF NOT EXISTS {} AUTHORIZATION {}').format(text_schema, text_owner)
    )
    conn.execute(sql.SQL('ALTER SCHEMA {} OWNER TO {}').format(text_schema, text_owner))


def apply_grants(conn: Connection, settings: DatabaseSettings) -> None:
    """Give the application role data rights and nothing else. Run as the owner."""
    app = sql.Identifier(settings.app_user)
    for statement in (
        'GRANT USAGE ON SCHEMA public TO {}',
        # the per-space vector tables are made in this schema by op_vector, which grants the table rights
        'GRANT USAGE ON SCHEMA vec TO {}',
        'GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {}',
        'GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {}',
        'GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO {}',
        # The schema check reads the revision; only a migration may change it.
        'REVOKE INSERT, UPDATE, DELETE ON alembic_version FROM {}',
        # The audit log is append only for the application role: a table privilege is checked before row
        # security, so UPDATE, DELETE and TRUNCATE are refused outright instead of matching no row
        # (https://www.postgresql.org/docs/18/sql-revoke.html, https://www.postgresql.org/docs/18/ddl-priv.html).
        # The retention prune is the SECURITY DEFINER ``op_audit_prune``, which runs as the owner.
        'REVOKE UPDATE, DELETE, TRUNCATE ON audit_events FROM {}',
    ):
        conn.execute(sql.SQL(statement).format(app))
    # The vector role makes tables in ``vec`` and references ``projects``; the owner owns both.
    for statement in vector_ddl.role_grants():
        conn.execute(sql.SQL(statement))
    _grant_text_search(conn, app)


# The functions of ``txt``, which ``src/db/sql/txt_search.sql`` creates and a test compares with this list:
# seven definer functions that read or write the copies, ``near_folds`` (the two-edit search) and the pure
# helpers ``deletion_keys`` and ``lookalike_key`` they and the writer share. The application is granted these and
# nothing on the two tables: it reads and writes the copies through the functions only (15b section 8).
TEXT_FUNCTIONS = (
    'fragment_items(text, integer)',
    'word_items(text[], integer)',
    'fuzzy_items(text, real, integer)',
    'box_text_has(bigint, text)',
    'line_text_has(bigint, text[])',
    'put_box_text(bigint[], text[])',
    'put_line_text(bigint[], text[])',
    'deletion_keys(text, integer)',
    'near_folds(text, integer, integer)',
    'box_text_count(bigint[], integer)',
    'lookalike_key(text)',
)


def _grant_text_search(conn: Connection, app: sql.Identifier) -> None:
    """``USAGE`` on ``txt`` and ``EXECUTE`` on its functions, given as the schema's owner.

    The owner role is a member of the text-search role ``WITH SET``, so it ``SET ROLE``s to it for
    the grants; the functions exist once ``0011`` has run, which is when this is called.
    """
    if not conn.execute(
        'SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace WHERE n.nspname = %s',
        (TEXT_SCHEMA,),
    ).fetchone():
        return
    conn.execute(sql.SQL('SET ROLE {}').format(sql.Identifier(TEXT_OWNER)))
    try:
        conn.execute(
            sql.SQL('GRANT USAGE ON SCHEMA {} TO {}').format(sql.Identifier(TEXT_SCHEMA), app)
        )
        for function in TEXT_FUNCTIONS:
            conn.execute(
                sql.SQL('GRANT EXECUTE ON FUNCTION {}.{} TO {}').format(
                    sql.Identifier(TEXT_SCHEMA), sql.SQL(function), app
                )
            )
    finally:
        conn.execute('RESET ROLE')

"""What revision 0047 changes in ``photo_signals`` and the reads of colours.

A photo's colours move from the array ``photo_signals.colours`` to the rows of ``photo_colours``, so one truth holds
them (plan ``docs/design/colour_naming_v2_plan.md`` section 5). ``photo_signals`` keeps ``colours_read``: the signals
branch counted colours under the current rule. The old rule's colours are not kept and not mixed with the new
rule's: every existing row is ``colours_read = false`` and a re-ingest reads them again.

The steps follow PostgreSQL 18 ALTER TABLE: ``ADD COLUMN`` with a constant default changes the catalogue and rewrites
nothing, ``DROP COLUMN`` leaves the space to be reused (https://www.postgresql.org/docs/18/sql-altertable.html);
``DROP COLUMN`` also drops the GIN index on the column. ``ix_photo_signals_no_colours`` is built again over
``NOT colours_read`` (partial indexes, https://www.postgresql.org/docs/18/indexes-partial.html). The definer function
of the GIN index goes with it (``schema_0024/definer_reads.py``); the colour filter reads ``photo_colours`` by its
own index, ``ix_photo_colours_strength``, which serves ``colour = ANY(...)`` for the project and, read in order,
the list of one colour by strength (PostgreSQL 18, multicolumn and descending indexes,
https://www.postgresql.org/docs/18/indexes-ordering.html). ``colour = ANY`` is an ``int2`` equality, which is
leakproof, so the planner may use the index below row-level security.
"""

from __future__ import annotations

from src.db.migrations.schema_0024 import definer_reads


#: The definer function of revision 0024 that read the dropped GIN index; it goes with the array column.
DROPPED_FUNCTIONS: tuple[str, ...] = ('op_photos_with_colours(smallint[])',)
_WITH_COLOURS = DROPPED_FUNCTIONS[0]

UP: tuple[str, ...] = (
    'ALTER TABLE photo_signals ADD COLUMN colours_read boolean NOT NULL DEFAULT false',
    'DROP INDEX ix_photo_signals_no_colours',
    f'DROP FUNCTION public.{_WITH_COLOURS}',
    'ALTER TABLE photo_signals DROP COLUMN colours',
    # C2, what ``GET colours`` counts: the photos whose colours are not read yet
    (
        'CREATE INDEX ix_photo_signals_no_colours ON photo_signals (project_id, photo_key) '
        'WHERE NOT colours_read'
    ),
)

# C1 and C1b, after the table exists: the filter ``colour = ANY`` of one project, and the ranked list of one colour
INDEXES: tuple[str, ...] = (
    'CREATE INDEX ix_photo_colours_project_id ON photo_colours (project_id)',
    (
        'CREATE INDEX ix_photo_colours_strength '
        'ON photo_colours (project_id, colour, strength DESC, photo_key DESC)'
    ),
)


def _function_index() -> int:
    return definer_reads.SIGNATURES.index(_WITH_COLOURS)


def down() -> tuple[str, ...]:
    """The array column, the GIN index over it and the definer function as 0031 and 0024 made them; the colours
    of the rows are not written back (the array is empty of values, ``NULL``: not counted)."""
    return (
        'DROP INDEX ix_photo_signals_no_colours',
        'ALTER TABLE photo_signals ADD COLUMN colours smallint[] NULL',
        'ALTER TABLE photo_signals DROP COLUMN colours_read',
        'CREATE INDEX ix_photo_signals_colours ON photo_signals USING gin (project_id, colours)',
        (
            'CREATE INDEX ix_photo_signals_no_colours ON photo_signals (project_id, photo_key) '
            'WHERE colours IS NULL'
        ),
        definer_reads.CREATE_STATEMENTS[_function_index()],
        f'REVOKE ALL ON FUNCTION public.{_WITH_COLOURS} FROM PUBLIC',
    )

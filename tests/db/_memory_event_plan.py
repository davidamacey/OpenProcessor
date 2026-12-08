"""The objects of revision 0029_memory_event_key, written by hand from the decision of lane FX4.

Written out, not read from the models or the migration, so a model and a migration that drift together still
fail. The offline schema tests compare the models and the rendered revision with these sets; the whole-schema
database tests merge them into their comparisons.
"""

from __future__ import annotations


# columns the revision appends to tables that exist
ADDED_COLUMNS = {'memory_details': ('event_entity_key',)}

PARTIAL_INDEXES = {'ix_memory_details_event'}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: n set null
FOREIGN_KEYS = {('memory_details', 'event_entity_key', 'entities', 'n')}

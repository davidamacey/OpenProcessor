"""The SQL form of the metadata utility rule, for the one statement that sets ``photo_state.utility_by_metadata``
for every stored photo at once (revision 0020a, which holds that statement: only the state writer writes a counted
table outside the migrations).

The rules and their patterns are ``src/domain/utility_metadata.py``; the writer of the column
(:func:`src.db.repos.photo_state.store_photo_states`) calls the Python function of that module, this module
builds the same test from the same constants so a set-based backfill gives the same answer.
``tests/library/test_utility_flag_db.py`` proves the two agree on every rule.
"""

from __future__ import annotations


__all__ = []

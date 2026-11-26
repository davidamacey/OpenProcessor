"""The SQL form of the metadata utility rule, for the one statement that sets ``photo_state.utility_by_metadata``
for every stored photo at once (the migration that added the column).

The rules and their patterns are ``src/domain/utility_metadata.py``; the writer of the column
(:func:`src.db.repos.photo_state.store_photo_states`) calls the Python function of that module, this module
builds the same test from the same constants so a set-based backfill gives the same answer.
``tests/library/test_utility_flag_db.py`` proves the two agree on every rule.
"""

from __future__ import annotations

from src.domain import utility_metadata as um


def metadata_utility_test(photo: str = 'p', capture: str = 'c') -> str:
    """A boolean SQL expression over ``photos`` aliased ``photo`` and ``photo_capture`` aliased ``capture``
    (left-joined, so a photo with no capture row has no camera): the photo is a capture or a scan by
    what its file says."""
    base = f"substring({photo}.source_identifier from '{um.BASENAME_PATTERN}')"
    no_camera = (
        f"COALESCE({capture}.camera_make, '') = '' AND COALESCE({capture}.camera_model, '') = ''"
    )
    return (
        f"({capture}.software ~* '{um.SOFTWARE_PATTERN}' "
        f"OR {base} ~* '{um.NAME_PATTERN}' "
        f"OR ({no_camera} AND ({base} ~* '{um.EXTENSION_PATTERN}' "
        f'OR ({photo}.width, {photo}.height) IN ({um.screen_size_sql_pairs()}))))'
    )


UTILITY_BACKFILL_SQL = (
    'UPDATE photo_state s SET utility_by_metadata = true '  # nosec B608  the patterns are constants
    'FROM photos p LEFT JOIN photo_capture c ON c.photo_key = p.photo_key '
    f'WHERE s.photo_key = p.photo_key AND {metadata_utility_test("p", "c")}'
)

__all__ = ['UTILITY_BACKFILL_SQL', 'metadata_utility_test']

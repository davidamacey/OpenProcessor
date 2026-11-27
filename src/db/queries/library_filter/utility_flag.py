"""The SQL form of the metadata utility rule, for the one statement that sets ``photo_state.utility_by_metadata``
for every stored photo at once (revision 0020a, which holds that statement: only the state writer writes a counted
table outside the migrations).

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


__all__ = ['metadata_utility_test']

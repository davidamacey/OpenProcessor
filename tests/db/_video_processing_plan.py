"""The objects of revision 0077_video_processing (plan 13, card VC1), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still
fail. ``tests/storage/test_video_processing_offline.py`` compares the revision with these columns;
``_storage_plan.py`` and the library schema tests merge them into the whole-schema comparisons.
"""

from __future__ import annotations


# a video's own choice, what its stored frames were made with, and the open re-analysis flag, appended after 0061
ADDED_COLUMNS = {
    'library_videos': (
        'requested_choice',
        'analysed_choice',
        'analysed_stages',
        'sample_every_s',
        'reanalyse_from_zero',
        'confirmed_losses',
        'refusal_basis',
    ),
}

"""The objects of revision 0078_video_track_vectors (plan 14, card TK11a), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_video_track_vectors_offline.py`` compares the revision and the models with these sets;
``_storage_plan.py`` and the whole-schema tests merge them into the comparisons of the migrated database (pending the
wave).
"""

from __future__ import annotations


TABLES: set[str] = set()

# the integer key of an object track, appended after 0077
ADDED_COLUMNS = {'video_object_tracks': ('track_key',)}

PLAIN_INDEXES = {'uq_video_object_tracks_key'}

# ``embedding_spaces.target`` after 0078: the list of 0037 and the target of a track's appearance vector
SPACE_TARGETS = ('item', 'box', 'frame', 'item_text', 'face', 'video_frame', 'video_track')

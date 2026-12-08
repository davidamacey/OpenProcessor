"""The objects of revision 0061_video_start_offset (lane c-remuxoffset), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still
fail. ``tests/storage/test_video_start_offset_offline.py`` compares the revision with these columns;
``_storage_plan.py`` and the library schema tests merge them into the whole-schema comparisons.
"""

from __future__ import annotations


# the seconds from the start of the container's timeline to a video's presentation start, appended after 0056
ADDED_COLUMNS = {'library_videos': ('start_offset_s',)}

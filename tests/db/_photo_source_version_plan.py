"""The objects of revision 0045_photo_source_version, written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
One nullable column, appended last to ``photos``; no index, no key.
"""

from __future__ import annotations


ADDED_COLUMNS = {'photos': ('source_version',)}

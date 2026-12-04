"""The objects of revision 0043_place_parents (lane c10-places2), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
One nullable column, appended last to ``geo_places``; no index, no key.
"""

from __future__ import annotations


ADDED_COLUMNS = {'geo_places': ('parent_geonames_id',)}

"""What the library serves of the knowledge graph (``knowledge_graph_plan.md`` section 12): the bounds of a person's
facts and the kinds a memory is about, as the wire names them. Pure."""

from __future__ import annotations

from typing import Final, Literal


OFTEN_WITH_MAX: Final = 6
"""The persons "often with" a person lists."""
GROUPS_MAX: Final = 10
"""The groups a person page lists."""
ABOUT_MAX: Final = 12
"""The subjects a memory serves as what it is about (a memory is about a handful: its person, group, event, places)."""

AboutKind = Literal['person', 'group', 'event', 'trip', 'holiday', 'place']
ABOUT_KIND_OF_ENTITY: Final = {
    'person': 'person',
    'social_group': 'group',
    'event': 'event',
    'trip': 'trip',
    'holiday': 'holiday',
    'place': 'place',
    'frequent_place': 'place',
}
"""The wire kind of each entity kind a memory can be about; any other entity kind is not served."""

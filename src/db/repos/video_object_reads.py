"""What a video's object tracks are read for: the video page's classes and spans, and the spans of named
classes over a set of videos (a search's moments).

Every statement names its index (plan tests V27 and V28, ``tests/db/test_video_plans.py``): the tracks of one
video are read by the primary key ``(photo_key, track_no)``; the spans of named classes over a key set walk
``ix_video_object_tracks_class`` (``project_id``, ``class_name``, ``photo_key`` descending). A class is a name,
the registry's spelling, never an index. The registry read that turns typed words into class names is one statement
over ``project_classes`` (its plan test is in ``tests/db/test_video_plans.py``). Every read is bounded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text

from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

TRACKS_MAX: Final = 10_000
"""The most tracks one video's page reads; a video has far fewer, and past this the count in its words is a floor."""
SPANS_MAX: Final = 2_000
"""The most spans one search read returns."""


@dataclass(frozen=True)
class ObjectTrack:
    """One object followed through a video: its class name and its span."""

    photo_key: int
    track_no: int
    class_name: str
    start_s: float
    end_s: float
    best_t_s: float
    score: float


TRACKS_SQL = text(
    'SELECT photo_key, track_no, class_name, start_s, end_s, best_t_s, score FROM video_object_tracks '
    'WHERE photo_key = :photo AND project_id = :project ORDER BY track_no LIMIT :cap'
)
SPANS_SQL = text(
    'SELECT photo_key, track_no, class_name, start_s, end_s, best_t_s, score FROM video_object_tracks '
    'WHERE project_id = :project AND class_name = ANY(:names) AND photo_key = ANY(:keys) '
    'ORDER BY photo_key DESC, start_s, track_no LIMIT :cap'
).bindparams(bindparam('names', type_=ARRAY(Text)), bindparam('keys', type_=ARRAY(BigInteger)))
FAMILY_MAX: Final = 200
"""The most registry names one typed word's family returns (a class and the classes merged into it)."""
FAMILY_SQL = text(
    'WITH root AS (SELECT class_id FROM project_classes '
    'WHERE project_id = :project AND name_key = :key AND NOT deprecated) '
    'SELECT c.name FROM project_classes c WHERE c.project_id = :project '
    'AND (c.class_id IN (SELECT class_id FROM root) OR c.merged_into IN (SELECT class_id FROM root)) '
    'ORDER BY c.name LIMIT :cap'
)


async def tracks_of_video(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> list[ObjectTrack]:
    """The object tracks of one video in track order (at most :data:`TRACKS_MAX`)."""
    rows = await session.execute(
        TRACKS_SQL, {'photo': photo_key, 'project': project, 'cap': TRACKS_MAX}
    )
    return [ObjectTrack(*r) for r in rows]


async def spans_of_classes(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    names: Sequence[str],
    *,
    cap: int = SPANS_MAX,
) -> list[ObjectTrack]:
    """The tracks of the named classes in the videos ``photo_keys``, newest key first then in time order, in one
    statement (at most ``cap``). No name or no key reads nothing."""
    if not photo_keys or not names:
        return []
    rows = await session.execute(
        SPANS_SQL,
        {
            'project': project,
            'names': sorted(set(names)),
            'keys': sorted(set(photo_keys)),
            'cap': min(cap, SPANS_MAX),
        },
    )
    return [ObjectTrack(*r) for r in rows]


async def family_names_of(session: AsyncSession, project: uuid.UUID, words: str) -> tuple[str, ...]:
    """The registry names of the class that ``words`` name (the one name-equality rule,
    :func:`~src.utils.class_names.normalize_class_name`) and of every class merged into it, in one statement:
    what a video's tracks are matched on. Nothing for words that name no active class."""
    key = normalize_class_name(words)
    if not key:
        return ()
    rows = await session.execute(FAMILY_SQL, {'project': project, 'key': key, 'cap': FAMILY_MAX})
    return tuple(r[0] for r in rows)

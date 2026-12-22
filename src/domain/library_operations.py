"""The operations of a library's gallery acts: their kinds, retention caps and served sentences.

Pure. ``label_operations`` holds the operations of labelling and of the gallery side by side; the
kinds here are the gallery's, so a list of the library's operations (``kind = ANY(...)``) and the
retention of each family (``src.services.record.human.open_operation``) tell them apart.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.domain import camera_clock as clock_words
from src.domain.automation_words import operation_sentence as automation_sentence
from src.domain.claim_builders_library_import import ACTOR_PREFIX as IMPORT_ACTOR_PREFIX
from src.domain.cleanup_words import operation_sentence
from src.domain.culling import suggested_as


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


LIBRARY_OPERATION_KINDS = (
    'capture_edit',
    'location_edit',
    'text_edit',
    'keyword_edit',
    'keyword_tag',
    'gpx_geotag',
    'sidecar_import',
    'annotate',
    'trash',
    'restore',
    'locked_move',
    'album_edit',
    'album_add',
    'album_remove',
    'person_edit',
    'person_merge',
    'person_split',
    'face_confirm',
    'media_trash',
    'media_restore',
    'exclusion_rule_delete',
    'exclusion_decide',
    'memory_timeline_edit',
    'stack_edit',
    'memory_edit',
    'memory_photos_remove',
    'memory_photos_add',
    'entity_note',
    'smart_album_take_out',
    'quarantine_restore',
    'cleanup_merge',
    'face_draw',
    'library_import',
    'automation_run',
    'video_trim',
    'camera_clock',
)
"""The operations of a library's gallery acts (INTERFACE 3.3): undone by
``undo_gallery_operation``, never by the item undo walk."""

LOCKED_MOVE = 'locked_move'
"""A move of photos into or out of the locked folder. It is recorded so the toast right after it can undo it,
and it is never listed: the Activity screen must not say, to anyone looking at it, that the folder holds
photos (chapter 13, INTERFACE section 10)."""

LISTED_OPERATION_KINDS = tuple(k for k in LIBRARY_OPERATION_KINDS if k != LOCKED_MOVE)
"""The kinds the Activity list and its count serve."""

KIND_LABELS: dict[str, str] = {
    'capture_edit': 'Date corrections',
    'location_edit': 'Place changes',
    'text_edit': 'Title and caption edits',
    'keyword_edit': 'Keyword edits',
    'keyword_tag': 'Keyword changes on photos',
    'gpx_geotag': 'GPS track placements',
    'sidecar_import': 'XMP sidecar imports',
    'annotate': 'Favorites, picks and hiding',
    'trash': 'Moved to the trash',
    'restore': 'Restored from the trash',
    'album_edit': 'Album edits',
    'album_add': 'Added to albums',
    'album_remove': 'Removed from albums',
    'person_edit': 'Person edits',
    'person_merge': 'Merged people',
    'person_split': 'Split people',
    'face_confirm': 'Confirmed faces',
    'media_trash': 'Videos and tracks moved to the trash',
    'media_restore': 'Videos and tracks restored',
    'exclusion_rule_delete': 'Deleted exclusion rules',
    'exclusion_decide': 'Exclusion decisions',
    'memory_timeline_edit': 'Slideshow edits',
    'stack_edit': 'Stack edits',
    'memory_edit': 'Memory edits',
    'memory_photos_remove': 'Photos removed from memories',
    'memory_photos_add': 'Photos added to memories',
    'entity_note': 'Notes',
    'smart_album_take_out': 'Photos taken out of smart albums',
    'quarantine_restore': 'Restored moved-aside files',
    'cleanup_merge': 'Clean-up merges',
    'face_draw': 'Faces added by hand',
    'library_import': 'Imports',
    'automation_run': 'Automation runs',
    'video_trim': 'Video trims',
    'camera_clock': 'Camera clock changes',
}
"""The words that name each listed kind in the History filter, one entry per listed kind."""

UNDO_NOTE = 'Undoing an older step keeps later changes to the same photos.'
"""What the History panel says under its list: an undo withdraws only the operation's own claims."""

LIBRARY_IMPORT = 'library_import'
"""One batch of an import (``POST {L}/imports/{kind}/batch``): the claims of the import actor, written in
one transaction, undone by the gallery's claim walk and then by forgetting what the batch remembered
(:func:`src.services.library.imports.forget_batch`), so a run of the same source brings the details in again.
``params`` hold ``source`` (``takeout`` or ``immich``), ``n_photos`` and ``n_albums``."""

SMART_ALBUM_TAKE_OUT = 'smart_album_take_out'
"""A person's take-out of photos from the album of a calendar entry (``POST {L}/smart_albums/{id}/photos/remove``):
undone by putting the overrides back as they were, never by a claim walk (an override is not a claim). ``params``
hold ``smart_album`` (its wire id), ``n_photos``, ``added`` (the photo keys that were added by hand before) and
``cleared`` (the photo keys that had no override before)."""

QUARANTINE_RESTORE = 'quarantine_restore'
"""Files put back from quarantine (``POST {L}/quarantine/restore``): moved back to their folder, their
tombstone cleared and the photos queued for ingest again. ``params`` hold ``n_photos`` (the files put
back). It is a record, not an undoable act: the undo answers 0 and changes nothing (to take the photos
out again, trash them)."""

MEMORY_TIMELINE_EDIT = 'memory_timeline_edit'
"""A person's edit of a memory's slideshow timeline (``PUT {L}/memories/{memory_id}/timeline``): one
``memory_timeline_set`` claim carrying the operation's id, undone by the gallery's claim walk, which
brings the previous timeline back."""

EXCLUSION_RULE_DELETE = 'exclusion_rule_delete'
"""An exclusion rule deleted: undone by recreating the rule with its ``rule_id`` and refolding the photos
decided under it, never by a claim walk (a rule is not a claim). ``params`` hold ``rule`` (its columns),
``photo_keys`` (the photos decided under it) and ``n_photos``."""

EXCLUSION_DECIDE = 'exclusion_decide'
"""A person's yes or no on the candidates of an exclusion rule (``POST .../candidates/decide``): an
``exclusion_forced`` or ``exclusion_released`` claim on each photo and a ``face_confirmed`` or
``face_rejected`` claim on each candidate face, undone by withdrawing them. ``params`` hold ``rule``,
``decision`` (``forced`` or ``released``), ``n_photos`` and ``n_faces``."""

FACE_DRAW = 'face_draw'
"""A person's drawing of a face the detector missed (``POST {L}/photos/{image_id}/faces``): the face row, its
vector when there is one, the person when new and a ``face_confirmed`` claim, whole in one transaction. Undone
by withdrawing the claims and deleting the face with its vector, never by the claim walk alone (a face row is
not a claim). ``params`` hold ``face`` and ``person`` (wire ids), ``n_photos`` and ``has_vector``."""

AUTOMATION_RUN = 'automation_run'
"""One action of one rule on a batch of photos (``library_automation``): its claims (album members, keywords,
favourite and archive marks) carry the operation's id, so the gallery's claim walk undoes the run. ``params`` hold
``rule_id``, ``rule_title``, ``action_id``, ``action``, ``target`` (the album title or the keyword path) and
``n_photos``. The rows of ``automation_runs`` stay after an undo: the rule does not act on those photos again."""

VIDEO_TRIM = 'video_trim'
"""A person's trim of a video (``PUT {L}/videos/{image_id}/trim``): one ``video_trim`` claim carrying the
operation's id, undone by the gallery's claim walk, which brings the earlier trim back. Taking the trim off is
not an operation: it withdraws the live claims and says so in the claim log only."""

CAMERA_CLOCK = 'camera_clock'
"""A change of a camera body's clock (``PUT {L}/cameras/{camera_id}/clock``): undone by writing the segments from before
back (:func:`src.services.library.camera_clocks.undo_clock`), never by a claim walk (a clock is not a claim). ``params``
hold ``camera`` (the make and model), ``serial_suffix``, ``camera_key`` (read by the apply job and the undo, never served),
``before`` and ``after`` (the segments), ``revision`` (the clock's revision it wrote) and ``n_photos``."""

MEDIA_OPERATION_KINDS = ('media_trash', 'media_restore')
"""A video or GPX track moved to or out of the trash: undone by the opposite move, never by a claim walk
(a video and a track have no claims). ``params`` hold ``media`` (``video`` or ``track``), ``ids`` (their wire
ids) and ``count``."""

PERSON_OPERATION_KINDS = (
    'person_edit',
    'person_merge',
    'person_split',
    'face_confirm',
    'exclusion_decide',
    'face_draw',
)
"""The operations that write people: they hold the people lock, and the erasure of a person removes them."""

LIBRARY_SINGLE_OPS_KEEP = 5_000
"""One-photo library operations kept per project (a person's hearts and picks, one each)."""

LIBRARY_BULK_OPS_KEEP = 1_000
"""Multi-photo library operations kept per project. Both caps are the library's own: labelling
batches never evict a 50,000-photo archive, and hearts never evict a bulk act."""

RULE_WRITER_PREFIX = 'rule:'
"""``created_by`` of a rule's run: ``rule:<rule id>`` (:func:`rule_writer`)."""

IMPORT_WRITER_PREFIX = IMPORT_ACTOR_PREFIX
"""``created_by`` of an import batch: the import actor of its claims, ``import:<source>``."""

MACHINE_WRITER_CAPS: Mapping[str, int] = {RULE_WRITER_PREFIX: 1_000, IMPORT_WRITER_PREFIX: 2_000}
"""The library operations a machine writes, kept per project by the ``created_by`` prefix of their writer, each
family by its own count. A rule's runs and an import's batches never evict a person's bulk act, nor each other;
2,000 import batches of 500 items hold the undo of a 1,000,000-item import."""


def rule_writer(rule_id: str) -> str:
    """The ``created_by`` of the operations a rule's runs open."""
    return f'{RULE_WRITER_PREFIX}{rule_id}'


type Sentence = Callable[[Mapping[str, Any]], str]


STATE_LABELS: Final[dict[str, str]] = {'writing': 'In progress', 'interrupted': 'Interrupted'}
"""The words of an operation that is not finished: ``interrupted`` is one whose job died part way."""


def photo_count(params: Mapping[str, Any]) -> int:
    """Photos an operation changed: ``n_photos``, which every library operation records (an
    operation written by the act path before its job finished records ``count``)."""
    value = params.get('n_photos', params.get('count', 0))
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _photos(params: Mapping[str, Any]) -> str:
    n = photo_count(params)
    return f'{n:,} photo' if n == 1 else f'{n:,} photos'


def _fixed(template: str) -> Sentence:
    return lambda params: template.format(photos=_photos(params))


_ANNOTATE_WORDS: dict[tuple[str, object], str] = {
    ('favourite', True): 'Added {photos} to Favorites',
    ('favourite', False): 'Removed {photos} from Favorites',
    ('pick', 'pick'): 'Marked {photos} as picks',
    ('pick', 'reject'): 'Marked {photos} as rejects',
    ('pick', 'none'): 'Cleared the pick mark of {photos}',
    ('archived', True): 'Archived {photos}',
    ('archived', False): 'Moved {photos} out of the archive',
    ('hidden', True): 'Hid {photos}',
    ('hidden', False): 'Unhid {photos}',
}


_CULL_VERBS: dict[object, str] = {
    'reject': 'Rejected',
    'pick': 'Picked',
    'mixed': 'Applied the culling suggestions to',
}


def _culled(params: Mapping[str, Any]) -> str | None:
    """The line of an apply of culling suggestions (``params['reasons']`` holds the labels of the reasons the person
    accepted), or ``None`` for any other change of marks."""
    reasons = params.get('reasons')
    asked = params.get('set')
    if not isinstance(reasons, list) or not isinstance(asked, dict):
        return None
    why = suggested_as(r for r in reasons if isinstance(r, str))
    verb = _CULL_VERBS.get(asked.get('pick'))
    if why is None or verb is None:
        return None
    return f'{verb} {_photos(params)} suggested as {why}'


def _annotate(params: Mapping[str, Any]) -> str:
    culled = _culled(params)
    if culled is not None:
        return culled
    asked = params.get('set')
    if isinstance(asked, dict) and len(asked) == 1:
        ((field, value),) = asked.items()
        template = _ANNOTATE_WORDS.get((field, value))
        if template is not None:
            return template.format(photos=_photos(params))
    return f'Changed the marks of {_photos(params)}'


_STACK_WORDS: dict[str, str] = {
    'top': 'Set the best pick of a stack',
    'make': 'Made a stack of {photos}',
    'unstack': 'Broke a stack of {photos}',
}


def _stack_edit(params: Mapping[str, Any]) -> str:
    template = _STACK_WORDS.get(str(params.get('step')), 'Edited a stack')
    return template.format(photos=_photos(params))


_MEMORY_STATE_WORDS: dict[str, str] = {
    'saved': 'Saved a memory',
    'dismissed': 'Dismissed a memory',
    'suggested': 'Put a memory back among the suggestions',
}


def _memory_edit(params: Mapping[str, Any]) -> str:
    """A change of state alone is named by the state; any other change (a title, a subtitle) is an edit."""
    if params.get('stage') == 'ready' and set(params) == {'memory', 'stage'}:
        return 'Finished a memory'
    if set(params) - {'memory', 'state'}:
        return 'Edited a memory'
    return _MEMORY_STATE_WORDS.get(str(params.get('state')), 'Edited a memory')


def _entity_note(params: Mapping[str, Any]) -> str:
    """A note is named by what happened to it; ``params`` never hold its text."""
    return 'Cleared a note' if params.get('note') == 'cleared' else 'Saved a note'


def _person_edit(params: Mapping[str, Any]) -> str:
    """A birth date alone is named by what was done to it (never by the date); any other edit is an edit."""
    if 'birth_date' in params and not {'name', 'hidden', 'cover_face_id'} & set(params):
        return 'Removed a birth date' if params['birth_date'] == 'cleared' else 'Set a birth date'
    return 'Edited a person'


def _exclusion_decide(params: Mapping[str, Any]) -> str:
    """Kept under the rule, or released from it, by the decision the person made."""
    if params.get('decision') == 'released':
        return f'Released {_photos(params)} from an exclusion rule'
    return f'Kept {_photos(params)} under an exclusion rule'


def _media(template: str) -> Sentence:
    def sentence(params: Mapping[str, Any]) -> str:
        n = photo_count(params)
        noun = 'GPS track' if params.get('media') == 'track' else 'video'
        return template.format(media=f'{n:,} {noun}' if n == 1 else f'{n:,} {noun}s')

    return sentence


def _cleanup_merge(params: Mapping[str, Any]) -> str:
    """Keep the best, merge the rest: the stacks merged and the photos trashed (``cleanup_words``)."""
    return operation_sentence(int(params.get('n_stacks', 0)), int(params.get('n_trashed', 0)))


def _camera_clock(params: Mapping[str, Any]) -> str:
    """What the change did to the body's clock: set it, or took it off; ``params`` never hold the serial."""
    name = clock_words.body_name(
        str(params.get('camera') or clock_words.UNKNOWN_CAMERA), params.get('serial_suffix')
    )
    after = params.get('after') or []
    if not after:
        return f'Took off the clock change of {name}'
    segments = [clock_words.Segment.from_json(s) for s in after]
    if len(segments) == 1 and segments[0].raw_from is None and segments[0].raw_to is None:
        return f'Set the clock of {name} {clock_words.offset_words(segments[0].offset_seconds)}'
    return f'Set the clock of {name} for {len(segments)} time ranges'


OPERATION_SENTENCES: dict[str, Sentence] = {
    'capture_edit': _fixed('Corrected the date of {photos}'),
    'location_edit': _fixed('Changed the place of {photos}'),
    'text_edit': _fixed('Edited the title or caption of {photos}'),
    'keyword_edit': _fixed('Edited a keyword'),
    'keyword_tag': _fixed('Changed the keywords of {photos}'),
    'gpx_geotag': _fixed('Placed {photos} from a GPS track'),
    'sidecar_import': _fixed('Imported the edits of {photos} from XMP sidecars'),
    'annotate': _annotate,
    'trash': _fixed('Moved {photos} to the trash'),
    'restore': _fixed('Restored {photos} from the trash'),
    'album_edit': _fixed('Edited an album'),
    'album_add': _fixed('Added {photos} to an album'),
    'album_remove': _fixed('Removed {photos} from an album'),
    'person_edit': _person_edit,
    'person_merge': _fixed('Merged people'),
    'person_split': _fixed('Split a person'),
    'face_confirm': _fixed('Confirmed faces on {photos}'),
    FACE_DRAW: _fixed('Added a face by hand to {photos}'),
    'media_trash': _media('Moved {media} to the trash'),
    'media_restore': _media('Restored {media} from the trash'),
    EXCLUSION_RULE_DELETE: _fixed('Deleted an exclusion rule'),
    EXCLUSION_DECIDE: _exclusion_decide,
    MEMORY_TIMELINE_EDIT: _fixed("Edited a memory's slideshow"),
    'stack_edit': _stack_edit,
    'memory_edit': _memory_edit,
    'memory_photos_remove': _fixed('Removed {photos} from a memory'),
    'memory_photos_add': _fixed('Added {photos} to a memory'),
    'entity_note': _entity_note,
    SMART_ALBUM_TAKE_OUT: _fixed('Took {photos} out of a calendar album'),
    QUARANTINE_RESTORE: _fixed('Put {photos} back from quarantine'),
    LIBRARY_IMPORT: _fixed('Brought in the details of {photos} from another library'),
    'cleanup_merge': _cleanup_merge,
    AUTOMATION_RUN: automation_sentence,
    VIDEO_TRIM: _fixed('Trimmed a video'),
    CAMERA_CLOCK: _camera_clock,
}
"""The line the operations list serves for each kind, built from the operation's ``params``. A lane
that owns a kind may refine that kind's line and no other. A kind that is not a library kind has no
line: looking it up is a bug, not a blank."""

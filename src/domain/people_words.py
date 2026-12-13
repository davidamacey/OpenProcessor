"""The sentences the people routes serve (the frontend shows them as they are): why the people screens
are empty while face recognition is off, why a purge or a pin is refused."""

from __future__ import annotations


FACES_OFF_LIBRARY = 'Face recognition is off for this library.'
FACES_OFF_DEPLOYMENT = 'Face recognition is off for this server.'
PURGE_WHILE_ON = 'Turn face recognition off for this library first, then remove the faces it found.'
PURGE_RUNNING = 'Face recognition cannot be turned on while the faces it found are being removed. Try again when that is done.'


def purge_count_changed(now: int, asked: int) -> str:
    return f'The library has {now} faces now, not {asked}.'


def pin_limit(most: int) -> str:
    return f'You can pin at most {most} people. Unpin one first.'


def face_added(name: str | None) -> str:
    """The toast after a drawn face is kept with match data."""
    return 'Face added.' if name is None else f'Face added to {name}.'


def face_removed() -> str:
    """The toast after the undo of a drawn face."""
    return 'Face removed.'


def face_exists(name: str | None) -> str:
    """Said when a drawn box lies on a face the photo already holds."""
    if name is None:
        return 'This photo already has a face there.'
    return f'This photo already has a face there: {name}.'


def no_vector(name: str | None) -> str:
    """Said after a drawn face the engine made no vector for: it is kept and named, but has no
    match data to find more of the person by."""
    who = 'this person' if name is None else name
    return f'Saved. This face has no match data, so it is not used to find more of {who}.'


EXPRESSIONS_COVERED = 'Faces are covered in the app, so eyes and smiles are not offered.'

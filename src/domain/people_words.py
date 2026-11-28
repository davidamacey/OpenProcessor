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

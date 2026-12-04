"""The sentences of quarantine, served to the screens (the frontend holds none of them).

Pure. ``refusal`` turns the front's reason for a refused move into the sentence of the quarantine page;
``state_label`` is the word beside each file; ``READ_ONLY`` is the refusal of turning the setting on.
"""

from __future__ import annotations


OVERLAY_FILE = 'docker-compose.quarantine.yml'

PAGE_SENTENCE = 'Files are moved into a hidden folder of their source and never deleted.'
PAGE_SENTENCE_OFF = (
    'Quarantine is off: files you delete from your folders are left where they are. '
    'The switch "Move files aside instead of leaving them" in the library settings moves them aside instead.'
)
READY_LABEL = 'Ready for you to delete'

UNREACHABLE = (
    'The server could not check whether your photo folders are writable (the file service did not '
    'answer). Try again in a moment.'
)


def read_only_sentence(folders: list[str]) -> str:
    """Why the setting cannot be turned on: the folder sources the front cannot write to."""
    named = ', '.join(folders)
    return (
        f'Your photo folders are read-only for the server ({named}). Turn on the quarantine overlay '
        f'({OVERLAY_FILE}) in your install, naming each folder, then try again.'
    )


def state_label(days: int, *, ready: bool) -> str:
    """The word beside a held file: how long it is held, or that it is the person's to delete."""
    if ready:
        return READY_LABEL
    return f'Held for {days} {"day" if days == 1 else "days"}'


_REASONS = {
    'read_only': 'its folder is read-only for the server',
    'cross_device': 'it would have to move to another disk, and files are never copied and deleted',
    'conflict': 'a file of that name is already in quarantine',
    'changed': 'its content changed while it was being moved',
    'not_found': 'the file is no longer there',
    'not_allowed': 'the move is not allowed there',
}
_OTHER = 'it could not be moved'


def reason_of(kind: str, detail: str) -> str:
    """The reason of a refused move from the front's error ``kind`` and ``detail``."""
    if kind == 'failed' and detail.startswith('changed:'):
        return _REASONS['changed']
    return _REASONS.get(kind, _OTHER)


def refusal(name: str, kind: str, detail: str) -> str:
    """One line of the page's refusals: ``name`` was not moved and says why."""
    return f'{name} was not moved and stays where it was: {reason_of(kind, detail)}.'


def left_in_place(name: str) -> str:
    """A refusal read back from the database, where only the file is known."""
    return (
        f'{name} was not moved and stays where it was: another project still uses it, the server '
        'could not write to its folder, or the file could not be moved there.'
    )

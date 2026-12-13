"""The served words of the clean-up page and its merge: category titles, the free-space sentences,
the skip reasons and the merge sentence (UX rule 3.9: the screen renders these, it decides none).

Sizes are decimal (1 KB = 1,000 B) and written as the screens' one formatter writes them
(``frontend/src/lib/format/bytes.ts``): ``950 B``, ``1.2 GB``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.cleanup import SkipReason


CATEGORY_TITLES: Final[Mapping[str, str]] = {
    'duplicate_files': 'Files that repeat a photo',
    'near_copies': 'Near copies',
    'utility': 'Screenshots, receipts and documents',
    'blurry': 'Blurry photos',
    'large_videos': 'Large videos',
}
"""One title per ``CleanupKind``, in the order the page shows the categories."""

SKIP_LABELS: Final[Mapping[SkipReason, str]] = {
    'locked': 'Another change to this stack is running; try again when it ends.',
    'edited_copy': 'This stack holds an edit and its original, so neither goes to the trash.',
    'raw_pair': 'This stack holds a RAW file and its JPEG, which are one photo, so neither goes to the trash.',
    'model_used': 'A trained model used a photo of this stack, so none of it goes to the trash.',
    'in_holdout': 'A photo of this stack is in the test holdout, so it stays as it is.',
    'person_pick': 'You marked a photo of this stack as a pick, so it is not merged.',
}

DUPLICATE_FILES_SENTENCE = (
    'These are files on your folders that repeat a photo the library already holds. '
    'The product never removes them; delete them yourself if you do not need them.'
)

_UNITS = ('B', 'KB', 'MB', 'GB', 'TB', 'PB')


def size_words(n: int) -> str:
    """A size in decimal units: ``950 B``, ``1.2 GB``."""
    if n < 1000:
        return f'{n} B'
    value = float(n)
    unit = 0
    while value >= 1000 and unit < len(_UNITS) - 1:
        value /= 1000
        unit += 1
    return f'{value:.1f} {_UNITS[unit]}'


def space_sentence(
    *, freed: int, moved: int, folders: int, quarantine: bool, at_least: bool = False
) -> str:
    """What emptying the trash does to the category's bytes. ``folders`` is the bytes of folder
    originals; with quarantine on they are ``moved`` (still on the same disk), with it off they stay
    where they are and are neither freed nor moved. ``at_least``: the category's count stopped at its cap,
    so its bytes are a floor and every figure says so."""
    floor = 'at least ' if at_least else ''
    parts = [f'Emptying the trash frees {floor}{size_words(freed)}.']
    if quarantine and moved:
        parts.append(
            f'{floor.capitalize()}{size_words(moved)} of originals on your folders only move to the quarantine folder; '
            'they keep their space until you delete that folder.'
        )
    elif folders:
        parts.append(
            f'{floor.capitalize()}{size_words(folders)} of originals on your folders stay where they are: the trash '
            'never deletes a file on your folders (quarantine is off).'
        )
    return ' '.join(parts)


def _stacks(n: int) -> str:
    return f'{n:,} stack' if n == 1 else f'{n:,} stacks'


def _photos(n: int) -> str:
    return f'{n:,} photo' if n == 1 else f'{n:,} photos'


def merge_sentence(
    *, dry_run: bool, n_stacks: int, n_trashed: int, n_skipped: int, at_least: bool = False
) -> str:
    """The answer's sentence: what the merge would do (a dry run) or did. ``at_least``: a dry run that
    stopped at its cap, so every number is a floor."""
    floor = 'At least ' if at_least else ''
    if n_stacks == 0 and not at_least:
        head = 'There is nothing to merge.'
    elif dry_run:
        head = (
            f'{floor}{_stacks(n_stacks)} keep their best photo; {floor.lower()}{_photos(n_trashed)} '
            'go to the trash. '
            'The best photo of each stack takes the albums, keywords (also those read from the '
            'files), favorite, captions and place of the others, and one Undo takes it all back.'
        )
    else:
        head = (
            f'Kept the best of {_stacks(n_stacks)} and moved {_photos(n_trashed)} to the trash. '
            'Undo takes it all back.'
        )
    if n_skipped:
        head += f' {floor}{_stacks(n_skipped)} left as they are.'
    return head


def undo_changed_sentence(names: Sequence[str], *, more: bool) -> str:
    """The sentence of an undo of the merge when people changed stacks after it: what the merge wrote is
    taken back, what they wrote since stays, and the stacks are named by a photo (``more``: the list is
    cut)."""
    listed = ', '.join(names) + (' and more' if more else '')
    if len(names) == 1 and not more:
        return (
            'Everything the merge wrote is taken back. The stack of '
            f'{listed} was changed after the merge; your later changes to it stay.'
        )
    return (
        'Everything the merge wrote is taken back. These stacks were changed after the merge; '
        f'your later changes to them stay: the stacks of {listed}.'
    )


def job_sentence() -> str:
    """The answer's sentence when the merge runs as a job."""
    return (
        'The merge runs in the background, one stack at a time; the operations list shows it, '
        'and one Undo takes it all back when it ends.'
    )


def operation_sentence(n_stacks: int, n_trashed: int) -> str:
    """The operations list's line of a merge."""
    return f'Kept the best of {_stacks(n_stacks)}, {_photos(n_trashed)} to the trash'


__all__ = [
    'CATEGORY_TITLES',
    'DUPLICATE_FILES_SENTENCE',
    'SKIP_LABELS',
    'job_sentence',
    'merge_sentence',
    'operation_sentence',
    'size_words',
    'space_sentence',
]

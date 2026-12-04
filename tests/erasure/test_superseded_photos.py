"""``SupersededPhotos``: the erasure subject of the same-path repair (plan changed_file_same_photo, section 8).

The rows and derived files of the older photos at a folder file's key go; the file, its tombstone-free key and the
exported sidecar (named by the key the kept photo holds too) are left. The chunk itself runs against PostgreSQL in
``tests/library/test_path_repair.py`` (pending the wave run); these are the parts that need no database.
"""

from __future__ import annotations

import uuid

import pytest

from src.services.erasure import files, runner


KEY = 'source/photos/Trips/a.jpg'


def test_a_superseded_set_is_an_explicit_photo_set_of_one_chunk_at_most() -> None:
    assert issubclass(runner.SupersededPhotos, runner.PhotoKeys)
    assert runner.SupersededPhotos((1, 2)).keys == (1, 2)
    with pytest.raises(ValueError, match='at most'):
        runner.SupersededPhotos(tuple(range(runner.CHUNK + 1)))


def test_it_is_neither_an_import_undo_nor_a_clip() -> None:
    superseded = runner.SupersededPhotos((1,))
    assert not isinstance(superseded, runner.ImportPhotos | runner.ClipPhotos)


def test_the_entries_of_a_shared_key_keep_the_derived_files_and_drop_the_sidecar() -> None:
    image = uuid.uuid4()
    entries = files.chunk_entries([image], [KEY], [], project_key=7, project_slug='lib')
    assert f'{files.SIDECAR}:' in ' '.join(entries), (
        'a folder photo gets a sidecar entry by its key'
    )

    kept = runner._without_sidecars(entries)

    assert f'{files.DERIVED}:{image.hex}' in kept
    assert not any(e.startswith(f'{files.SIDECAR}:') for e in kept)
    assert not any(e.startswith(f'{files.QUARANTINE}:') for e in entries), (
        'chunk_entries makes a quarantine entry only when the chunk asks for it'
    )

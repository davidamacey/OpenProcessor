"""The name a photo is served under: the uploader's own, else a capture-date name, never a content hash.

A phone photo's ``source_identifier`` is the SHA-256 of its PhotoKit id and its storage key is its content hash,
so the viewer title was 64 hex digits. The guard here is the rule: whatever the row holds, the served name is
not a bare hash.
"""

from __future__ import annotations

import datetime as dt
import re

import pytest

from src.domain.client_names import MAX_NAME_BYTES, read_client_name
from src.services.curation.image_facts import stored_file_name


HASH = 'ab' * 32
STORAGE_KEY = f'store/projects/7/originals/ab/{HASH}'
TAKEN = dt.datetime.fromisoformat('2026-12-06T13:15:42')
NO_HASH = re.compile(r'^[0-9a-f]{64}$')


def test_the_name_the_phone_sent_is_the_name_served() -> None:
    assert (
        stored_file_name(HASH, STORAGE_KEY, client_name='IMG_1234.HEIC', taken=TAKEN)
        == 'IMG_1234.HEIC'
    )


def test_a_photo_with_no_name_is_named_by_when_it_was_taken() -> None:
    assert stored_file_name(HASH, STORAGE_KEY, taken=TAKEN) == 'Photo 2026-12-06 13.15'


def test_a_photo_with_neither_a_name_nor_a_date_is_just_a_photo() -> None:
    assert stored_file_name(HASH, STORAGE_KEY) == 'Photo'


def test_a_folder_photo_keeps_the_last_part_of_its_path() -> None:
    assert stored_file_name('Trips/2019/IMG_0042.JPG', STORAGE_KEY, taken=TAKEN) == 'IMG_0042.JPG'
    assert stored_file_name('C:\\Pictures\\IMG_0042.JPG', STORAGE_KEY) == 'IMG_0042.JPG'


@pytest.mark.parametrize('source', [None, HASH, f'{HASH}.heic', f'Camera/{HASH}'])
@pytest.mark.parametrize('taken', [None, TAKEN])
@pytest.mark.parametrize('client_name', [None, '', 'IMG_9.HEIC'])
def test_no_served_name_is_a_content_hash(
    source: str | None, taken: dt.datetime | None, client_name: str | None
) -> None:
    served = stored_file_name(source, STORAGE_KEY, client_name=client_name, taken=taken)
    assert NO_HASH.fullmatch(served) is None
    assert not served.startswith(HASH)


def test_a_name_is_kept_as_sent_in_nfc() -> None:
    assert read_client_name('  Cafe\u0301 \u00e9t\u00e9.HEIC ') == 'Caf\u00e9 \u00e9t\u00e9.HEIC'
    assert read_client_name('   ') is None


@pytest.mark.parametrize(
    'bad',
    [
        'a/b.jpg',
        'a\\b.jpg',
        '../x.jpg',
        '..',
        '.',
        'a\x00b.jpg',
        'tab\there.jpg',
        'x' * (MAX_NAME_BYTES + 1),
        '\u00e9' * 128,  # 256 bytes of UTF-8 in 128 characters
        'lone\ud800surrogate.jpg',
        'IMG_\ufffd\ufffd.HEIC',  # bytes that were not UTF-8, as the hook receives them
    ],
)
def test_a_name_that_is_not_a_plain_file_name_is_refused(bad: str) -> None:
    with pytest.raises(ValueError, match='file name'):
        read_client_name(bad)


def test_the_longest_name_is_allowed() -> None:
    assert read_client_name('x' * MAX_NAME_BYTES) == 'x' * MAX_NAME_BYTES
    assert read_client_name('\u00e9' * 127) == '\u00e9' * 127

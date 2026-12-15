"""Where a library's plate text may and may not go (plate reading plan 2.7, reduced by the owner's
answer of 6 December 2026).

The text is ordinary data of the person's own photos: the library shows, searches and filters it. The
boundaries that remain are sharing (a share serves none unless its owner turned the share's switch on), the
deployment ceiling ``OP_PLATE_TEXT_MAX_MODE=off`` (it closes the plate filter and the plate part of the typed
search, the Vehicles analyst and sharing; copy text and the word search are not plate text), erasure (a
photo's delete takes its readings) and the exports that never carried one (sidecars, the zip, prints,
send to a project). These tests are offline; the ones that need the database stay in
``tests/db/test_plate_text_canary.py`` and ``tests/erasure/test_erasure_leaves_nothing.py`` (pending
the wave run).
"""

from __future__ import annotations

import inspect
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from pydantic import BaseModel

from src.config.plate_text import CEILING_ENV, effective_mode
from src.core.exceptions import RequestRejectedError
from src.db.repos.library_sidecars import SidecarRow
from src.domain.sidecar_tags import sidecar_tags
from src.schemas.curation import sharing_reads
from src.services.curation import plate_text_mode
from src.services.erasure.catalogue import cascade_tables
from src.services.library import plate_text_filter
from src.services.sharing import views
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.services.sharing.guard import ShareScope


SRC = Path(__file__).resolve().parents[2] / 'src'
PROJECT = uuid.UUID(int=5)

# Where a reading may be held (``tests/db/test_plate_text_canary.py``: STORING).
READING_RELATIONS = ('box_state', 'box_texts', 'text_lines', 'photo_search', 'item_box_text')


def _models(module: Any) -> list[type[BaseModel]]:
    return [
        m
        for _name, m in inspect.getmembers(module, inspect.isclass)
        if issubclass(m, BaseModel) and m.__module__ == module.__name__
    ]


# --- shares -------------------------------------------------------------------------------------------------


def test_only_the_photo_detail_of_a_share_has_a_field_for_plate_text() -> None:
    """The tiles, pages, albums and the activity of a share cannot carry a reading: the one field is on
    the detail, which fills it only when the share's switch is on."""
    holders = {
        m.__name__
        for m in _models(sharing_reads)
        if any('plate_text' in name for name in m.model_fields)
    }
    assert holders == {'SharedPhotoDetail'}


def test_a_reading_leaves_the_library_through_one_share_call_site() -> None:
    sharing = SRC / 'services' / 'sharing'
    sites = {
        path.name: len(re.findall(r'\bshared_plate_text\(', path.read_text()))
        for path in sharing.glob('*.py')
    }
    assert {name: n for name, n in sites.items() if n} == {
        'views.py': 2
    }  # its definition and photo_detail
    reads = [
        path.name
        for path in (SRC / 'services').rglob('*.py')
        if re.search(r'\bplate_texts\(', path.read_text())
    ]
    assert reads == ['views.py']


@pytest.mark.asyncio
async def test_a_share_with_its_switch_on_serves_nothing_once_the_ceiling_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ceiling is read through the real mode rule (a stored row of ``raw`` does not beat it)."""

    async def row(*_a: Any) -> Any:
        return SimpleNamespace(plate_mode='raw')

    async def texts(*_a: Any) -> list[str]:
        return ['AB 12 CD']

    async def no_actions_row(*_a: Any) -> None:
        return None  # no row: every display action reads as show

    monkeypatch.setattr(plate_text_mode, 'read_policy', row)
    monkeypatch.setattr(views.privacy_policies, 'read_policy', no_actions_row)
    monkeypatch.setattr(views.share_reads, 'plate_texts', texts)
    scope = SimpleNamespace(include_plate_text=True, project_id=PROJECT)

    monkeypatch.setenv(CEILING_ENV, 'raw')
    assert await views.shared_plate_text(fake_session(), cast('ShareScope', scope), 1) == [
        'AB 12 CD'
    ]
    monkeypatch.setenv(CEILING_ENV, 'off')
    assert await views.shared_plate_text(fake_session(), cast('ShareScope', scope), 1) == []


# --- the ceiling ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize('row', [None, 'raw', 'off'])
def test_the_ceiling_off_is_off_whatever_the_policy_row_says(
    monkeypatch: pytest.MonkeyPatch, row: str | None
) -> None:
    monkeypatch.setenv(CEILING_ENV, 'off')
    assert effective_mode(row) == 'off'


@pytest.mark.asyncio
async def test_the_ceiling_off_closes_the_typed_search_and_the_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def row(*_a: Any) -> Any:
        return SimpleNamespace(plate_mode='raw')

    monkeypatch.setattr(plate_text_mode, 'read_policy', row)
    monkeypatch.setenv(CEILING_ENV, 'off')

    assert await plate_text_filter.typed_folds(fake_session(), PROJECT, 'AB12CD') == ()
    with pytest.raises(RequestRejectedError) as refused:
        await plate_text_filter.resolve(fake_session(), PROJECT, 'AB12CD', 'exact')
    assert refused.value.detail['error'] == 'plate_text_off'


# --- exports that never carried a reading --------------------------------------------------------------------


def test_a_sidecar_is_written_from_values_none_of_which_is_text_on_an_object() -> None:
    assert list(SidecarRow.__dataclass_fields__) == [
        'photo_key', 'storage_key', 'taken_local', 'taken_utc', 'lat', 'lon', 'altitude_m',
        'title', 'caption', 'favourite', 'pick',
    ]  # fmt: skip
    assert set(inspect.signature(sidecar_tags).parameters) == {
        'taken_local', 'taken_utc', 'lat', 'lon', 'altitude_m', 'title', 'caption',
        'keyword_paths', 'location_policy', 'origin', 'region_info', 'rating', 'people', 'template',
    }  # fmt: skip


def test_no_export_share_or_print_read_names_a_relation_that_holds_readings() -> None:
    """A ratchet over the statements that feed the zip, the sidecars, the prints, the send to a project and
    the share reads: the relations that hold readings appear only where this list says. A new reader of
    them there is a decision to make here, in the open."""
    files = [
        'db/repos/library_sidecars.py',
        'db/repos/library_zip.py',
        'db/repos/print_documents.py',
        'db/repos/print_outputs.py',
        'db/repos/print_source_reads.py',
        'db/repos/video_captions.py',
        'db/repos/share_reads.py',
        'db/repos/near_dup_export.py',
        'services/library/send_to_project.py',
        'services/library/zip_export.py',
        'services/library/zip_job.py',
        'services/library/zip_writer.py',
        *(str(p.relative_to(SRC)) for p in (SRC / 'services' / 'library' / 'prints').rglob('*.py')),
        *(str(p.relative_to(SRC)) for p in (SRC / 'services' / 'sharing').rglob('*.py')),
    ]
    pattern = re.compile(
        r'\b(?:FROM|JOIN)\s+(?:public\.|txt\.)?(' + '|'.join(READING_RELATIONS) + r')\b'
    )
    found = {
        (name, m.group(1)) for name in files for m in pattern.finditer((SRC / name).read_text())
    }
    assert found == {
        # the photos that have whole-photo text at all (print watermark check): keys only, never the text
        ('db/repos/print_source_reads.py', 'text_lines'),
        # the one read of the share: the readings of a photo, served only through shared_plate_text
        ('db/repos/share_reads.py', 'box_state'),
    }


# --- erasure --------------------------------------------------------------------------------------------------


def test_a_photo_delete_takes_every_public_table_that_holds_a_reading() -> None:
    """The ``txt`` copy follows its item by foreign key (``ON DELETE CASCADE``); the public tables are in the
    erasure catalogue as cascades of the photo, its items or its boxes."""
    holding = {'box_state', 'box_texts', 'text_lines', 'photo_search', 'claims'}
    assert holding <= cascade_tables()

"""The pure rules of a file edited in place (docs/design/changed_file_same_photo_plan.md, sections 3 to 5)."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

import pytest

from src.domain import photo_refresh as pr


if TYPE_CHECKING:
    from pathlib import Path

CREATED = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
CREATED_NS = int(CREATED.timestamp()) * 1_000_000_000
NEWER_NS = CREATED_NS + 5_000_000_000
OLDER_NS = CREATED_NS - 5_000_000_000
IMAGE_ID = 'a' * 32
SHA = '0123456789abcdef' + 'f' * 48


def at_key(
    photo_key: int = 1,
    *,
    state: str = 'present',
    kind: str = 'image',
    version: str | None = '1:10',
) -> pr.AtKeyFacts:
    return pr.AtKeyFacts(
        photo_key=photo_key,
        source_state=state,
        media_kind=kind,
        source_version=version,
        created_at=CREATED,
    )


def decide(
    *,
    folder_key: bool = True,
    held_key: int | None = None,
    at: tuple[pr.AtKeyFacts, ...] = (),
    version: str | None = '2:20',
    mtime_ns: int | None = NEWER_NS,
) -> pr.Decision:
    return pr.decide_path_identity(
        folder_key=folder_key, held_key=held_key, at_key=at, version=version, mtime_ns=mtime_ns
    )


# ---- file_version and edit evidence


def test_file_version_is_mtime_ns_colon_size() -> None:
    assert pr.file_version(1_700_000_000_123_456_789, 4096) == '1700000000123456789:4096'


def test_a_set_stored_version_that_differs_is_evidence() -> None:
    assert pr.has_edit_evidence('2:20', None, '1:10', CREATED)


def test_a_set_stored_version_that_matches_is_not_evidence() -> None:
    assert not pr.has_edit_evidence('1:10', NEWER_NS, '1:10', CREATED)


def test_a_null_stored_version_with_a_newer_mtime_is_evidence() -> None:
    assert pr.has_edit_evidence('2:20', NEWER_NS, None, CREATED)


def test_a_null_stored_version_with_an_older_mtime_is_not_evidence() -> None:
    assert not pr.has_edit_evidence('2:20', OLDER_NS, None, CREATED)


def test_a_null_stored_version_with_the_same_instant_is_not_evidence() -> None:
    assert not pr.has_edit_evidence('2:20', CREATED_NS, None, CREATED)


def test_a_null_stored_version_without_an_mtime_is_not_evidence() -> None:
    assert not pr.has_edit_evidence('2:20', None, None, CREATED)


def test_no_incoming_version_is_never_evidence() -> None:
    assert not pr.has_edit_evidence(None, NEWER_NS, '1:10', CREATED)
    assert not pr.has_edit_evidence(None, NEWER_NS, None, CREATED)


def test_a_naive_created_at_is_read_as_utc() -> None:
    naive = CREATED.replace(tzinfo=None)
    assert pr.has_edit_evidence('2:20', NEWER_NS, None, naive)
    assert not pr.has_edit_evidence('2:20', OLDER_NS, None, naive)


# ---- decide_path_identity: one case per numbered rule


def test_rule1_not_a_folder_key_with_a_holder_is_duplicate() -> None:
    d = decide(folder_key=False, held_key=7, at=(at_key(3),))
    assert (d.identity, d.photo_key, d.refusal_kind) == (pr.PathIdentity.DUPLICATE, 7, None)


def test_rule1_not_a_folder_key_without_a_holder_is_new() -> None:
    d = decide(folder_key=False, at=(at_key(3),))
    assert (d.identity, d.photo_key) == (pr.PathIdentity.NEW, None)


def test_rule2_two_present_photos_and_the_holder_is_one_of_them_is_duplicate() -> None:
    d = decide(held_key=2, at=(at_key(1), at_key(2)))
    assert (d.identity, d.photo_key) == (pr.PathIdentity.DUPLICATE, 2)


def test_rule2_two_present_photos_and_the_holder_is_elsewhere_is_refused() -> None:
    d = decide(held_key=9, at=(at_key(1), at_key(2)))
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'path_held_twice')


def test_rule2_two_present_photos_and_no_holder_is_refused() -> None:
    d = decide(at=(at_key(1), at_key(2)))
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'path_held_twice')


def test_rule2_a_missing_photo_does_not_count_as_a_second() -> None:
    d = decide(at=(at_key(1), at_key(2, state='missing')))
    assert d.identity is pr.PathIdentity.REFRESH
    assert d.photo_key == 1


def test_rule3_a_video_at_the_key_is_refused() -> None:
    d = decide(at=(at_key(1, kind='video'),))
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'content_changed_in_place')


def test_rule3_wins_over_a_holder_that_is_the_video() -> None:
    d = decide(held_key=1, at=(at_key(1, kind='video'),))
    assert d.identity is pr.PathIdentity.REFUSED


def test_rule4_the_holder_is_the_photo_with_a_new_version_is_touched() -> None:
    d = decide(held_key=1, at=(at_key(1),))
    assert (d.identity, d.photo_key, d.refusal_kind) == (pr.PathIdentity.TOUCHED, 1, None)


def test_rule4_the_holder_is_the_photo_with_the_same_version_is_duplicate() -> None:
    d = decide(held_key=1, at=(at_key(1),), version='1:10')
    assert (d.identity, d.photo_key) == (pr.PathIdentity.DUPLICATE, 1)


def test_rule4_the_holder_is_the_photo_without_a_version_is_duplicate() -> None:
    d = decide(held_key=1, at=(at_key(1),), version=None, mtime_ns=None)
    assert d.identity is pr.PathIdentity.DUPLICATE


def test_rule4_null_stored_version_with_an_older_mtime_is_duplicate() -> None:
    d = decide(held_key=1, at=(at_key(1, version=None),), mtime_ns=OLDER_NS)
    assert d.identity is pr.PathIdentity.DUPLICATE


def test_rule5_the_holder_elsewhere_is_a_conflict_answering_the_holder() -> None:
    d = decide(held_key=9, at=(at_key(1),))
    assert (d.identity, d.photo_key) == (pr.PathIdentity.CONFLICT, 9)


def test_rule6_a_photo_at_the_key_with_evidence_is_refresh() -> None:
    d = decide(at=(at_key(1),))
    assert (d.identity, d.photo_key, d.refusal_kind) == (pr.PathIdentity.REFRESH, 1, None)


def test_rule6_null_stored_version_with_a_newer_mtime_is_refresh() -> None:
    d = decide(at=(at_key(1, version=None),), mtime_ns=NEWER_NS)
    assert d.identity is pr.PathIdentity.REFRESH


def test_rule7_null_stored_version_with_an_older_mtime_is_refused_bit_rot() -> None:
    d = decide(at=(at_key(1, version=None),), mtime_ns=OLDER_NS)
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'content_changed_in_place')


def test_rule7_the_same_version_with_new_bytes_is_refused_bit_rot() -> None:
    d = decide(at=(at_key(1),), version='1:10')
    assert (d.identity, d.refusal_kind) == (pr.PathIdentity.REFUSED, 'content_changed_in_place')


def test_rule7_no_incoming_version_with_a_photo_at_the_key_is_refused() -> None:
    d = decide(at=(at_key(1),), version=None, mtime_ns=None)
    assert d.identity is pr.PathIdentity.REFUSED


def test_rule8_nothing_at_the_key_is_new() -> None:
    d = decide()
    assert (d.identity, d.photo_key) == (pr.PathIdentity.NEW, None)


def test_rule8_only_a_missing_photo_at_the_key_is_new() -> None:
    d = decide(at=(at_key(1, state='missing'),))
    assert d.identity is pr.PathIdentity.NEW


# ---- the folder scan names the same version


def test_the_folder_scan_queue_key_is_file_version(tmp_path: Path) -> None:
    from src.services.curation.bulk_ingest.folder_scan import scan_folder

    class Capture:
        def __init__(self) -> None:
            self.entries: list[Any] = []

        def meta_set(self, *_: object) -> None:
            return None

        def enqueue(self, chunk: list[Any]) -> tuple[int, int]:
            self.entries.extend(chunk)
            return len(chunk), 0

    photo = tmp_path / 'a.jpg'
    photo.write_bytes(b'x' * 123)
    queue = Capture()
    scan_folder(queue, tmp_path, extensions=['.jpg'], full=True)  # type: ignore[arg-type]  # capture double for SourceQueue
    stat = photo.stat()
    assert [e.etag for e in queue.entries] == [pr.file_version(stat.st_mtime_ns, stat.st_size)]


@pytest.mark.parametrize('kind', pr.PIXEL_EDGE_KINDS)
def test_pixel_edge_kinds_are_analyser_kinds(kind: str) -> None:
    from src.db.models.analysis import ANALYSER_KINDS

    assert kind in ANALYSER_KINDS

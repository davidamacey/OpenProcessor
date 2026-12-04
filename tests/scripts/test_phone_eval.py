"""The scripted phone of chapter 16 (lane EK16): the store, the ack bookkeeping, the feed loop and the diff.

The server is ``tests/scripts/_phone_fakes.FakePhoneServer`` answering over ``httpx.MockTransport``; no live API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import _phone_api as api, _phone_store as store_mod
from scripts.bench._phone_store import AckBook, PhoneStore, diff_members, diff_views, parse_ack
from tests.scripts._phone_fakes import FakePhoneServer


if TYPE_CHECKING:
    from pathlib import Path


def world(n_photos: int = 12) -> FakePhoneServer:
    server = FakePhoneServer()
    for i in range(n_photos):
        server.add_photo(f'img{i:02d}')
    server.add_album('trip', [f'img{i:02d}' for i in range(0, n_photos, 2)])
    server.add_album('kids', [f'img{i:02d}' for i in range(1, 5)])
    return server


def phone(server: FakePhoneServer) -> tuple[api.PhoneHttp, PhoneStore, str]:
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    device = api.new_device_id()
    assert http.register(device).status_code == httpx.codes.OK
    return http, PhoneStore(), device


# ------------------------------------------------------------------ acks


def test_parse_ack_reads_kind_with_dots_and_three_numbers() -> None:
    assert parse_ack('album_member.v1:7330213:1882:5') == store_mod.Ack(
        'album_member.v1', 7330213, 1882, 5
    )
    with pytest.raises(ValueError, match='not an ack'):
        parse_ack('photo.v2:1:2')


def test_ack_book_never_moves_back_and_offers_only_forward_acks() -> None:
    book = AckBook()
    assert book.observe('photo.v2:10:5:0')
    assert not book.observe('photo.v2:10:4:0')  # older by key
    assert not book.observe('photo.v2:9:99:0')  # older by xid
    assert not book.observe('photo.v2:10:5:0')  # equal
    assert book.seen['photo.v2'].order == (10, 5, 0)
    assert book.unposted() == ['photo.v2:10:5:0']
    book.mark_posted(['photo.v2:10:5:0'])
    assert book.unposted() == []
    assert book.observe('photo.v2:11:0:0')
    assert book.unposted() == ['photo.v2:11:0:0']


def test_the_store_records_an_ack_only_with_its_stored_page_and_keeps_it_between_runs(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / 'phone.db')
    first = PhoneStore(path)
    result = first.apply_page(
        [{'type': 'photo.v2', 'data': {'image_id': 'a'}, 'ack': 'photo.v2:7:1:0'}]
    )
    assert result.acks == ['photo.v2:7:1:0']
    first.close()
    again = PhoneStore(path)
    assert again.photos() == {'a': {'image_id': 'a'}}
    assert again.checkpoint('photo.v2') == 'photo.v2:7:1:0'
    assert again.book.unposted() == []  # a restart does not post an old ack again


# ------------------------------------------------------------------ lines


def test_lines_apply_exactly_as_they_say_and_a_reset_clears_everything() -> None:
    s = PhoneStore()
    s.apply_page(
        [
            {'type': 'photo.v2', 'data': {'image_id': 'a'}, 'ack': 'photo.v2:1:1:0'},
            {'type': 'album.v1', 'data': {'album_id': 'x', 'name': 'X'}, 'ack': 'album.v1:2:1:0'},
            {
                'type': 'album_member.v1',
                'data': {'album_id': 'x', 'image_id': 'a', 'position': 0.0},
                'ack': 'album_member.v1:3:1:1',
            },
        ]
    )
    s.apply_page([{'type': 'photo.delete.v2', 'data': {'image_id': 'a'}, 'ack': 'photo.v2:4:1:0'}])
    assert s.photos() == {}
    assert s.members() == {'x': ['a']}  # nothing cascades: the feed must say it
    odd = s.apply_page([{'type': 'future.v9', 'data': {}}])
    assert odd.ignored == 1
    reset = s.apply_page([{'type': 'sync.reset.v1', 'data': {}}])
    assert reset.reset
    assert s.members() == {}
    assert s.albums() == {}
    assert s.checkpoint('photo.v2') is None


# ------------------------------------------------------------------ diff


def test_diff_finds_a_missing_an_extra_and_a_changed_row() -> None:
    held: dict[str, dict[str, Any]] = {
        'a': {'favourite': False, 'aspect': 1.5},
        'b': {'favourite': True},
        'z': {'favourite': True},
    }
    served: dict[str, dict[str, Any]] = {
        'a': {'favourite': True, 'aspect': 1.5},
        'b': {'favourite': True},
        'c': {'favourite': False},
    }
    found = diff_views(held, served, ('favourite', 'aspect'))
    assert found.missing == ['c']
    assert found.extra == ['z']
    assert found.changed == {'a': ['favourite']}
    assert found.differences == 3
    assert diff_views(served, served, ('favourite',)).differences == 0


def test_diff_compares_floats_with_tolerance_and_lists_without_order() -> None:
    held = {'a': {'aspect': 1.5, 'badges': ['raw', 'location']}}
    served = {'a': {'aspect': 1.5 + 1e-12, 'badges': ['location', 'raw']}}
    assert diff_views(held, served, ('aspect', 'badges')).differences == 0
    assert diff_views(
        held, {'a': {'aspect': 1.6, 'badges': ['raw']}}, ('aspect', 'badges')
    ).changed == {'a': ['aspect', 'badges']}


def test_diff_members_compares_an_album_as_a_set_of_photos() -> None:
    d = diff_members({'x': ['a', 'b'], 'old': ['a']}, {'x': ['b', 'a'], 'y': ['c'], 'w': ['d']})
    assert (d.missing, d.extra, d.changed) == (['w', 'y'], ['old'], {})
    assert diff_members({'x': ['a']}, {'x': ['a', 'b']}).changed == {'x': ['members']}


# ------------------------------------------------------------------ the feed loop


def test_a_full_sync_equals_the_servers_view_and_posts_acks_after_each_stored_page() -> None:
    server = world()
    http, store, device = phone(server)
    horizon = server.xid + 1
    run = api.sync_once(http, store, device, page_lines=5)
    assert run.complete
    assert run.resets == 0
    assert run.pages >= 3
    assert api.compare_store(http, store).differences == 0
    assert server.checkpoints[device]['photo.v2'][0] == horizon  # the completion ack moved it there
    assert all(a for a in server.acks_received)


def test_a_stack_member_under_its_top_is_on_the_feed_and_not_on_the_timeline_by_design() -> None:
    server = world(5)
    server.add_photo('top', stack_id='s1')
    server.add_photo('copy', stack_id='s1')
    server.collapsed.add('copy')
    http, store, device = phone(server)
    assert api.sync_once(http, store, device, page_lines=5).complete
    assert api.compare_store(http, store).differences == 0


def test_a_stack_with_no_member_on_the_timeline_is_a_photo_lost() -> None:
    server = world(5)
    server.add_photo('top', stack_id='s1')
    server.add_photo('copy', stack_id='s1')
    server.collapsed.update({'top', 'copy'})
    http, store, device = phone(server)
    assert api.sync_once(http, store, device, page_lines=5).complete
    assert api.compare_store(http, store).photos.extra == ['copy', 'top']


def test_a_photo_in_no_stack_that_the_timeline_lacks_is_still_extra() -> None:
    server = world(5)
    server.add_photo('lone')
    server.collapsed.add('lone')
    http, store, device = phone(server)
    assert api.sync_once(http, store, device, page_lines=5).complete
    assert api.compare_store(http, store).photos.extra == ['lone']


def test_a_second_sync_reads_nothing_new() -> None:
    server = world()
    http, store, device = phone(server)
    api.sync_once(http, store, device)
    again = api.sync_once(http, store, device)
    assert again.lines_read == 1
    assert again.complete
    assert again.repeats_after_ack == 0


def test_a_stream_cut_at_every_line_loses_nothing_and_repeats_nothing_after_the_ack() -> None:
    reference = world()
    http0, ref_store, d0 = phone(reference)
    api.sync_once(http0, ref_store, d0)
    total = api.sync_once(*phone(world()), page_lines=4).lines_read
    for cut in range(1, total):
        server = world()
        http, store, device = phone(server)
        first = api.sync_once(http, store, device, page_lines=4, cut_after=cut)
        assert first.cut
        second = api.sync_once(http, store, device, page_lines=4)
        assert second.complete
        assert second.repeats_after_ack == 0, f'cut at {cut}'
        assert store.photos() == ref_store.photos(), f'cut at {cut}'
        assert store.members() == ref_store.members(), f'cut at {cut}'
        assert api.compare_store(http, store).differences == 0, f'cut at {cut}'


def test_a_feed_that_resends_what_was_acked_is_counted() -> None:
    server = world()
    http, store, device = phone(server)
    api.sync_once(http, store, device, page_lines=4, cut_after=9)
    server.ignore_checkpoints = True
    run = api.sync_once(http, store, device, page_lines=4)
    assert run.repeats_after_ack >= 8  # the two stored pages of the first read came again


def test_an_ack_sent_twice_changes_nothing() -> None:
    server = world()
    http, store, device = phone(server)
    api.sync_once(http, store, device)
    before = dict(server.checkpoints[device])
    acks = [a.text() for a in store.book.seen.values()]
    assert http.post_acks(device, acks).status_code == httpx.codes.NO_CONTENT
    assert http.post_acks(device, acks).status_code == httpx.codes.NO_CONTENT
    assert server.checkpoints[device] == before
    assert api.sync_once(http, store, device).lines_read == 1


def test_a_checkpoint_ahead_of_the_cluster_resets_once_and_the_resync_equals_the_view() -> None:
    server = world()
    http, store, device = phone(server)
    api.sync_once(http, store, device)
    http.post_acks(device, [f'photo.v2:{server.xid + 10_000}:0:0'])
    run = api.sync_once(http, store, device)
    assert run.resets == 1
    assert run.first_type == 'sync.reset.v1'
    assert run.complete
    assert api.compare_store(http, store).differences == 0
    assert (
        api.sync_once(http, store, device).first_type == 'sync.complete.v1'
    )  # a reset never repeats


def test_a_checkpoint_below_the_floor_resets() -> None:
    server = world()
    http, store, device = phone(server)
    api.sync_once(http, store, device)
    server.floor = server.xid + 2
    assert api.sync_once(http, store, device).resets == 1


def test_a_feed_that_resets_twice_in_one_sync_is_an_error() -> None:
    server = world()
    http, store, device = phone(server)
    server.always_reset = True
    with pytest.raises(api.FeedError, match='second reset'):
        api.sync_once(http, store, device)


def test_an_unknown_type_version_is_refused_and_a_hidden_photo_arrives_as_a_delete_line() -> None:
    server = world()
    http, store, device = phone(server)
    with pytest.raises(api.FeedError, match='sync_type_unknown'):
        api.sync_once(http, store, device, kinds=['photo.v9'])
    api.sync_once(http, store, device)
    server.hide('img02')
    run = api.sync_once(http, store, device)
    assert 'img02' not in store.photos()
    assert (
        run.lines_read >= 3
    )  # the photo delete, the member delete (img02 is in 'trip') and the completion
    assert api.compare_store(http, store).differences == 0
    server.unhide('img02')
    api.sync_once(http, store, device)
    assert 'img02' in store.photos()

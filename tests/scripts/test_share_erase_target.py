"""The erase row's stale-zip probe picks a photo the ``keep`` link serves: the shared album's, never the photos link's."""

from __future__ import annotations

import pytest

from scripts.bench._share_planted import Item, Manifest
from scripts.bench._share_rows_privacy import zip_probe_target, zip_rule_target
from scripts.bench._share_world import StepError


def _manifest(items: list[Item], link: list[str]) -> Manifest:
    m = Manifest(seed=0)
    m.items = items
    m.album = link
    return m


def test_the_target_is_a_photo_of_the_album_the_keep_link_serves() -> None:
    """The keep link shares the album; a live world's photos link (another link) held no plain photo at all."""
    items = [
        Item('g1.jpg', 's', 'geo', image_id='i-g1'),
        Item('h1.jpg', 's', 'hidden', image_id='i-h1'),
        Item('p1.jpg', 's', 'plain', image_id='i-p1'),
    ]
    target = zip_probe_target(_manifest(items, ['h1.jpg', 'g1.jpg']), erased=set())
    assert target.file == 'g1.jpg'
    assert (
        zip_probe_target(_manifest(items, ['h1.jpg', 'p1.jpg', 'g1.jpg']), erased=set()).file
        == 'p1.jpg'
    )


def test_the_target_is_never_a_photo_the_link_keeps_out_or_one_just_erased() -> None:
    items = [
        Item('g1.jpg', 's', 'geo', image_id='i-g1'),
        Item('g2.jpg', 's', 'geo', image_id='i-g2'),
        Item('t1.jpg', 's', 'trashed', image_id='i-t1'),
    ]
    target = zip_probe_target(_manifest(items, ['t1.jpg', 'g1.jpg', 'g2.jpg']), erased={'i-g1'})
    assert target.file == 'g2.jpg'


def test_no_served_link_photo_stops_the_row_with_a_reason() -> None:
    items = [Item('t1.jpg', 's', 'trashed', image_id='i-t1')]
    with pytest.raises(StepError, match='no photo the keep link serves'):
        zip_probe_target(_manifest(items, ['t1.jpg']), erased=set())


def test_the_rule_probe_takes_another_photo_the_keep_link_serves() -> None:
    """The album holds geo photos only (the plain ones sit past it): the second probe reads the album too."""
    items = [
        Item('g1.jpg', 's', 'geo', image_id='i-g1'),
        Item('h1.jpg', 's', 'hidden', image_id='i-h1'),
        Item('g2.jpg', 's', 'geo', image_id='i-g2'),
    ]
    m = _manifest(items, ['g1.jpg', 'h1.jpg', 'g2.jpg'])
    target = zip_probe_target(m, erased=set())
    assert zip_rule_target(m, set(), target).file == 'g2.jpg'


def test_the_rule_probe_without_a_second_served_photo_stops_the_row_with_a_reason() -> None:
    items = [Item('g1.jpg', 's', 'geo', image_id='i-g1')]
    m = _manifest(items, ['g1.jpg'])
    with pytest.raises(StepError, match='second photo the keep link serves'):
        zip_rule_target(m, set(), zip_probe_target(m, erased=set()))

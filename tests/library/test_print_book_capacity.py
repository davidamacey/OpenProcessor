"""The automatic choice of a book targets a sensible size, not the profile's page maximum.

A year of photos became a 720-page book because the choice read ``max_pages`` photo pairs. Apple Photos
books stop at 100 pages and print services work in the 20 to 100 range; the profile maximum stays the hard
limit of a book the person builds or extends by hand.
"""

from __future__ import annotations

import dataclasses

from src.domain.print_geometry import load_catalogue
from src.services.library.prints import layout_job


def test_a_book_of_a_profile_with_a_large_maximum_reads_one_hundred_pages_of_photos() -> None:
    office = load_catalogue().profile('office')
    assert office.max_pages > layout_job.BOOK_AUTO_PAGES
    assert (
        layout_job.capacity_of('book', office, 1)
        == layout_job.BOOK_AUTO_PAGES * layout_job.BOOK_PHOTOS_PER_PAGE
    )


def test_a_profile_with_a_smaller_maximum_keeps_its_own_limit() -> None:
    small = dataclasses.replace(load_catalogue().profile('office'), min_pages=4, max_pages=40)
    assert layout_job.capacity_of('book', small, 1) == 40 * layout_job.BOOK_PHOTOS_PER_PAGE


def test_a_profile_whose_minimum_is_above_the_default_still_gets_a_book_it_accepts() -> None:
    big = dataclasses.replace(load_catalogue().profile('office'), min_pages=120, max_pages=300)
    assert layout_job.capacity_of('book', big, 1) == 120 * layout_job.BOOK_PHOTOS_PER_PAGE

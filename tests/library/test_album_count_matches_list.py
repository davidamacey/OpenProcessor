"""The album count the summary serves keeps the albums the album list keeps: a deleted album is a hidden
one (``delete_album`` writes ``entity_hidden``), so neither counts it."""

from __future__ import annotations

import re

from src.db.repos import library_albums, library_photo_reads as reads


def _conjuncts(sql: str) -> set[str]:
    """The ``AND`` terms after the ``WHERE``, with the table alias removed."""
    where = re.split(r'\bWHERE\b', sql, maxsplit=1)[1].split(' LIMIT ')[0]
    return {re.sub(r'\bes0?\.', '', t.strip()) for t in re.split(r'\bAND\b', where)}


def test_the_album_count_applies_every_condition_the_list_applies() -> None:
    counted = _conjuncts(str(reads.ALBUMS_SQL))
    listed = _conjuncts(library_albums.album_total_sql(view=[], hidden=False))
    assert listed <= counted


def test_the_album_count_leaves_out_a_deleted_album() -> None:
    assert 'NOT hidden' in _conjuncts(str(reads.ALBUMS_SQL))

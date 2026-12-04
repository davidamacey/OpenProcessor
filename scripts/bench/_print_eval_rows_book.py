"""The rows ``book`` and ``book_sources``: books from memories, an album, a range and a selection, and the too-few refusal."""

from __future__ import annotations

from typing import Any

from scripts.bench import library_eval_memories as mem
from scripts.bench._eval_api import paged
from scripts.bench._print_eval_kit import (
    BOOK_MEMORIES,
    HTTP_UNPROCESSABLE,
    Kit,
    RowError,
    derived_listing,
    disk_findings,
    error_code,
    findings_line,
    in_page_range,
    not_measured,
    placed_slots,
    route_cursor_param,
    route_page_limit,
    text_matches,
    verdict,
)


SELECTION_PHOTOS = 120
TOO_FEW_PHOTOS = 3
TOO_FEW_CODE = 'print_too_few_photos'


def chapter_titles(kit: Kit, memory_id: str) -> tuple[str, list[str]]:
    detail = kit.api.get(f'/library/memories/{memory_id}')
    return detail['title'], [c['title'] for c in detail['chapters'] if c.get('title')]


def titles_present(document: dict[str, Any], title: str, chapters: list[str]) -> bool:
    """The title page holds the memory's title and a chapter page holds each chapter title; a chapter titled as the
    book (a one-day memory) has no divider of its own, the title page already shows it (the layout's dedupe)."""

    def shown(role: str) -> list[str]:
        return [t['text'] for p in document['pages'] if p['role'] == role for t in p['texts']]

    on_title = shown('title')
    return any(text_matches(t, title) for t in on_title) and all(
        any(text_matches(t, c) for t in shown('chapter'))
        or (text_matches(c, title) and any(text_matches(t, c) for t in on_title))
        for c in chapters
    )


def row_book(kit: Kit) -> list[dict[str, Any]]:
    """Books of the three largest memories: the 8 rules, the page range, the titles, and the Disk bar."""
    kit.refuse_left_out_people()
    memories = sorted(mem.memories_with_photos(kit.api), key=lambda m: -len(m['photos']))
    memories = memories[:BOOK_MEMORIES]
    kit.cases.drop_row('book')
    profile = kit.profile()
    failed_rules = bad_range = bad_titles = 0
    left: list[str] = []
    changed: list[str] = []
    for memory in memories:
        before = derived_listing(kit.derived)
        body = kit.body('book', {'memory_id': memory['memory_id']}, {'captions': True})
        try:
            document, _output, path = kit.make('book', memory['memory_id'], body)
        except RowError as exc:
            print(f'book {memory["memory_id"]}: {exc}')
            failed_rules += 1
            continue
        found = kit.check_pdf(document, path, profile)
        print(findings_line(f'book {memory["memory_id"]}', found))
        failed_rules += bool(found)
        bad_range += not in_page_range(len(document['pages']), profile)
        title, chapters = chapter_titles(kit, memory['memory_id'])
        bad_titles += not titles_present(document, title, chapters)
        new_left, new_changed = disk_findings(before, derived_listing(kit.derived))
        left += new_left
        changed += new_changed
    n = len(memories)
    rows = [
        verdict('book_pdf_rules', failed_rules, n),
        verdict('book_page_range', bad_range, n),
        verdict('book_titles', bad_titles, n),
    ]
    if kit.derived is None:
        return rows + [
            not_measured(name, 'no --derived-root')
            for name in ('book_disk_ladder_left', 'book_disk_earlier_changed')
        ]
    return [
        *rows,
        verdict('book_disk_ladder_left', len(left), n),
        verdict('book_disk_earlier_changed', len(changed), n),
    ]


def in_order(image_ids: list[str], order: list[str]) -> bool:
    """Whether ``image_ids`` is a subsequence of ``order`` (the source's own order)."""
    position = {image_id: i for i, image_id in enumerate(order)}
    ranks = [position.get(i, -1) for i in image_ids]
    return -1 not in ranks and ranks == sorted(ranks)


def near_copy_twice(kit: Kit, image_ids: list[str]) -> bool:
    groups = [g for i in image_ids if (g := kit.photo(i).get('near_dup_group_id'))]
    return len(groups) != len(set(groups))


def book_from(
    kit: Kit, label: str, source: dict[str, Any], order: list[str] | None
) -> tuple[bool, bool, bool]:
    """``(rules failed, near copies twice, out of order)`` of one book; ``order`` None means time order."""
    profile = kit.profile()
    try:
        document, _output, path = kit.make(
            'book_sources', label, kit.body('book', source, {'captions': True})
        )
    except RowError as exc:
        print(f'book_sources {label}: {exc}')
        return True, False, False
    found = kit.check_pdf(document, path, profile)
    print(findings_line(f'book_sources {label}', found))
    image_ids = [s['image_id'] for _p, s in placed_slots(document)]
    if order is None:
        times = [kit.taken(i) for i in image_ids]
        ordered = times == sorted(times)
    else:
        ordered = in_order(image_ids, order)
    return bool(found), near_copy_twice(kit, image_ids), not ordered


def deepest_book_profile(kit: Kit) -> str:
    """The served book profile with the highest page minimum, picked by ``min_pages`` and never by name."""
    kit.profile()
    books = [p for p in kit.profiles['profiles'] if 'book' in p['kinds']]
    return str(max(books, key=lambda p: p['min_pages'])['profile_id'])


def too_few_refused(kit: Kit, image_ids: list[str]) -> bool:
    """A selection below the profile's minimum is refused with 422 ``print_too_few_photos`` and no document is made.

    The book goes to the profile with the highest page minimum: on a profile whose minimum a few photos can fill
    (an office printer's, one page) the same selection is rightly accepted.
    """
    limit = route_page_limit('/library/prints')
    name = route_cursor_param('/library/prints')
    before = sum(
        1 for _ in paged(kit.api, '/library/prints', 'prints', limit=limit, cursor_param=name)
    )
    source = {'selection': {'image_ids': image_ids[:TOO_FEW_PHOTOS]}}
    body = kit.body('book', source, {'captions': True}, profile_id=deepest_book_profile(kit))
    response = kit.api.request('POST', '/library/prints', body)
    after = sum(
        1 for _ in paged(kit.api, '/library/prints', 'prints', limit=limit, cursor_param=name)
    )
    return (
        response.status_code == HTTP_UNPROCESSABLE
        and error_code(response) == TOO_FEW_CODE
        and after == before
    )


def row_book_sources(kit: Kit) -> list[dict[str, Any]]:
    """Books from the album of 300, the busiest year and a selection: the rules, no near copy twice, the source's order."""
    kit.refuse_left_out_people()
    album_id, album_order = kit.album()
    year = kit.plan['year']
    selection = album_order[:SELECTION_PHOTOS]
    cases = (
        ('album', {'album_id': album_id}, album_order),
        ('range', {'range': {'start': f'{year}-01-01', 'end': f'{year}-12-31'}}, None),
        ('selection', {'selection': {'image_ids': selection}}, None),
    )
    results = [book_from(kit, label, source, order) for label, source, order in cases]
    n = len(results)
    return [
        verdict('sources_pdf_rules', sum(r[0] for r in results), n),
        verdict('sources_near_copies', sum(r[1] for r in results), n),
        verdict('sources_order', sum(r[2] for r in results), n),
        verdict('sources_too_few', int(not too_few_refused(kit, album_order)), 1),
    ]

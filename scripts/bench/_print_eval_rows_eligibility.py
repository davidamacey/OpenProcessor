"""The row ``eligibility``: a person excluded after a book was made (stale slots, refused export, 410 file, relayout)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from scripts.bench import library_eval_memories as mem
from scripts.bench._eval_api import refuse, wait_job
from scripts.bench._print_eval_kit import (
    HTTP_UNPROCESSABLE,
    JOB_TIMEOUT,
    Kit,
    RowError,
    error_code,
    export,
    placed_slots,
    verdict,
)


PERSON_PHOTOS = 20  # the planted set: this many photos of one person placed inside one series
PERSON_IN_MEMORY_MIN = (
    3  # the person's photos in the chosen memory: enough slots to go stale and be replaced
)
ROW = 'eligibility'
HTTP_GONE = 410
STALE_EXPORT_CODE = 'print_stale_slots'
# the earlier file serves nothing: 410 stale while its sweep is queued, or 410 swept once the exclusion's own sweep
# (which the row waits for) has taken it
GONE_FILE_CODES = ('print_output_stale', 'print_output_swept')


def person_in_memory(kit: Kit) -> tuple[str, str, str] | None:
    """``(memory id, person id, person's name or id)``: the memory that shows one person most often and that person, at
    least ``PERSON_IN_MEMORY_MIN`` times. A memory holds a curated few photos and spreads its people, so the planted
    series of ``PERSON_PHOTOS`` reaches a memory only in part; which memory and how many are the product's to decide."""
    best: tuple[int, str, str] | None = None
    for memory in mem.memories_with_photos(kit.api):
        counts: Counter[str] = Counter()
        for image_id in memory['photos']:
            counts.update(
                {f['person_id'] for f in kit.photo(image_id)['faces'] if f.get('person_id')}
            )
        for person_id, n in counts.most_common(1):
            if n >= PERSON_IN_MEMORY_MIN and (best is None or n > best[0]):
                best = (n, memory['memory_id'], person_id)
    return None if best is None else (best[1], best[2], best[2])


def slots_of(kit: Kit, document: dict[str, Any], person_id: str) -> list[dict[str, Any]]:
    """The slots whose photo shows the person (by the photo's own faces, read fresh)."""
    return [
        slot
        for _page, slot in placed_slots(document)
        if any(
            f.get('person_id') == person_id
            for f in kit.api.get(f'/library/photos/{slot["image_id"]}')['faces']
        )
    ]


def row_eligibility(kit: Kit) -> list[dict[str, Any]]:
    """Exclude the person after the book is made; the document, the export, the old file and a relayout must follow.

    The row removes its own rule and forgets its own case when it ends. A ``block`` rule on a person leaves that person
    out of every output made afterwards (books, calendars, sheets), so a rule left behind would change every later
    row. The case holds the file exported before the exclusion; the document is relaid after it, so a later row that
    compared the two would count a difference the product does not have.
    """
    planted = person_in_memory(kit)
    if planted is None:
        refuse(
            f'no person has {PERSON_IN_MEMORY_MIN} photos in one memory: the planted set is missing'
        )
    memory_id, person_id, _name = planted
    body = kit.body('book', {'memory_id': memory_id}, {'captions': True})
    rule_id: str | None = None
    try:
        try:
            document, first, _path = kit.make(ROW, memory_id, body)
        except RowError as exc:
            refuse(f'the book before the exclusion could not be made: {exc}')
        rule = kit.api.post(
            '/library/exclusions',
            {'subject_kind': 'person', 'subject': {'person_id': person_id}, 'level': mem.LEVEL},
        )
        rule_id = rule['rule']['rule_id']
        if rule.get('sweep_job_id'):
            wait_job(kit.api, rule['sweep_job_id'], JOB_TIMEOUT)
        return excluded_after_book(kit, document['print_id'], first, person_id)
    finally:
        kit.cases.drop_row(ROW)
        if rule_id is not None:
            kit.api.request('DELETE', f'/library/exclusions/{rule_id}').raise_for_status()


def excluded_after_book(
    kit: Kit, print_id: str, first: dict[str, Any], person_id: str
) -> list[dict[str, Any]]:
    """The four verdicts of the person's rule against the book made before it (``first`` is that book's output)."""
    stale = kit.api.get(f'/library/prints/{print_id}')
    theirs = slots_of(kit, stale, person_id)
    not_stale = sum(not s['stale'] for s in theirs)
    refused = kit.api.request('POST', f'/library/prints/{print_id}/export', {})
    export_ok = (
        refused.status_code == HTTP_UNPROCESSABLE
        and error_code(refused) == STALE_EXPORT_CODE
        and kit.api.get(f'/library/prints/{print_id}/output')['output_id'] == first['output_id']
    )
    gone = kit.api.request('GET', f'/library/prints/{print_id}/output/file')
    file_ok = gone.status_code == HTTP_GONE and error_code(gone) in GONE_FILE_CODES
    if not file_ok:
        print(f'eligibility: the earlier file answered {gone.status_code} {error_code(gone)!r}')
    relaid = kit.api.post(f'/library/prints/{print_id}/relayout', {'keep_edited': False})
    wait_job(kit.api, relaid['id'], JOB_TIMEOUT)
    after = kit.api.get(f'/library/prints/{print_id}')
    left = len(slots_of(kit, after, person_id))
    try:
        export(kit.api, print_id)
    except RowError as exc:
        print(f'eligibility: the export after the relayout failed: {exc}')
        left += 1
    print(
        "eligibility: the erased-photo step is not run by the kit (an erase is the owner's act); tests/library/test_print_stale.py covers it"
    )
    return [
        verdict('eligibility_not_stale', not_stale, max(len(theirs), 1)),
        verdict('eligibility_export_refused', int(not export_ok), 1),
        verdict('eligibility_file_gone', int(not file_ok), 1),
        verdict('eligibility_after_relayout', left, max(len(theirs), 1)),
    ]

"""Row ``hints`` of the chapter 17 gate (lane EK17): a phone's readings and title drafts never override the server.

Routes and models are those of ``chapters/17_lanes/INTERFACE.md`` sections 7 and 10 (the wire modules ``phone_hints`` and
``phone_titles``): ``POST {L}/phone/hints``, ``GET {L}/phone/title_requests``, ``POST {L}/phone/title_drafts``,
``POST {L}/memories/{id}/title_draft/use|dismiss``, ``photo.phone_hints`` in ``GET {L}/photos/{id}`` and
``title_draft`` in ``GET {L}/memories/{id}``; the title edit and its undo are chapter 5's ``PATCH {L}/memories/{id}``
and ``POST {L}/operations/{op_id}/undo``.

Part one: 100 photos that already have server text and server labels receive hints of the four kinds; the server's
values of those photos are read before and after, and every one must be unchanged, with the hints served beside
them (device, model, payload as sent). A hint for a photo outside the phone's view is dropped and counted, and the
library search for the hint text answers the same photos before and after (a hint is never searched). Part two (``--drafts on``): a draft is a suggestion until
"Use this title"; a stale revision is refused; undo brings back the template title; a dismissed draft changes
nothing. With ``--drafts off`` (the install has the server setting Phones, title drafts, off) nothing is stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import httpx

from scripts.bench._phone_api import timeline_view
from scripts.bench._phone_kit import Kit, SetupError, new_phone, not_measured, score


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from scripts.bench._eval_api import Bar
    from scripts.bench._phone_api import PhoneHttp

HINT_PHOTOS: Final = 100
OUTSIDE_PHOTOS: Final = 5
SCAN_LIMIT: Final = 3_000  # photos whose info is read to find the 100 with server text and labels
BATCH: Final = 200  # HintBatch.items at most (INTERFACE section 7)
DEVICE_NAME: Final = 'EK17 scripted phone (hints)'
MODEL: Final = 'EK17 stand-in reader, 1.0'
HINT_TEXT: Final = 'ek17 hint text'
HINT_LABEL: Final = 'ek17-hint-label'
DRAFT_TITLE: Final = 'EK17 draft title'
PHONE_HINTS: Final = 'phone_hints'
KINDS: Final = ('text', 'labels', 'quality', 'aesthetics')
DRAFT_MODES: Final = ('on', 'off', 'skip')
USED, DISMISSED, OFFERED = 'used', 'dismissed', 'offered'
STALE_CODE: Final = 'title_facts_changed'


# ------------------------------------------------------------------ pure parts


def has_server_values(detail: Mapping[str, Any]) -> bool:
    """A photo with server text read in it and server labels (objects) found in it."""
    return bool((detail.get('text') or {}).get('ocr')) and bool(detail.get('objects'))


def server_values(detail: Mapping[str, Any]) -> dict[str, Any]:
    """Everything the info serves except the phones' hints: what the server itself decided."""
    return {k: v for k, v in detail.items() if k != PHONE_HINTS}


def hint_payloads(index: int) -> dict[str, dict[str, Any]]:
    """The four hints sent for one photo: contradicting the server on purpose, so an override would show."""
    return {
        'text': {
            'lines': [
                {
                    'text': f'{HINT_TEXT} {index}',
                    'box': [0.1, 0.1, 0.5, 0.2],
                    'confidence': 0.9,
                }
            ]
        },
        'labels': {'labels': [{'label': HINT_LABEL, 'confidence': 0.8}]},
        'quality': {'name': 'captureQuality', 'value': 0.5},
        'aesthetics': {'name': 'overallScore', 'value': 0.25},
    }


def hint_items(image_ids: Sequence[str]) -> list[dict[str, Any]]:
    return [
        {'image_id': image_id, 'kind': kind, 'model': MODEL, 'payload': payload}
        for index, image_id in enumerate(image_ids)
        for kind, payload in hint_payloads(index).items()
    ]


def changed_server_values(
    before: Mapping[str, Mapping[str, Any]], after: Mapping[str, Mapping[str, Any]]
) -> int:
    """Photos whose server-decided values are not the same after the hints (a missing photo counts)."""
    return sum(
        1
        for image_id, was in before.items()
        if image_id not in after or server_values(after[image_id]) != server_values(was)
    )


def hints_not_beside(
    after: Mapping[str, Mapping[str, Any]], image_ids: Sequence[str], device: str
) -> int:
    """Photos whose info does not serve all four hints as sent, labelled with this phone and the model."""
    bad = 0
    for index, image_id in enumerate(image_ids):
        served = {h.get('kind'): h for h in after.get(image_id, {}).get(PHONE_HINTS) or []}
        for kind, payload in hint_payloads(index).items():
            h = served.get(kind)
            if (
                not h
                or h.get('device') != device
                or h.get('model') != MODEL
                or h.get('payload') != payload
            ):
                bad += 1
                break
    return bad


def changed_by_hints(
    before: Sequence[Mapping[str, Any]],
    after: Sequence[Mapping[str, Any]],
    image_ids: Sequence[str],
) -> int:
    """Photos of the hinted set that the search for the hint text returns now and did not before the
    hints were sent (or the reverse). The search is by meaning as well as by words and returns its best
    ``limit`` photos for any text, so a hinted photo can be among them by chance; only a change caused by
    the hints counts."""
    wanted = set(image_ids)
    was = {t.get('image_id') for t in before} & wanted
    now = {t.get('image_id') for t in after} & wanted
    return len(was ^ now)


def outside_ids(real_id: str, held: set[str], count: int) -> list[str]:
    """``count`` ids shaped like ``real_id`` that no photo of the view holds (the last four characters changed)."""
    out: list[str] = []
    for tail in range(count * 64):
        candidate = f'{real_id[:-4]}{tail:04x}'
        if candidate not in held and candidate not in out:
            out.append(candidate)
        if len(out) == count:
            return out
    raise SetupError('could not make ids outside the view')


@dataclass(frozen=True)
class DraftObservations:
    """What the row saw of one memory, as plain values (the bars are judged on these)."""

    title_before: str
    title_after_offer: str
    draft_after_offer: Mapping[str, Any] | None
    stale_refused_codes: Sequence[str]
    title_after_use: str
    draft_after_use: Mapping[str, Any] | None
    title_after_undo: str
    title_after_dismiss: str
    draft_after_dismiss: Mapping[str, Any] | None


def draft_failures(o: DraftObservations) -> dict[str, int]:
    """One 0 or 1 per bar of the draft checks: 1 is the thing the gate row forbids."""
    offered = o.draft_after_offer or {}
    return {
        'drafts_title_changed_before_use': int(
            o.title_after_offer != o.title_before or offered.get('state') != OFFERED
        ),
        'drafts_stale_stored': int(STALE_CODE not in o.stale_refused_codes),
        'drafts_use_not_applied': int(
            o.title_after_use != DRAFT_TITLE or (o.draft_after_use or {}).get('state') != USED
        ),
        'drafts_undo_not_restoring': int(o.title_after_undo != o.title_before),
        'drafts_dismiss_changed_title': int(
            o.title_after_dismiss != o.title_before
            or (o.draft_after_dismiss or {}).get('state') != DISMISSED
        ),
    }


# ------------------------------------------------------------------ the library calls


def detail_of(http: PhoneHttp, image_id: str) -> dict[str, Any] | None:
    answer = http.send('GET', f'/photos/{image_id}')
    if answer.status_code == httpx.codes.NOT_FOUND:
        return None
    answer.raise_for_status()
    return dict(answer.json())


def photos_with_server_values(
    http: PhoneHttp, view: Iterable[str], want: int
) -> dict[str, dict[str, Any]]:
    """The first ``want`` photos of ``view`` that have server text and labels (reads at most SCAN_LIMIT)."""
    found: dict[str, dict[str, Any]] = {}
    for scanned, image_id in enumerate(view):
        if scanned >= SCAN_LIMIT or len(found) >= want:
            break
        detail = detail_of(http, image_id)
        if detail and has_server_values(detail):
            found[image_id] = detail
    return found


def post_hints(
    http: PhoneHttp, device: str, items: Sequence[dict[str, Any]]
) -> tuple[int, int, bool]:
    """``(stored, dropped, sentence_served)`` summed over the batches."""
    stored = dropped = 0
    sentence = True
    for start in range(0, len(items), BATCH):
        answer = http.send(
            'POST',
            '/phone/hints',
            json={'device_id': device, 'items': list(items[start : start + BATCH])},
        )
        answer.raise_for_status()
        body = answer.json()
        stored += int(body['stored'])
        dropped += int(body['dropped'])
        sentence = sentence and (not body['dropped'] or bool(body.get('dropped_sentence')))
    return stored, dropped, sentence


def search_tiles(http: PhoneHttp, text: str) -> list[dict[str, Any]] | None:
    """Photos the library search returns for ``text``; ``None`` when search cannot answer (no text model up)."""
    answer = http.send('GET', '/search', params={'q': text, 'limit': 200})
    if not answer.is_success:
        return None
    return list(answer.json().get('photos', []))


def row_hints(kit: Kit, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Hints beside the server's values, then (by ``--drafts``) the title drafts."""
    mode = kit.option('drafts') or 'on'
    if mode not in DRAFT_MODES:
        raise SetupError(f'--drafts is one of {", ".join(DRAFT_MODES)}')
    http = kit.http
    view = sorted(timeline_view(http))
    with_values = photos_with_server_values(http, view, HINT_PHOTOS)
    ids = list(with_values)
    _, device = new_phone(http, DEVICE_NAME)
    before = {i: detail_of(http, i) or {} for i in ids}
    searched_before = search_tiles(http, HINT_TEXT)
    outside = outside_ids(ids[0], set(view), OUTSIDE_PHOTOS) if ids else []
    stored, dropped, sentence = post_hints(http, device, hint_items(ids) + hint_items(outside))
    after = {i: detail_of(http, i) or {} for i in ids}
    searched_after = search_tiles(http, HINT_TEXT)
    out = [
        score(bars, 'hints_server_values_changed', changed_server_values(before, after), len(ids)),
        score(bars, 'hints_not_served_beside', hints_not_beside(after, ids, DEVICE_NAME), len(ids)),
        score(
            bars, 'hints_not_stored', max(len(ids) * len(KINDS) - stored, 0), len(ids) * len(KINDS)
        ),
        score(
            bars,
            'hints_outside_view_not_dropped',
            int(dropped != len(outside) * len(KINDS)) + int(not sentence),
            max(len(outside), 1),
        ),
    ]
    if searched_before is None or searched_after is None:
        out.append(
            not_measured(
                bars, 'hints_found_by_search', 'GET {L}/search did not answer (no text model)'
            )
        )
    else:
        out.append(
            score(
                bars,
                'hints_found_by_search',
                changed_by_hints(searched_before, searched_after, ids),
                len(ids),
            )
        )
    return out + draft_rows(kit, bars, device, mode)


# ------------------------------------------------------------------ title drafts


def title_requests(
    http: PhoneHttp, device: str, *, tolerate_refusal: bool = False
) -> list[dict[str, Any]]:
    """The memories that want a draft; with ``tolerate_refusal`` an install with drafts off may answer an error."""
    answer = http.send('GET', '/phone/title_requests', params={'device_id': device})
    if tolerate_refusal and not answer.is_success:
        return []
    answer.raise_for_status()
    return list(answer.json()['items'])


def memory_of(http: PhoneHttp, memory_id: str) -> dict[str, Any]:
    answer = http.send('GET', f'/memories/{memory_id}')
    answer.raise_for_status()
    return dict(answer.json())


def post_draft(
    http: PhoneHttp, device: str, memory_id: str, revision: int, text: str = DRAFT_TITLE
) -> httpx.Response:
    return http.send(
        'POST',
        '/phone/title_drafts',
        json={
            'device_id': device,
            'items': [{'memory_id': memory_id, 'facts_revision': revision, 'draft': text}],
        },
    )


def refusal_codes(answer: httpx.Response) -> list[str]:
    """Codes of the refused drafts of a ``TitleDraftAnswer``, or the code of an HTTP refusal."""
    if answer.is_success:
        return [r['code'] for r in answer.json().get('refused', [])]
    detail = answer.json().get('detail') if answer.content else None
    return [detail['error']] if isinstance(detail, dict) and detail.get('error') else []


def undo_last_title_edit(http: PhoneHttp) -> None:
    ops = http.get('/operations', limit=20)['operations']
    edit = next((o for o in ops if o['kind'] == 'memory_edit' and not o['undone']), None)
    if edit is None:
        raise SetupError('no memory_edit operation to undo')
    http.send('POST', f'/operations/{edit["op_id"]}/undo').raise_for_status()


def draft_rows(kit: Kit, bars: Mapping[str, Bar], device: str, mode: str) -> list[dict[str, Any]]:
    if mode == 'skip':
        return []
    http = kit.http
    requests = title_requests(http, device, tolerate_refusal=mode == 'off')
    memories = (
        requests
        if requests
        else [
            {'memory_id': m['memory_id'], 'facts_revision': 0}
            for m in http.get('/memories')['memories'][:1]
        ]
    )
    if not memories:
        return [
            not_measured(
                bars,
                'drafts_off_stored' if mode == 'off' else 'drafts_title_changed_before_use',
                'the library has no memory',
            )
        ]
    memory_id = memories[0]['memory_id']
    if mode == 'off':
        answer = post_draft(http, device, memory_id, int(memories[0]['facts_revision']))
        kept = int(answer.is_success and answer.json().get('stored', 0) > 0)
        kept += int(memory_of(http, memory_id).get('title_draft') is not None)
        return [score(bars, 'drafts_off_stored', kept, 1)]
    return draft_on_rows(http, bars, device, memories[0])


def draft_on_rows(
    http: PhoneHttp, bars: Mapping[str, Bar], device: str, request: Mapping[str, Any]
) -> list[dict[str, Any]]:
    memory_id, revision = str(request['memory_id']), int(request['facts_revision'])
    title_before = str(memory_of(http, memory_id)['title'])
    post_draft(http, device, memory_id, revision).raise_for_status()
    offered = memory_of(http, memory_id)
    stale = refusal_codes(post_draft(http, device, memory_id, revision + 1, 'stale draft'))
    http.send('POST', f'/memories/{memory_id}/title_draft/use').raise_for_status()
    used = memory_of(http, memory_id)
    undo_last_title_edit(http)
    undone = memory_of(http, memory_id)
    fresh = next(r for r in title_requests(http, device) if r['memory_id'] == memory_id)
    post_draft(http, device, memory_id, int(fresh['facts_revision'])).raise_for_status()
    http.send('POST', f'/memories/{memory_id}/title_draft/dismiss').raise_for_status()
    dismissed = memory_of(http, memory_id)
    failures = draft_failures(
        DraftObservations(
            title_before,
            str(offered['title']),
            offered.get('title_draft'),
            stale,
            str(used['title']),
            used.get('title_draft'),
            str(undone['title']),
            str(dismissed['title']),
            dismissed.get('title_draft'),
        )
    )
    return draft_scores(bars, failures)


def draft_scores(bars: Mapping[str, Bar], failures: Mapping[str, int]) -> list[dict[str, Any]]:
    """One verdict per draft bar (named here so each bar is scored by a literal name)."""
    return [
        score(
            bars, 'drafts_title_changed_before_use', failures['drafts_title_changed_before_use'], 1
        ),
        score(bars, 'drafts_stale_stored', failures['drafts_stale_stored'], 1),
        score(bars, 'drafts_use_not_applied', failures['drafts_use_not_applied'], 1),
        score(bars, 'drafts_undo_not_restoring', failures['drafts_undo_not_restoring'], 1),
        score(bars, 'drafts_dismiss_changed_title', failures['drafts_dismiss_changed_title'], 1),
    ]

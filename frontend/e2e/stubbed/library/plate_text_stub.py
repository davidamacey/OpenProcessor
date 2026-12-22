"""Stub data for plate text: a photo's plate readings (read, corrected, "not a plate"), the
library's plate switch and display choices through the privacy settings, the served words, the plate filter of the photo
lists, the Vehicles page and one vehicle's sightings. Shaped like the wire models' examples
(`contracts/ts/libraryWire.ts`: `PlateTextReading`, `PhotoPlateTextReadings`,
`PrivacySettings`, `PlateTextWords`).

`serve_plates(stub)` serves the viewer (`viewer_stub.serve_viewer`) and this module's routes on top
of it, and returns the `Plates` a test reads and changes. The vehicles routes answer the
generated models `Vehicle`, `VehiclePage`, `VehicleSightings` and `VehicleSighting`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlparse

from calendar_stub import things_status
from encoder_stub import serve_encoder
from fixtures.contract import job
from fixtures.wire import library_model, plate_text_words, privacy_settings
from holiday_stub import serve_holiday_places
from stub_data import LIBRARY_PREFIX, tile
from viewer_stub import Viewer, serve_viewer


OFF_SENTENCE = 'Plate reading is off for this library.'
UNAVAILABLE = 'The plate detector is not installed on this server.'
UNAVAILABLE_SENTENCE = 'The plate detector is not installed on this server'
WORD_AGREE = 'Both readers agree'
WORD_DISAGREE = 'The readers disagree: check it'
WORD_SINGLE = 'Read by PP-OCR alone'

SORT_LABELS = {
    'plate': 'Plate',
    'count': 'Most sightings',
    'last_seen': 'Last seen',
    'first_seen': 'First seen',
    'confidence': 'Clearest reading',
}


def reading(
    box_id: str = 'b1',
    text: str = 'AB-123-CD',
    *,
    agreement: str = 'agree',
    texts: dict[str, str] | None = None,
    source: str = 'machine',
    tier: str | None = 'confident',
    box: list[float] | None = None,
    vehicle: str = 'veh-1',
) -> dict[str, Any]:
    return library_model(
        'PlateTextReading',
        vehicle_item=vehicle,
        box_id=box_id,
        bbox_norm=box or [0.42, 0.55, 0.61, 0.63],
        text=text,
        tier=None if source == 'person' else tier,
        agreement=agreement,
        texts=texts,
        reader=None if source == 'person' else 'line_reader',
        source=source,
    )


def vehicle(vehicle_id: str, text: str, count: int, last_seen: str | None = '2024-06-03') -> dict:
    return library_model(
        'Vehicle',
        vehicle_id=vehicle_id,
        text=text,
        sighting_count=count,
        photo_count=count,
        video_count=0,
        clearness='confident',
        has_places=False,
        cover_kind='photo',
        first_seen=last_seen,
        last_seen=last_seen,
        cover_image_id=f'cover-{vehicle_id}',
        cover_thumbnail_url=f'{LIBRARY_PREFIX}/images/cover-{vehicle_id}/thumbnail',
    )


def _fold(text: str) -> str:
    return ''.join(c for c in text.upper() if c.isalnum())


def _sighting(row: dict[str, Any], i: int) -> dict[str, Any]:
    """The i-th photo sighting of a vehicle: it opens the stub's photo `i` of June 2024."""
    photo = tile('2024-06', i, 'June 2024')
    return library_model(
        'VehicleSighting',
        sighting_id=f'p.{photo["image_id"]}.b1',
        kind='photo',
        image_id=photo['image_id'],
        thumbnail_url=photo['thumbnail_url'],
        seen_at=photo['taken_local'],
        seen_utc=photo['taken_local'],
        place=None,
        open={'image_id': photo['image_id'], 't': None},
    )


def default_vehicles() -> list[dict[str, Any]]:
    return [
        vehicle('veh-1', 'AB-123-CD', 12, '2024-06-03'),
        vehicle('veh-2', 'XY-999-ZZ', 40, '2023-01-15'),
        vehicle('veh-3', 'KLM 4567', 3, '2025-02-20'),
    ]


@dataclass
class Plates:
    # Set by `serve_plates`; the viewer the plates are served on.
    viewer: Viewer = field(init=False)
    # The readings of each photo, by image id.
    readings: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # The library's plate mode and whether the detector is installed.
    mode: str = 'raw'
    available: bool = True
    reason: str | None = None
    revision: int = 1
    vehicles: list[dict[str, Any]] = field(default_factory=default_vehicles)
    page_size: int | None = None
    # What the tests assert on.
    corrections: list[tuple[str, str, str]] = field(default_factory=list)
    rejections: list[tuple[str, str]] = field(default_factory=list)
    privacy_writes: list[dict[str, Any]] = field(default_factory=list)
    draws: list[tuple[str, list[float], str]] = field(default_factory=list)
    purges: list[str] = field(default_factory=list)
    estimate_photos: int = 1204
    vehicle_queries: list[dict[str, list[str]]] = field(default_factory=list)

    def refresh(self, image_id: str) -> None:
        """The photo's one line of the info panel, from its readings."""
        rows = self.readings.get(image_id)
        if self.mode == 'off':
            line = {'state': 'off', 'count': 0, 'to_check': 0}
        elif rows is None:
            line = {'state': 'pending', 'count': 0, 'to_check': 0}
        else:
            line = {
                'state': 'done' if rows else 'none_found',
                'count': len(rows),
                'to_check': sum(r['agreement'] == 'disagree' for r in rows),
            }
        self.viewer.plate_text[image_id] = line

    def privacy(self) -> dict[str, Any]:
        return privacy_settings(
            plate_mode=self.mode,
            ceiling='raw',
            effective_mode=self.mode,
            raw_retention_days=None,
            faces=dict.fromkeys(('in_app', 'shares', 'exports'), 'show'),
            plates=dict.fromkeys(('in_app', 'shares', 'exports'), 'show'),
            revision=self.revision,
            purge_job_id=None,
        )


def _query(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


def _refusal(status: int, error: str, message: str) -> tuple[int, dict[str, Any]]:
    return (status, {'detail': {'error': error, 'message': message}})


def serve_plates(stub: Any, p: Plates | None = None) -> Plates:
    v = serve_viewer(stub)
    p = p or Plates()
    p.viewer = v

    def answer(image_id: str) -> Any:
        return library_model(
            'PhotoPlateTextReadings', image_id=image_id, readings=p.readings.get(image_id, [])
        )

    def read(_r: Any, m: Any) -> Any:
        if p.mode == 'off':
            return _refusal(400, 'plate_text_off', OFF_SENTENCE)
        return answer(m.group(1))

    def find(image_id: str, box_id: str) -> dict[str, Any] | None:
        return next((r for r in p.readings.get(image_id, []) if r['box_id'] == box_id), None)

    def correct(request: Any, m: Any) -> Any:
        image_id, box_id = m.group(1), m.group(2)
        row = find(image_id, box_id)
        if row is None:
            return _refusal(404, 'reading_not_found', 'That plate was removed.')
        text = request.post_data_json['text']
        if '#' in text:
            return _refusal(422, 'text_charset', 'Use letters, digits, spaces and hyphens only.')
        p.corrections.append((image_id, box_id, text))
        row.update(
            text=text, source='person', tier=None, agreement='single', texts=None, reader=None
        )
        p.refresh(image_id)
        return answer(image_id)

    def reject(_r: Any, m: Any) -> Any:
        image_id, box_id = m.group(1), m.group(2)
        p.readings[image_id] = [r for r in p.readings.get(image_id, []) if r['box_id'] != box_id]
        p.rejections.append((image_id, box_id))
        p.refresh(image_id)
        return answer(image_id)

    stub.on('GET', r'/library/photos/([^/]+)/plate_text$', read)
    stub.on('PUT', r'/library/photos/([^/]+)/plate_text/([^/?]+)', correct)
    stub.on('DELETE', r'/library/photos/([^/]+)/plate_text/([^/?]+)', reject)

    def draw(request: Any, m: Any) -> Any:
        image_id = m.group(1)
        body = request.post_data_json
        if body['text'].startswith('NOCAR'):
            return _refusal(
                422, 'box_outside_vehicle', 'The plate does not lie inside a vehicle of the photo.'
            )
        p.draws.append((image_id, body['bbox_norm'], body['text']))
        rows = p.readings.setdefault(image_id, [])
        rows.append(
            reading(
                f'd{len(rows) + 1}',
                body['text'],
                agreement='single',
                source='person',
                box=body['bbox_norm'],
            )
        )
        p.refresh(image_id)
        return answer(image_id)

    stub.on('POST', r'/library/photos/([^/]+)/plate_text$', draw)

    def estimate(_r: Any, _m: Any) -> Any:
        return library_model(
            'PlateTextEstimate',
            photos=p.estimate_photos,
            sentence=f'{p.estimate_photos:,} photos hold a vehicle large enough to read a plate.',
        )

    def purge(request: Any, _m: Any) -> Any:
        if p.mode != 'off':
            return _refusal(409, 'plate_text_still_on', 'Turn plate text off first.')
        p.purges.append(request.headers.get('idempotency-key', ''))
        return library_model('PlateTextPurge', job_id='job-1')

    stub.on('GET', r'/library/plate_text/estimate$', estimate)
    stub.on('POST', r'/library/plate_text/purge$', purge)
    stub.on('GET', r'/jobs/job-1$', job('job-1', 'completed', kind='plate_text_purge'))

    def privacy_read(_r: Any, _m: Any) -> Any:
        return p.privacy()

    def privacy_write(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        if body['expected_revision'] != p.revision:
            return _refusal(409, 'revision_conflict', 'The setting changed; reload and try again.')
        if body['plate_mode'] == 'raw' and not p.available:
            return _refusal(409, 'plate_text_unavailable', UNAVAILABLE)
        p.privacy_writes.append(body)
        p.mode = body['plate_mode']
        p.revision += 1
        return p.privacy()

    stub.on('GET', r'/privacy$', privacy_read)
    stub.on('PUT', r'/privacy$', privacy_write)
    stub.on(
        'GET',
        r'/plate_text/words$',
        lambda *_: plate_text_words(
            agreements={
                'agree': {'label': WORD_AGREE, 'help': 'Two readers read the same text.'},
                'disagree': {'label': WORD_DISAGREE, 'help': 'The readers read different text.'},
                'single': {
                    'label': WORD_SINGLE,
                    'help': 'Install the plate reader with ./openprocessor models install.',
                },
            }
        ),
    )

    def settings(_r: Any, _m: Any) -> Any:
        return library_model(
            'LibrarySettings',
            plate_text_mode=p.mode,
            plate_text_available=p.available,
            plate_text_unavailable_reason=p.reason,
            plate_text_reader='pair',
            revision=7,
        )

    stub.on('GET', r'/library/settings$', settings)
    # What the settings page reads beside the plate switch.
    serve_holiday_places(stub)
    serve_encoder(stub)
    stub.on('GET', r'/library/meanings/status$', lambda *_: things_status())

    def listing(request: Any, _m: Any) -> Any:
        q = _query(request)
        p.vehicle_queries.append(q)
        if p.mode == 'off':
            return _refusal(400, 'plate_text_off', OFF_SENTENCE)
        rows = list(p.vehicles)
        needle = _fold(q.get('q', [''])[0])
        if needle:
            rows = [r for r in rows if needle in _fold(r['text'])]
        # As the server: plate order only without a search; a search also serves the aggregates.
        sorts = ['plate', 'count', 'last_seen', 'first_seen', 'confidence'] if needle else ['plate']
        sort = q.get('sort', ['plate'])[0]
        if sort not in sorts:
            return _refusal(400, 'vehicle_sort_needs_search', 'Add a plate to sort by this.')
        if sort == 'last_seen':
            rows.sort(key=lambda r: r['last_seen'] or '', reverse=True)
        elif sort == 'count':
            rows.sort(key=lambda r: r['sighting_count'], reverse=True)
        else:
            rows.sort(key=lambda r: _fold(r['text']))
        start = int(q.get('cursor', ['0'])[0])
        size = p.page_size or int(q.get('limit', ['100'])[0])
        chunk = rows[start : start + size]
        end = start + len(chunk)
        return library_model(
            'VehiclePage',
            vehicles=chunk,
            sort_options=[{'id': s, 'label': SORT_LABELS[s]} for s in sorts],
            next_cursor=str(end) if end < len(rows) else None,
        )

    def one(_r: Any, m: Any) -> Any:
        return next(r for r in p.vehicles if r['vehicle_id'] == m.group(1))

    def sightings(request: Any, m: Any) -> Any:
        row = one(request, m)
        q = _query(request)
        start = int(q.get('cursor', ['0'])[0])
        limit = int(q.get('limit', ['100'])[0])
        end = min(row['sighting_count'], start + limit)
        return library_model(
            'VehicleSightings',
            vehicle_id=row['vehicle_id'],
            next_cursor=str(end) if end < row['sighting_count'] else None,
            sightings=[_sighting(row, i) for i in range(start, end)],
        )

    stub.on('GET', r'/library/vehicles$', listing)
    stub.on('GET', r'/library/vehicles/([^/]+)/sightings$', sightings)
    stub.on('GET', r'/library/vehicles/([^/]+)$', one)
    return p

import { describe, expect, it } from 'vitest';
import type { CaptureWire, OverrideRow } from '$contracts/ts/libraryWire';
import {
  describeChange,
  formatCoordinates,
  formatLocalTime,
  formatOffset,
  locationSource,
  parseCoordinates,
  textSource,
  timeSource,
} from '$lib/library/metadataFormat';

const capture = (over: Partial<CaptureWire> = {}): CaptureWire => ({
  exif_status: 'ok',
  parser: 'capture@2',
  taken_local: '2019-06-14T18:22:05',
  taken_utc: '2019-06-14T17:22:05',
  offset_minutes: 60,
  time_source: 'exif_original',
  offset_source: 'exif_offset',
  time_precision: 'second',
  camera_make: null,
  camera_model: null,
  lens_model: null,
  focal_length_mm: null,
  focal_length_35mm: null,
  orientation: 1,
  location: null,
  has_location: false,
  serial_suffix: '4821',
  software: 'X-T3 Ver.5.10',
  title: null,
  caption: null,
  keywords_read: [],
  ...over,
});
const override = (field: string): OverrideRow => ({ field, value: 1, op_id: 'op-1' });

describe('formatLocalTime', () => {
  it('writes the wall-clock time as it is, with no zone shift', () => {
    expect(formatLocalTime('2019-06-14T18:22:05', 'en-GB')).toBe('14 Jun 2019, 18:22:05');
    expect(formatLocalTime('2019-01-01T00:00:00', 'en-GB')).toBe('1 Jan 2019, 00:00:00');
  });

  it('follows the locale clock, as the rest of the app does', () => {
    expect(formatLocalTime('2019-06-14T18:22:05', 'en-US')).toBe(
      'Jun 14, 2019, 6:22:05 PM',
    );
  });

  it('says there is no time, and keeps what it cannot read', () => {
    expect(formatLocalTime('2024-12-25T09:00:00Z', 'en-GB')).toBe(
      '25 Dec 2024, 09:00:00',
    );
    expect(formatLocalTime(null)).toBe('No time');
    expect(formatLocalTime('soon')).toBe('soon');
  });
});

describe('formatOffset', () => {
  it('is the UTC offset a person reads', () => {
    expect(formatOffset(60)).toBe('UTC+01:00');
    expect(formatOffset(-330)).toBe('UTC-05:30');
    expect(formatOffset(0)).toBe('UTC+00:00');
    expect(formatOffset(null)).toBe('No time zone');
  });
});

describe('formatCoordinates', () => {
  it('is signed decimal degrees to four places', () => {
    expect(formatCoordinates(38.72234, -9.13933)).toBe('38.7223, -9.1393');
  });
});

describe('where a value came from', () => {
  it('names the file clock the time was read from', () => {
    expect(timeSource(capture(), [])).toBe('From the capture time in the file');
    expect(timeSource(capture({ time_source: 'exif_digitized' }), [])).toBe(
      'From the time the file was digitised',
    );
    expect(timeSource(capture({ time_source: 'gps_utc' }), [])).toBe(
      'From the time of the GPS fix',
    );
    expect(timeSource(capture({ time_source: 'none', taken_local: null }), [])).toBe(
      'The file has no time',
    );
  });

  it('says a time you set, from the served source or from an override on it', () => {
    expect(timeSource(capture({ time_source: 'user' as never }), [])).toBe('Set by you');
    expect(timeSource(capture(), [override('taken_local')])).toBe('Set by you');
    expect(timeSource(capture(), [override('offset_minutes')])).toBe('Set by you');
    expect(timeSource(capture(), [override('title')])).toBe(
      'From the capture time in the file',
    );
  });

  it('names where a position came from', () => {
    const here = capture({ has_location: true });
    expect(locationSource(here, null, [])).toBe('From the GPS position in the file');
    expect(locationSource(here, 'trk-1', [])).toBe('Placed from a GPX track');
    expect(locationSource(here, null, [override('location')])).toBe('Set by you');
    expect(locationSource(capture(), null, [])).toBe('The file has no position');
  });

  it('says whether a title or caption is yours', () => {
    expect(textSource('title', 'Lisbon', [override('title')])).toBe('Edited by you');
    expect(textSource('title', 'Lisbon', [])).toBe('From the file');
    expect(textSource('caption', null, [])).toBeNull();
  });
});

describe('parseCoordinates', () => {
  it('reads latitude and longitude as people paste them', () => {
    expect(parseCoordinates('38.7223, -9.1393')).toEqual({ lat: 38.7223, lon: -9.1393 });
    expect(parseCoordinates('38.7223 -9.1393')).toEqual({ lat: 38.7223, lon: -9.1393 });
    expect(parseCoordinates('  -33.8688,151.2093 ')).toEqual({
      lat: -33.8688,
      lon: 151.2093,
    });
  });

  it('refuses what is not a position on the Earth', () => {
    expect(parseCoordinates('')).toBeNull();
    expect(parseCoordinates('Lisbon')).toBeNull();
    expect(parseCoordinates('38.7')).toBeNull();
    expect(parseCoordinates('91, 10')).toBeNull();
    expect(parseCoordinates('10, 181')).toBeNull();
    expect(parseCoordinates('1, 2, 3')).toBeNull();
  });
});

describe('describeChange', () => {
  it('words a time change with the times as a person reads them', () => {
    expect(
      describeChange(
        {
          media_id: 'm',
          before: { taken_local: '2019-06-14T18:22:05' },
          after: { taken_local: '2019-06-14T19:22:05' },
        },
        'en-GB',
      ),
    ).toEqual([
      {
        label: 'Capture time',
        before: '14 Jun 2019, 18:22:05',
        after: '14 Jun 2019, 19:22:05',
      },
    ]);
  });

  it('words a time zone, a position, text and keywords', () => {
    const rows = describeChange({
      media_id: 'm',
      before: {
        offset_minutes: null,
        latitude: null,
        longitude: null,
        title: null,
        keywords: 'A',
      },
      after: {
        offset_minutes: 60,
        latitude: 38.7223,
        longitude: -9.1393,
        title: 'Lisbon',
        keywords: 'A, B',
      },
    });
    expect(rows).toEqual([
      { label: 'Time zone', before: 'No time zone', after: 'UTC+01:00' },
      { label: 'Position', before: 'No position', after: '38.7223, -9.1393' },
      { label: 'Title', before: 'No title', after: 'Lisbon' },
      { label: 'Keywords', before: 'A', after: 'A, B' },
    ]);
  });

  it('keeps a field it does not know, named in plain words', () => {
    expect(
      describeChange({
        media_id: 'm',
        before: { focal_length: 1 },
        after: { focal_length: 2 },
      }),
    ).toEqual([{ label: 'Focal length', before: '1', after: '2' }]);
  });
});

import { describe, expect, it } from 'vitest';
import type { CaptureWire, OverrideRow } from '$contracts/ts/libraryWire';
import {
  formatCoordinates,
  formatLocalTime,
  formatOffset,
  locationSource,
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
  ...over,
});
const override = (field: string): OverrideRow => ({ field, value: 1, op_id: 'op-1' });

describe('formatLocalTime', () => {
  it('writes the wall-clock time as it is, with no zone shift', () => {
    expect(formatLocalTime('2019-06-14T18:22:05', 'en-GB')).toBe('14 Jun 2019, 18:22:05');
    expect(formatLocalTime('2019-01-01T00:00:00', 'en-GB')).toBe('1 Jan 2019, 00:00:00');
  });

  it('says there is no time, and keeps what it cannot read', () => {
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

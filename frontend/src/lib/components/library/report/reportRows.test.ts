import { describe, expect, it } from 'vitest';
import type { CameraRow } from '$contracts/ts/libraryWire';
import { breakdown, cameraName, isEmptyReport } from './reportRows';

// the plain words the backend serves with the report (`time_source_labels`, `offset_labels`)
const SOURCE_LABELS = { exif_original: 'Camera clock', gps_utc: 'GPS time' };
const OFFSET_LABELS = { none: 'Not recorded' };

const row: CameraRow = {
  make: 'Fujifilm',
  model: 'X-T3',
  serial_suffix: '4821',
  photos: 1200,
  videos: 14,
  time_sources: {},
  offsets: {},
  first_taken: null,
  last_taken: null,
};

describe('cameraName', () => {
  it('joins make and model', () => {
    expect(cameraName(row)).toBe('Fujifilm X-T3');
  });
  it('does not repeat the make when the model starts with it', () => {
    expect(cameraName({ ...row, make: 'Canon', model: 'Canon EOS R5' })).toBe(
      'Canon EOS R5',
    );
  });
  it('names a file with no camera tags', () => {
    expect(cameraName({ ...row, make: null, model: null })).toBe('Unknown camera');
  });
});

describe('breakdown', () => {
  it('lists the biggest first, in plain words, with formatted counts', () => {
    const rows = breakdown({ gps_utc: 10, exif_original: 1190 }, SOURCE_LABELS);
    expect(rows).toEqual([
      { key: 'exif_original', label: 'Camera clock', count: '1,190' },
      { key: 'gps_utc', label: 'GPS time', count: '10' },
    ]);
  });
  it('names a missing offset and keeps an unknown key as served', () => {
    const rows = breakdown({ none: 100, '+01:00': 1100, mystery: 1 }, OFFSET_LABELS);
    expect(rows.map((r) => r.label)).toEqual(['+01:00', 'Not recorded', 'mystery']);
  });
  it('ignores a value that is not a number', () => {
    expect(breakdown({ a: 'x' as unknown as number }, {})).toEqual([]);
  });
});

describe('isEmptyReport', () => {
  const base = {
    cameras: [],
    undated: 0,
    unreadable: 0,
    with_location: 0,
    tracks: 0,
    parser: 'p',
    time_source_labels: {},
    offset_labels: {},
    computed_at: null,
    refreshing: false,
  };
  it('is empty only with no cameras and no counts', () => {
    expect(isEmptyReport(base)).toBe(true);
    expect(isEmptyReport({ ...base, undated: 1 })).toBe(false);
    expect(isEmptyReport({ ...base, cameras: [row] })).toBe(false);
  });
});

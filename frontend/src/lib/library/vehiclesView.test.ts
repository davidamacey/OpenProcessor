import { describe, expect, it } from 'vitest';
import {
  clearnessWord,
  dayEnd,
  dayStart,
  driveBounds,
  driveLines,
  driveSummary,
  readingWords,
  sightingHref,
  sortOptions,
  tabsOf,
  vehicleDetail,
  vehiclePath,
  type PlateWords,
} from './vehiclesView';

const words: PlateWords = {
  tier: (id) => ({ label: `tier:${id}`, help: '' }),
  agreement: (id) => ({ label: `agreement:${id}`, help: '' }),
  control: (id) => ({ label: `control:${id}`, help: '' }),
};
const pt = (lat: number, lon: number, seen_utc: string | null = null) => ({
  lat,
  lon,
  seen_utc,
  sighting_id: `p.c.${lat}`,
});

describe('the facts under a vehicle', () => {
  it('counts the photos and videos and says when the vehicle was last seen', () => {
    expect(
      vehicleDetail({ photo_count: 12, video_count: 2, last_seen: '2024-06-03' }),
    ).toBe('12 photos, 2 videos · last seen Jun 3, 2024');
  });

  it('leaves out a kind with none and a date nobody has', () => {
    expect(vehicleDetail({ photo_count: 1, video_count: 0, last_seen: null })).toBe(
      '1 photo',
    );
    expect(vehicleDetail({ photo_count: 0, video_count: 1, last_seen: null })).toBe(
      '1 video',
    );
  });
});

describe('the address of a vehicle', () => {
  it('encodes the id into the path', () => {
    expect(vehiclePath('a/b c')).toBe('/library/vehicles/a%2Fb%20c');
  });

  it('opens a video sighting at its second and keeps the viewer among this plate', () => {
    const video = sightingHref({ open: { image_id: 'v1', t: 42 } }, 'AB-123-CD');
    expect(video).toContain('/library/photo/v1');
    expect(new URL(video, 'http://x').searchParams.get('t')).toBe('42');
    expect(new URL(video, 'http://x').searchParams.get('plate_text')).toBe('AB-123-CD');
    const photo = sightingHref({ open: { image_id: 'i1', t: null } }, 'AB-123-CD');
    expect(new URL(photo, 'http://x').searchParams.has('t')).toBe(false);
  });
});

describe('the sorts a list serves', () => {
  it('offers exactly the served sorts, in the served order, in plain words', () => {
    expect(sortOptions(['plate'])).toEqual([{ value: 'plate', label: 'Plate' }]);
    expect(sortOptions(['plate', 'closest', 'count']).map((o) => o.label)).toEqual([
      'Plate',
      'Closest match',
      'Most sightings',
    ]);
  });

  it('shows a sort this build does not know by its humanised id', () => {
    expect(sortOptions(['plate', 'most_recent'])[1]!.label).toBe('Most recent');
  });
});

describe('how sure a reading is', () => {
  it('takes the served words for each clearness', () => {
    expect(clearnessWord('typed', words).label).toBe('control:corrected');
    expect(clearnessWord('both_readers', words).label).toBe('agreement:agree');
    expect(clearnessWord('confident', words).label).toBe('tier:confident');
    expect(clearnessWord('partial', words).label).toBe('tier:partial');
  });

  it('puts a correction first, then a disagreement, then the tier', () => {
    expect(
      readingWords({ source: 'person', agreement: 'agree', tier: 'confident' }, words),
    ).toBe('control:corrected');
    expect(
      readingWords({ source: 'reader', agreement: 'disagree', tier: 'partial' }, words),
    ).toBe('agreement:disagree');
    expect(
      readingWords({ source: 'reader', agreement: 'agree', tier: 'partial' }, words),
    ).toBe('tier:partial');
    expect(
      readingWords({ source: 'reader', agreement: 'single', tier: null }, words),
    ).toBe('');
  });
});

describe('the days that narrow the sightings', () => {
  it('turns a day into the UTC times it spans, and no day into none', () => {
    expect(dayStart('2024-03-01')).toBe('2024-03-01T00:00:00Z');
    expect(dayEnd('2024-03-01')).toBe('2024-03-01T23:59:59Z');
    expect(dayStart('')).toBeNull();
    expect(dayEnd('')).toBeNull();
  });
});

describe('the tabs of a vehicle', () => {
  it('switches the map and the nearby tabs off for a vehicle with no position', () => {
    const { items } = tabsOf({ has_places: false }, null);
    expect(items.filter((t) => t.disabled).map((t) => t.id)).toEqual(['map', 'nearby']);
  });

  it('shows the asked tab, and the sightings for an unknown or switched-off one', () => {
    expect(tabsOf({ has_places: true }, 'map').active).toBe('map');
    expect(tabsOf({ has_places: false }, 'map').active).toBe('sightings');
    expect(tabsOf({ has_places: true }, 'colour').active).toBe('sightings');
    expect(tabsOf({ has_places: true }, null).active).toBe('sightings');
  });
});

describe('the drives on the map', () => {
  const drives = [
    [pt(38.7, -9.2, '2024-03-02T08:00:00'), pt(38.8, -9.1, '2024-03-02T08:10:00')],
    [pt(41, -8, '2024-03-09T10:00:00')],
  ];

  it('draws a line for a drive of two places and none for a single place', () => {
    const lines = driveLines(drives);
    expect(lines.features).toHaveLength(1);
    expect(lines.features[0]!.geometry.coordinates).toEqual([
      [-9.2, 38.7],
      [-9.1, 38.8],
    ]);
  });

  it('holds every place in the box, and a lone place in a small area', () => {
    expect(driveBounds(drives)).toEqual([-9.2, 38.7, -8, 41]);
    const [w, s, e, n] = driveBounds([[pt(38.7, -9.2)]]);
    expect(e).toBeGreaterThan(w);
    expect(n).toBeGreaterThan(s);
  });

  it('says what the map shows in words', () => {
    expect(driveSummary(drives)).toBe(
      '2 drives, 3 places, from Mar 2, 2024 to Mar 9, 2024',
    );
    expect(driveSummary([[pt(1, 2)]])).toBe('1 drive, 1 place');
  });
});

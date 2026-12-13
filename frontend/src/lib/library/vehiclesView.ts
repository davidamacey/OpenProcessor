/**
 * What the Vehicles screens derive from served rows: the line of facts under a vehicle's cover,
 * the address of its page and of a sighting, the sorts a list serves, the words of how sure a
 * reading is, the tabs of a vehicle and the drives drawn on its map. The text, counts, dates and
 * positions are served; nothing here reads a plate.
 */
import type {
  MapPoint,
  PlateTextReading,
  PlateTextWord,
  Vehicle,
  VehicleSighting,
} from '$contracts/ts/libraryWire';
import type { SightingOrder, VehicleSort } from '$lib/api_libraryVehicles';
import { formatDay } from '$lib/format/date';
import { pluralTotal } from '$lib/format/count';
import { humanizeId } from '$lib/humanizeId';
import type { LibraryPath } from '$lib/library/libraryUrl';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { photoHref } from '$lib/library/viewerContext';

/** The words of plate text the screens take from the server (`plateTextWords`). */
export interface PlateWords {
  tier(id: string): PlateTextWord;
  agreement(id: string): PlateTextWord;
  control(id: string): PlateTextWord;
}

/** "12 photos, 2 videos · last seen Jun 3, 2024"; the date is left out for a vehicle no dated
 *  photo or video shows, and a kind with none is left out. */
export function vehicleDetail(
  v: Pick<Vehicle, 'photo_count' | 'video_count' | 'last_seen'>,
): string {
  const kinds = [
    v.photo_count > 0 ? pluralTotal(v.photo_count, false, 'photo') : null,
    v.video_count > 0 ? pluralTotal(v.video_count, false, 'video') : null,
  ].filter((k) => k !== null);
  const counts = kinds.join(', ');
  return v.last_seen ? `${counts} · last seen ${formatDay(v.last_seen)}` : counts;
}

/** The path of one vehicle's page, from the project root. */
export function vehiclePath(vehicleId: string): LibraryPath {
  return `/library/vehicles/${encodeURIComponent(vehicleId)}`;
}

const SORT_LABELS: Readonly<Record<VehicleSort, string>> = {
  plate: 'Plate',
  count: 'Most sightings',
  last_seen: 'Last seen',
  first_seen: 'First seen',
  confidence: 'Clearest reading',
  closest: 'Closest match',
};

/** The options of a sort control: the sorts the list serves, in the order it serves them. */
export function sortOptions(
  served: readonly string[],
): { value: string; label: string }[] {
  return served.map((value) => ({
    value,
    label: (SORT_LABELS as Readonly<Record<string, string>>)[value] ?? humanizeId(value),
  }));
}

/** The words of how sure the best reading of a vehicle is (`Vehicle.clearness`): the server's
 *  words for who corrected it, whether both readers agree, and the tier. */
export function clearnessWord(clearness: string, words: PlateWords): PlateTextWord {
  if (clearness === 'typed') return words.control('corrected');
  if (clearness === 'both_readers') return words.agreement('agree');
  return words.tier(clearness);
}

/** The words under a sighting's plate: that a person corrected it, that the readers disagree,
 *  else how sure the reading is; empty when the reading has no tier. */
export function readingWords(
  reading: Pick<PlateTextReading, 'source' | 'agreement' | 'tier'>,
  words: PlateWords,
): string {
  if (reading.source === 'person') return words.control('corrected').label;
  if (reading.agreement === 'disagree') return words.agreement('disagree').label;
  return reading.tier ? words.tier(reading.tier).label : '';
}

/** The app path a sighting opens: its photo in the viewer, whose list is this plate's (so the
 *  arrows stay among its sightings and the plate boxes open with each), or its video at the
 *  second the vehicle came into view. */
export function sightingHref(s: Pick<VehicleSighting, 'open'>, plate: string): string {
  return photoHref(
    s.open.image_id,
    {
      context: 'timeline',
      filter: { ...NO_FILTER, plate_text: plate, plate_text_match: 'exact' },
    },
    undefined,
    s.open.t,
  );
}

export const SIGHTING_ORDERS: readonly { value: SightingOrder; label: string }[] = [
  { value: 'newest', label: 'Newest first' },
  { value: 'oldest', label: 'Oldest first' },
];

/** The UTC time a day picked in a date box starts at, for the sightings' `from`; null for no day. */
export function dayStart(day: string): string | null {
  return day === '' ? null : `${day}T00:00:00Z`;
}

/** The UTC time a day picked in a date box ends at, for the sightings' `to`; null for no day. */
export function dayEnd(day: string): string | null {
  return day === '' ? null : `${day}T23:59:59Z`;
}

/** How far apart two plates of one video may be to count as together (the wire limit is 600 s). */
export const TOGETHER_WINDOWS: readonly { value: number; label: string }[] = [
  { value: 15, label: '15 seconds' },
  { value: 60, label: '1 minute' },
  { value: 300, label: '5 minutes' },
  { value: 600, label: '10 minutes' },
];

/** How close to a place of the vehicle another plate counts as nearby (the wire limit is 2,000 m). */
export const NEARBY_RADII: readonly { value: number; label: string }[] = [
  { value: 50, label: '50 m' },
  { value: 100, label: '100 m' },
  { value: 500, label: '500 m' },
  { value: 2000, label: '2 km' },
];

export type VehicleTab = 'sightings' | 'map' | 'together' | 'nearby';
interface TabEntry {
  id: VehicleTab;
  label: string;
  disabled: boolean;
}

/** The tabs of a vehicle's page, and the one to show for the address's `tab`: the map and the
 *  nearby plates need a position, so they are off for a vehicle none of whose sightings has one,
 *  and a tab that is off or unknown shows the sightings. */
export function tabsOf(
  vehicle: Pick<Vehicle, 'has_places'> | null,
  requested: string | null,
): { items: TabEntry[]; active: VehicleTab } {
  const places = vehicle?.has_places ?? false;
  const items: TabEntry[] = [
    { id: 'sightings', label: 'Sightings', disabled: false },
    { id: 'map', label: 'Map', disabled: !places },
    { id: 'together', label: 'Seen together', disabled: false },
    { id: 'nearby', label: 'Nearby', disabled: !places },
  ];
  const active = items.find((t) => t.id === requested && !t.disabled)?.id ?? 'sightings';
  return { items, active };
}

// The map: the served drives as GeoJSON (RFC 7946, [longitude, latitude]).
interface DriveLines {
  type: 'FeatureCollection';
  features: {
    type: 'Feature';
    properties: Record<string, never>;
    geometry: { type: 'LineString'; coordinates: number[][] };
  }[];
}
interface DrivePoints {
  type: 'FeatureCollection';
  features: {
    type: 'Feature';
    properties: { sighting_id: string };
    geometry: { type: 'Point'; coordinates: number[] };
  }[];
}

/** Each drive of two or more places as a line; a drive of one place has none. */
export function driveLines(segments: readonly (readonly MapPoint[])[]): DriveLines {
  return {
    type: 'FeatureCollection',
    features: segments
      .filter((s) => s.length >= 2)
      .map((s) => ({
        type: 'Feature',
        properties: {},
        geometry: { type: 'LineString', coordinates: s.map((p) => [p.lon, p.lat]) },
      })),
  };
}

/** Every served place as a point. */
export function drivePoints(segments: readonly (readonly MapPoint[])[]): DrivePoints {
  return {
    type: 'FeatureCollection',
    features: segments.flat().map((p) => ({
      type: 'Feature',
      properties: { sighting_id: p.sighting_id },
      geometry: { type: 'Point', coordinates: [p.lon, p.lat] },
    })),
  };
}

/** The box that holds every place: west, south, east, north. A single place gets a small
 *  box around it so the map has an area to show. */
export function driveBounds(
  segments: readonly (readonly MapPoint[])[],
): [number, number, number, number] {
  const points = segments.flat();
  const lons = points.map((p) => p.lon);
  const lats = points.map((p) => p.lat);
  const [west, east] = [Math.min(...lons), Math.max(...lons)];
  const [south, north] = [Math.min(...lats), Math.max(...lats)];
  const pad = west === east && south === north ? 0.005 : 0;
  return [west - pad, south - pad, east + pad, north + pad];
}

/** "3 drives, 12 places, from Mar 2, 2024 to Mar 9, 2024": what the map shows, for the person
 *  who does not see it. A drive is a run of places less than 30 minutes apart (the server's
 *  rule); the days are the served UTC days. */
export function driveSummary(segments: readonly (readonly MapPoint[])[]): string {
  const places = segments.flat();
  const counts = `${pluralTotal(segments.length, false, 'drive')}, ${pluralTotal(places.length, false, 'place')}`;
  const days = places
    .map((p) => p.seen_utc?.slice(0, 10) ?? null)
    .filter((d): d is string => d !== null)
    .sort();
  if (days.length === 0) return counts;
  const [first, last] = [days[0]!, days[days.length - 1]!];
  return first === last
    ? `${counts}, on ${formatDay(first)}`
    : `${counts}, from ${formatDay(first)} to ${formatDay(last)}`;
}

/**
 * How the viewer words one photo's metadata: the wall-clock time, the UTC offset, a position,
 * and where each value came from. The server serves the values and the closed set of source
 * names (`CaptureWire.time_source`, the override rows); these map the names to a sentence a
 * person reads.
 */
import type { CaptureWire, OpSample, OverrideRow } from '$contracts/ts/libraryWire';

/** `2019-06-14T18:22:05` (no zone) as "14 Jun 2019, 18:22:05" in the person's locale. The
 *  string is wall-clock time, so it is formatted as UTC to stay exactly as written. A string
 *  that carries its own zone (`...Z`, a served UTC instant) is the instant, shown in UTC. */
export function formatLocalTime(iso: string | null, locale?: string): string {
  if (!iso) return 'No time';
  const d = new Date(/(?:Z|[+-]\d{2}:?\d{2})$/.test(iso) ? iso : `${iso}Z`);
  if (Number.isNaN(d.getTime())) return iso;
  return new Intl.DateTimeFormat(locale, {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hourCycle: 'h23',
    timeZone: 'UTC',
  }).format(d);
}

/** 60 as "UTC+01:00". */
export function formatOffset(minutes: number | null): string {
  if (minutes === null) return 'No time zone';
  const sign = minutes < 0 ? '-' : '+';
  const abs = Math.abs(minutes);
  const hh = String(Math.floor(abs / 60)).padStart(2, '0');
  const mm = String(abs % 60).padStart(2, '0');
  return `UTC${sign}${hh}:${mm}`;
}

export function formatCoordinates(latitude: number, longitude: number): string {
  return `${latitude.toFixed(4)}, ${longitude.toFixed(4)}`;
}

const TIME_SOURCES: Record<string, string> = {
  exif_original: 'From the capture time in the file',
  exif_digitized: 'From the time the file was digitised',
  gps_utc: 'From the time of the GPS fix',
  none: 'The file has no time',
};

/** An override row is on a field when its name starts with one of `fields`. */
function overridden(overrides: readonly OverrideRow[], ...fields: string[]): boolean {
  return overrides.some((o) => fields.some((f) => o.field.startsWith(f)));
}

/** Where the time came from: the file's clock, or you. */
export function timeSource(
  capture: CaptureWire,
  overrides: readonly OverrideRow[],
): string {
  if (
    (capture.time_source as string) === 'user' ||
    overridden(overrides, 'taken', 'offset')
  ) {
    return 'Set by you';
  }
  return TIME_SOURCES[capture.time_source] ?? TIME_SOURCES.none!;
}

/** Where the position came from: your edit, a GPX track, or the GPS fix in the file. */
export function locationSource(
  capture: CaptureWire,
  trackId: string | null,
  overrides: readonly OverrideRow[],
): string {
  if (overridden(overrides, 'location', 'lat', 'lon')) return 'Set by you';
  if (trackId) return 'Placed from a GPX track';
  return capture.has_location || capture.location
    ? 'From the GPS position in the file'
    : 'The file has no position';
}

/** Whether a title or caption is yours or the file's; null when there is none. */
export function textSource(
  field: 'title' | 'caption',
  value: string | null,
  overrides: readonly OverrideRow[],
): string | null {
  if (value === null || value === '') return null;
  return overridden(overrides, field) ? 'Edited by you' : 'From the file';
}

/** Latitude and longitude as people paste them ("38.7223, -9.1393", or separated by a space);
 *  null when it is not a position on the Earth. */
export function parseCoordinates(text: string): { lat: number; lon: number } | null {
  const parts = text
    .trim()
    .split(/[\s,;]+/)
    .filter(Boolean);
  if (parts.length !== 2) return null;
  const [lat, lon] = parts.map(Number) as [number, number];
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return { lat, lon };
}

export interface ChangeRow {
  label: string;
  before: string;
  after: string;
}

const FIELD_LABELS: Record<string, string> = {
  taken_local: 'Capture time',
  offset_minutes: 'Time zone',
  title: 'Title',
  caption: 'Caption',
  keywords: 'Keywords',
  altitude_m: 'Altitude',
};
const POSITION_KEYS = new Set(['latitude', 'longitude', 'lat', 'lon']);
const EMPTY: Record<string, string> = {
  title: 'No title',
  caption: 'No caption',
  keywords: 'No keywords',
  altitude_m: 'No altitude',
};

function show(key: string, value: unknown, locale?: string): string {
  if (key === 'taken_local')
    return formatLocalTime(value === null ? null : String(value), locale);
  if (key === 'offset_minutes')
    return formatOffset(typeof value === 'number' ? value : null);
  if (value === null || value === '') return EMPTY[key] ?? 'None';
  if (key === 'altitude_m') return `${value} m`;
  return String(value);
}

function plainWords(key: string): string {
  const words = key.replaceAll('_', ' ');
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function position(side: OpSample['before']): string {
  const lat = side.latitude ?? side.lat;
  const lon = side.longitude ?? side.lon;
  return typeof lat === 'number' && typeof lon === 'number'
    ? formatCoordinates(lat, lon)
    : 'No position';
}

/** One sample of a dry run as rows a person reads: what a field was and what it becomes. */
export function describeChange(sample: OpSample, locale?: string): ChangeRow[] {
  const keys = [
    ...new Set([...Object.keys(sample.before), ...Object.keys(sample.after)]),
  ];
  const rows: ChangeRow[] = [];
  let positionDone = false;
  for (const key of keys) {
    if (POSITION_KEYS.has(key)) {
      if (positionDone) continue;
      positionDone = true;
      rows.push({
        label: 'Position',
        before: position(sample.before),
        after: position(sample.after),
      });
      continue;
    }
    rows.push({
      label: FIELD_LABELS[key] ?? plainWords(key),
      before: show(key, sample.before[key] ?? null, locale),
      after: show(key, sample.after[key] ?? null, locale),
    });
  }
  return rows;
}

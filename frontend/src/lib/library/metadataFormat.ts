/**
 * How the viewer words one photo's metadata: the wall-clock time, the UTC offset, a position,
 * and where each value came from. The server serves the values and the closed set of source
 * names (`CaptureWire.time_source`, the override rows); these map the names to a sentence a
 * person reads.
 */
import type { CaptureWire, OverrideRow } from '$contracts/ts/libraryWire';

/** `2019-06-14T18:22:05` (no zone) as "14 Jun 2019, 18:22:05" in the person's locale. The
 *  string is wall-clock time, so it is formatted as UTC to stay exactly as written. */
export function formatLocalTime(iso: string | null, locale?: string): string {
  if (!iso) return 'No time';
  const d = new Date(`${iso}Z`);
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

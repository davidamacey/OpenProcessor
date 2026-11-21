/**
 * What the metadata report prints for a camera row: its name and the two breakdowns (where the
 * time came from, which UTC offset was found). The counts are the server's; this only gives the
 * served keys their plain words and keeps an unknown key as it came.
 */
import type { CameraRow, MetadataReport } from '$contracts/ts/libraryWire';
import { formatCount } from '$lib/format/count';

/** `time_sources` keys (`TimeSource` of the capture reader), in words. */
export const SOURCE_LABELS: Record<string, string> = {
  exif_original: 'Camera clock',
  exif_digitized: 'Scan or import time',
  gps_utc: 'GPS time',
  user: 'Set by you',
  none: 'No time found',
};

/** `offsets` keys: a UTC offset such as `+01:00` stands for itself. */
export const OFFSET_LABELS: Record<string, string> = { none: 'Not recorded' };

export interface BreakdownLine {
  key: string;
  label: string;
  count: string;
}

export function cameraName(row: CameraRow): string {
  const make = row.make?.trim() ?? '';
  const model = row.model?.trim() ?? '';
  if (!make && !model) return 'Unknown camera';
  if (!make) return model;
  if (!model) return make;
  return model.toLowerCase().startsWith(make.toLowerCase()) ? model : `${make} ${model}`;
}

/** The biggest group first; a key with no label shows as served. */
export function breakdown(
  counts: Record<string, unknown>,
  labels: Record<string, string>,
): BreakdownLine[] {
  return Object.entries(counts)
    .filter((e): e is [string, number] => typeof e[1] === 'number')
    .sort((a, b) => b[1] - a[1])
    .map(([key, n]) => ({ key, label: labels[key] ?? key, count: formatCount(n) }));
}

export function isEmptyReport(r: MetadataReport): boolean {
  return (
    r.cameras.length === 0 &&
    r.undated === 0 &&
    r.unreadable === 0 &&
    r.with_location === 0 &&
    r.tracks === 0
  );
}

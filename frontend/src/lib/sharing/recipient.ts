/**
 * Pure helpers of the recipient's screens (shared albums, partner libraries): grouping what the
 * server served, the one-step reorder the server's `SharedOrder` takes, and the short labels a
 * photo without served alt text gets. Nothing here decides what a person may do; that is only
 * ever read from the served `can_*` flags.
 */
import type { AddedBy } from '$contracts/ts/libraryWire';
import { formatDay } from '$lib/format/date';

/** Albums grouped by who shares them, in the order they are first served. */
export function groupByOwner<A extends { owner_name: string }>(
  albums: readonly A[],
): { owner: string; albums: A[] }[] {
  const groups: { owner: string; albums: A[] }[] = [];
  for (const album of albums) {
    const group = groups.find((g) => g.owner === album.owner_name);
    if (group) group.albums.push(album);
    else groups.push({ owner: album.owner_name, albums: [album] });
  }
  return groups;
}

/** `YYYY-MM` of a served local time, or null for a photo without one. */
function monthOf(taken: string | null): string | null {
  return taken && /^\d{4}-\d{2}/.test(taken) ? taken.slice(0, 7) : null;
}

/** One group per month, months in the order they first appear in the served photos and each
 *  group in the served order; undated photos make the last group. */
export function groupByMonth<P extends { taken: string | null }>(
  photos: readonly P[],
): { key: string | null; photos: P[] }[] {
  const months = new Map<string, P[]>();
  const undated: P[] = [];
  for (const photo of photos) {
    const key = monthOf(photo.taken);
    if (key === null) undated.push(photo);
    else months.set(key, [...(months.get(key) ?? []), photo]);
  }
  const groups = [...months].map(([key, group]) => ({ key, photos: group }));
  return undated.length ? [...groups, { key: null, photos: undated }] : groups;
}

/** The month a `YYYY-MM` key names, in the person's locale ("June 2019"). */
export function monthTitle(key: string, locale?: string): string {
  const [year, month] = key.split('-').map(Number) as [number, number];
  return new Intl.DateTimeFormat(locale, {
    month: 'long',
    year: 'numeric',
    timeZone: 'UTC',
  }).format(new Date(Date.UTC(year, month - 1, 1)));
}

/** The `SharedOrder` fields that move the photo at `index` one place earlier (-1) or later (1);
 *  null when it is already at that end. `after_image_id` null puts it first. */
export function moveStep(
  ids: readonly string[],
  index: number,
  step: -1 | 1,
): { image_ids: string[]; after_image_id: string | null } | null {
  const id = ids[index];
  if (id === undefined) return null;
  if (step === -1) {
    if (index === 0) return null;
    return { image_ids: [id], after_image_id: ids[index - 2] ?? null };
  }
  const next = ids[index + 1];
  return next === undefined ? null : { image_ids: [id], after_image_id: next };
}

/** The accessible name of a tile: the served photos carry no alt text, so it says the day taken
 *  and who added it. */
export function photoLabel(photo: {
  taken: string | null;
  added_by: AddedBy | null;
  media_kind: string;
}): string {
  const day = photo.taken ? formatDay(photo.taken) : null;
  const noun = photo.media_kind === 'video' ? 'Video' : 'Photo';
  const base = day && day !== '—' ? `${noun} of ${day}` : noun;
  return photo.added_by ? `${base}, added by ${photo.added_by.name}` : base;
}

/** A served lower-case word (a role) as a label. */
export function sentenceCase(word: string): string {
  return word.charAt(0).toUpperCase() + word.slice(1);
}

/**
 * What a list of search results is called: "photos" when every tile is a photo, "videos" when every
 * tile is a video, "items" for a mix. The kind of each tile is the served `media_kind`; the words
 * follow what is loaded, so a video library's search never says "photos".
 */
export type ResultKind = 'photo' | 'video' | 'item';

export function resultKind(tiles: readonly { media_kind: string }[]): ResultKind {
  if (tiles.length === 0) return 'photo';
  const videos = tiles.filter((t) => t.media_kind === 'video').length;
  if (videos === 0) return 'photo';
  return videos === tiles.length ? 'video' : 'item';
}

/** `65 videos`, `1 photo`; `count` is the shown total text, `one` whether it is exactly one. */
export function resultCount(kind: ResultKind, count: string, one: boolean): string {
  return `${count} ${one ? kind : `${kind}s`}`;
}

/** What "Showing … for beach" lists: "photos", "videos" or "photos and videos". */
export function showingWords(kind: ResultKind): string {
  return kind === 'item' ? 'photos and videos' : `${kind}s`;
}

/** The plural of the infinite footer ("42 of 1,000 photos"). */
export function resultPlural(kind: ResultKind): string {
  return `${kind}s`;
}

/**
 * The two edits the editor makes to a slideshow timeline: the order of its photos and the track
 * under it. A shot's time slot (start, length, transition, chapter title) stays where the server
 * put it, because cuts were placed on the music's beats; the photo, its framing and its caption
 * move between slots. A frame that held two or three photos side by side is not kept: its cells
 * were cropped for the photos that stood there, so every photo is shown alone after a move. The
 * server answers a save with the timeline it keeps.
 */
import type { TimelineDocument, TimelineMusic } from '$contracts/ts/libraryWire';

/** The mix a track gets when the timeline had none before: the served shape of the first
 *  example of `TimelineMusic`, no more. */
export const FIRST_TRACK_MIX = {
  start_s: 0,
  gain_db: -3,
  fade_in_s: 1,
  fade_out_s: 2.5,
} as const;

/** The photo at `from` goes to position `to`; the photos between shift by one, and every slot
 *  keeps its own time. */
export function moveShot(
  doc: TimelineDocument,
  from: number,
  to: number,
): TimelineDocument {
  if (
    from === to ||
    from < 0 ||
    to < 0 ||
    from >= doc.items.length ||
    to >= doc.items.length
  ) {
    return doc;
  }
  const content = doc.items.map((s) => ({
    image_id: s.image_id,
    motion: s.motion,
    caption: s.caption,
  }));
  const [moved] = content.splice(from, 1);
  content.splice(to, 0, moved!);
  return {
    ...doc,
    items: doc.items.map((slot, i) => ({ ...slot, ...content[i]!, split: null })),
  };
}

/** The same timeline under another track (or none); a track already chosen keeps its mix. */
export function withTrack(
  doc: TimelineDocument,
  trackId: string | null,
): TimelineDocument {
  if (trackId === null) return { ...doc, music: null };
  const music: TimelineMusic = doc.music
    ? { ...doc.music, track_id: trackId }
    : { track_id: trackId, ...FIRST_TRACK_MIX };
  return { ...doc, music };
}

/** The order of photos in a timeline, to compare two of them. */
export function orderOf(doc: TimelineDocument): string[] {
  return doc.items.map((s) => s.image_id);
}

/**
 * Which video span a slideshow shot plays at a moment, read from the served timeline. The shot's
 * start and length are the server's (a clip shot lasts exactly its span); the only arithmetic is
 * where in the video the playhead is.
 */
import type { TimelineDocument } from '$contracts/ts/libraryWire';
import type { ClipSource } from './clipSources';

/** What the player drives on the stage: a `<video>`, or an HLS element that offers the same. */
export type ClipElement = Pick<
  HTMLVideoElement,
  'play' | 'pause' | 'currentTime' | 'muted'
>;

/** The way that failed for a video: the stream (the file is next) or the file (the still shows). */
export type ClipFailure = 'hls' | 'file';

export interface ClipTarget {
  url: string;
  media: 'video' | 'hls';
}

/** Where a clip plays from: the prepared stream, then the plain file after a failed stream, then
 *  nothing (the shot shows its still). */
export function clipTarget(
  source: ClipSource | undefined,
  failed: ClipFailure | undefined,
): ClipTarget | null {
  if (!source) return null;
  if (source.hls && failed === undefined) return { url: source.hls, media: 'hls' };
  if (source.file && failed !== 'file') return { url: source.file, media: 'video' };
  return null;
}

export interface ClipMoment {
  /** Position of the shot in `timeline.items`. */
  index: number;
  /** The video's `image_id`. */
  imageId: string;
  /** Its own sound plays and the music is ducked under it. */
  withSound: boolean;
  /** Seconds into the video file at this moment. */
  mediaTime: number;
}

/** The clip shot on screen at `time`, or null when the shot there is a photo (or none is). A shot
 *  ends where its length ends: the next moment belongs to the next shot or the end card. */
export function clipAt(doc: TimelineDocument, time: number): ClipMoment | null {
  for (let i = doc.items.length - 1; i >= 0; i--) {
    const shot = doc.items[i]!;
    if (shot.start_s > time) continue;
    if (!shot.clip || time >= shot.start_s + shot.duration_s) return null;
    const span = shot.clip.end_s - shot.clip.start_s;
    return {
      index: i,
      imageId: shot.clip.image_id,
      withSound: shot.clip.with_sound,
      mediaTime: shot.clip.start_s + Math.min(time - shot.start_s, span),
    };
  }
  return null;
}

/** The videos the timeline's clip shots play, each once. */
export function clipVideoIds(doc: TimelineDocument): string[] {
  return [...new Set(doc.items.flatMap((s) => (s.clip ? [s.clip.image_id] : [])))];
}

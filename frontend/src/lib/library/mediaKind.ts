/**
 * What an opened item is. The photo viewer opens a photo and a video by the same address; the
 * served `PhotoDetail.media_kind` tells which, and every sentence that names the item uses
 * `mediaNoun`, so a video is never called a photo.
 */
import type { PhotoDetail } from '$contracts/ts/libraryWire';

export type MediaNoun = 'photo' | 'video';

export function isVideoDetail(detail: Pick<PhotoDetail, 'media_kind'>): boolean {
  return detail.media_kind === 'video';
}

/** The word for the opened item in a sentence: "video" or "photo". */
export function mediaNoun(detail: Pick<PhotoDetail, 'media_kind'>): MediaNoun {
  return isVideoDetail(detail) ? 'video' : 'photo';
}

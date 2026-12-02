/**
 * What an opened item is. The photo viewer opens a photo and a video by the same address; the
 * detail tells which. `PhotoDetail.media_kind` is assumed from the chapter 14 interface (lane
 * L-VI1a: "tiles and details carry the media kind"); the generated contract does not name it until
 * that lane has merged, so this one function is the only place that reads it.
 */
import type { PhotoDetail } from '$contracts/ts/libraryWire';

export function isVideoDetail(detail: PhotoDetail): boolean {
  return (detail as PhotoDetail & { media_kind?: string }).media_kind === 'video';
}

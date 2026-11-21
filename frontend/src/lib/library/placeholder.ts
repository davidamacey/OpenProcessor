/**
 * A photo's placeholder before its thumbnail arrives: the served ThumbHash (base64) drawn as a
 * small blurred picture, `thumbHashToDataURL` of https://github.com/evanw/thumbhash (MIT).
 */
import { thumbHashToDataURL } from 'thumbhash';

/** A `data:` URL of the placeholder; null without a hash or for a hash that does not decode. */
export function placeholderUrl(thumbhash: string | null): string | null {
  if (!thumbhash) return null;
  try {
    const bytes = Uint8Array.from(atob(thumbhash), (c) => c.charCodeAt(0));
    return thumbHashToDataURL(bytes);
  } catch {
    // A malformed hash only loses the blur; the thumbnail still loads.
    return null;
  }
}

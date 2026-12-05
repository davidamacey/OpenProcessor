/**
 * The picture a grid tile asks for, sized to the tile. The engine stores three renditions of every
 * photo (360, 720 and 1600 px on the long side). A tile offers all three in `srcset` with their
 * real widths and says in `sizes` how wide it is drawn, so the browser fetches the smallest one
 * that is sharp at the screen's pixel density and never a bigger one
 * (https://developer.mozilla.org/en-US/docs/Web/HTML/Guides/Responsive_images,
 * https://web.dev/learn/design/responsive-images). A tile never asks for the original.
 *
 * The URL is never built here: the one the server serves carries the content key `c`, and only the
 * documented `size` parameter of the thumbnail route is added to it (`sizedPictureUrl`).
 */
import { resolveApiUrl } from '$lib/api';
import { sizedPictureUrl } from '$lib/api_images';

/** The long sides of the stored thumbnails, smallest first (`RENDITIONS`, `src/domain/derived_keys.py`). */
export const RENDITION_SIDES = [360, 720, 1600] as const;

/** A whole-frame photo thumbnail; a face, a crop or a share picture has no such renditions. */
const PHOTO_THUMBNAIL = /\/images\/[^/?]+\/thumbnail(\?|$)/;

export interface PictureSet {
  /** The smallest rendition: what a browser without `srcset` support loads. */
  src: string;
  srcset?: string;
  sizes?: string;
}

/**
 * The attributes of a tile's `<img>`. `aspect` is the photo's width over its height (the width of
 * a rendition is its long side times `min(1, aspect)`), `cssWidth` the width the tile draws it at.
 * An address that is not a photo thumbnail comes back as a plain `src`.
 */
export function pictureSet(served: string, aspect: number, cssWidth: number): PictureSet {
  const src = resolveApiUrl(served);
  if (!PHOTO_THUMBNAIL.test(served)) return { src };
  const narrow = aspect > 0 && Number.isFinite(aspect) ? Math.min(1, aspect) : 1;
  const [first, ...larger] = RENDITION_SIDES;
  const entries = [
    `${src} ${Math.round(first * narrow)}w`,
    ...larger.map(
      (side) =>
        `${sizedPictureUrl(served, { size: side })} ${Math.round(side * narrow)}w`,
    ),
  ];
  return {
    src,
    srcset: entries.join(', '),
    sizes: `${Math.max(1, Math.round(cssWidth))}px`,
  };
}

/**
 * Loads pictures into the browser's cache before they are asked for, at low priority so the
 * photo on screen is never made to wait for them. A later `<img>` of the same url is answered
 * from the cache (the preview routes are `immutable`).
 * https://web.dev/articles/preload-responsive-images#preload_images
 */
export function preloadPictures(urls: readonly string[]): void {
  for (const url of urls) {
    const img = new Image();
    img.decoding = 'async';
    img.setAttribute('fetchpriority', 'low');
    img.src = url;
  }
}

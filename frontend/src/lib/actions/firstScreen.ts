/**
 * An attachment for a grid thumbnail: one that is on the first screen when it is added is
 * fetched at once and with high priority, the rest stay lazy. Lazy loading holds a request back
 * until the layout says the image is near the viewport, which delays the pictures a person looks
 * at first; web.dev says not to lazy-load an image that is in the viewport at load, and to give
 * the one that matters `fetchpriority="high"`.
 * https://web.dev/articles/browser-level-image-lazy-loading
 * https://web.dev/articles/fetch-priority
 */
export function firstScreen(img: HTMLImageElement): void {
  const { top, bottom } = img.getBoundingClientRect();
  if (bottom <= 0 || top >= window.innerHeight) return;
  img.setAttribute('loading', 'eager');
  img.setAttribute('fetchpriority', 'high');
}

/**
 * Letting go of a media element. Removing an element from the page does not stop it everywhere
 * (the HTML standard pauses a removed element, but only at the next stable state, and a pending
 * `play()` or a buffered stream can outlive it), and a paused element still holds its decoder
 * and its connection. The documented way to release one is to pause it, remove its `src`
 * attribute and call `load()` (MDN, "Media buffering, seeking, and time ranges" and
 * `HTMLMediaElement.load()`): the media element load algorithm then aborts the fetch and
 * empties the element.
 */
export function releaseMedia(el: HTMLMediaElement): void {
  el.pause();
  el.removeAttribute('src');
  el.load();
}

/** `use:releasesMedia` on a `<video>` or `<audio>`: released when the element leaves the page. */
export function releasesMedia(el: HTMLMediaElement): { destroy: () => void } {
  return { destroy: () => releaseMedia(el) };
}

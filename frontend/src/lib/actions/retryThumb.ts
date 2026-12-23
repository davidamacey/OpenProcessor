import { THUMB_RETRY_DELAYS_MS } from '$lib/thumbnailRetry';

/**
 * An attachment for a grid thumbnail: a picture that fails to load is asked for again after each of
 * `THUMB_RETRY_DELAYS_MS`, and `onfail` runs only when the last try failed too. Setting `src`, also to
 * the same address, starts a new request (HTML standard, "update the image data"). Each wait is
 * stretched by up to half at random: a grid's tiles fail together, and asking again together would
 * fill the same pool again.
 * https://html.spec.whatwg.org/multipage/images.html#update-the-image-data
 */
export function retryThumb(onfail?: (img: HTMLImageElement) => void) {
  return (img: HTMLImageElement): (() => void) => {
    let failing: string | null = null;
    let tries = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;

    function failed(): void {
      const src = img.getAttribute('src');
      if (src === null) return;
      if (src !== failing) {
        failing = src;
        tries = 0;
      }
      clearTimeout(timer);
      const wait = THUMB_RETRY_DELAYS_MS[tries];
      if (wait === undefined) {
        onfail?.(img);
        return;
      }
      tries += 1;
      timer = setTimeout(
        () => {
          // a tile reused for another picture asks for that one itself
          if (img.getAttribute('src') === src) img.setAttribute('src', src);
        },
        wait * (1 + Math.random() / 2),
      );
    }

    img.addEventListener('error', failed);
    return () => {
      clearTimeout(timer);
      img.removeEventListener('error', failed);
    };
  };
}

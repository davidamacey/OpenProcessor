/**
 * An attachment for a grid thumbnail: a picture still loading when its tile leaves the page (the
 * list was scrolled past it, or repacked) is stopped, so the browser's connections go to the
 * pictures that are on screen. Taking the `src` and `srcset` off an `<img>` aborts its request
 * and fires no `error` event (HTML standard, "update the image data": no selected source).
 * https://html.spec.whatwg.org/multipage/images.html#update-the-image-data
 */
export function abortUnfinished(img: HTMLImageElement): () => void {
  return () => {
    if (img.complete) return;
    img.removeAttribute('srcset');
    img.removeAttribute('src');
  };
}

/**
 * The room a selection bar takes at the bottom of the screen. Below md the bar is fixed over the
 * page, so the scroll area under it is padded by the bar's own measured height (not a guessed
 * constant) and its last row can be scrolled clear. At md and up the bar sits in the page and
 * takes no room from the scroll area.
 */
export const barClearance = $state({ height: 0 });

/** Svelte action for the bar element: measures it while it is fixed, and lets go on destroy. */
export function reserveBarSpace(node: HTMLElement): { destroy: () => void } {
  const measure = (): void => {
    barClearance.height =
      getComputedStyle(node).position === 'fixed'
        ? Math.ceil(node.getBoundingClientRect().height)
        : 0;
  };
  measure();
  const watch =
    typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
  watch?.observe(node);
  window.addEventListener('resize', measure);
  return {
    destroy() {
      watch?.disconnect();
      window.removeEventListener('resize', measure);
      barClearance.height = 0;
    },
  };
}

/** A `padding-bottom` of `base` plus the bar's height, or none while no bar is in the way. */
export function clearPadding(base = '1.5rem'): string | undefined {
  return barClearance.height > 0 ? `calc(${base} + ${barClearance.height}px)` : undefined;
}

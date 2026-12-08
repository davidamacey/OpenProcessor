/**
 * The visible "back" control of a page: it does what the browser's Back does (so the page before
 * comes back with its query, filters, map view and scroll), and when the page was opened
 * directly (a shared link, a new tab, a reload) it stays the plain link to the parent screen.
 *
 * `noteNavigation` is fed from the root layout's `afterNavigate`
 * (https://svelte.dev/docs/kit/$app-navigation#afterNavigate): `from` is null on the first load,
 * so a navigation with a `from` means the app has a page of its own to go back to.
 */
let navigated = false;

/** Records one finished navigation (`from` is what `afterNavigate` gives). */
export function noteNavigation(from: unknown): void {
  if (from) navigated = true;
}

/** The click handler of a back link whose `href` is the parent screen. */
export function backClick(event: MouseEvent): void {
  if (!navigated || event.defaultPrevented) return;
  if (
    event.button !== 0 ||
    event.ctrlKey ||
    event.metaKey ||
    event.shiftKey ||
    event.altKey
  )
    return;
  event.preventDefault();
  history.back();
}

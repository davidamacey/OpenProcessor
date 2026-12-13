/**
 * One place that says "the library's photos changed". The library layout holds the single event
 * stream (`subscribeLibraryEvents`) and announces each `library.changed` frame here; a screen that
 * shows library data listens through this bus instead of opening a stream of its own, so a page
 * adds no stream and no global listener.
 */
const listeners = new Set<() => void>();

/** Calls `onChange` on every announcement until the returned function is called. */
export function onLibraryChanged(onChange: () => void): () => void {
  listeners.add(onChange);
  return () => void listeners.delete(onChange);
}

/** The library layout's stream saw a change, or lost its place and cannot say what it missed. */
export function announceLibraryChanged(): void {
  for (const listener of [...listeners]) listener();
}

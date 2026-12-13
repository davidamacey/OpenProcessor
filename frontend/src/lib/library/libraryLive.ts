/**
 * The library screens' one live link: opens the project's `library.changed` stream and announces each
 * frame on the bus (`libraryChanges`). A reset or a reconnect that lost its place announces too, since
 * the screens cannot know what they missed. The library layout starts it and stops it on leaving.
 */
import { announceLibraryChanged } from '$lib/library/libraryChanges';
import { subscribeLibraryEvents } from '$lib/sse';

export function startLibraryLive(subscribe = subscribeLibraryEvents): () => void {
  const sub = subscribe(announceLibraryChanged, announceLibraryChanged);
  return () => sub.close();
}

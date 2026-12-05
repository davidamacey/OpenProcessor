/**
 * Page Down and Page Up between the items of a feed (https://www.w3.org/WAI/ARIA/apg/patterns/feed/).
 * The keys are the keymap actions `global.feed_next_item` and `global.feed_previous_item`, bound
 * once for however many feeds are on screen: the one that holds the focus moves it, and a key
 * pressed anywhere else is left to the browser (the page scrolls by a screen as it always did).
 */
import { keyboardStore } from '$stores/keyboard.svelte';

export interface Feed {
  /** The element is inside this feed. */
  contains(element: Element | null): boolean;
  /** Moves the focus to the next (`1`) or previous (`-1`) item. */
  step(delta: 1 | -1): void;
}

const feeds = new Set<Feed>();
let release: (() => void) | null = null;

function stepper(delta: 1 | -1): () => boolean {
  return () => {
    const feed = [...feeds].find((f) => f.contains(document.activeElement));
    if (!feed) return false;
    feed.step(delta);
    return true;
  };
}

/** Puts a feed's items under the keys; returns what takes it out again. */
export function registerFeed(feed: Feed): () => void {
  feeds.add(feed);
  if (feeds.size === 1) {
    const offs = [
      keyboardStore.registerAction('global.feed_next_item', stepper(1)),
      keyboardStore.registerAction('global.feed_previous_item', stepper(-1)),
    ];
    release = () => offs.forEach((off) => off());
  }
  return () => {
    feeds.delete(feed);
    if (feeds.size === 0) {
      release?.();
      release = null;
    }
  };
}

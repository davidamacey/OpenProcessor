/**
 * Today's card: one read of `GET {L}/today`, the album suggestions answered from it, the fold
 * kept for the tab, and the mark that a memory was opened from it. Everything shown is what
 * the server served; a suggestion leaves the card when it is answered.
 */
import { SvelteSet } from 'svelte/reactivity';
import type { Today } from '$contracts/ts/libraryWire';
import { activeProjectKey } from '$lib/api';
import { apiErrorText } from '$lib/api_errors';
import {
  dismissCalendarAlbum,
  getToday,
  markMemoryOpened,
  saveCalendarAlbum,
} from '$lib/api_libraryToday';
import { toastStore } from '$stores/toast.svelte';

export type TodayStatus = 'loading' | 'ready' | 'failed';

const FOLD_KEY = 'cropwright.todayFolded';

export class TodayStore {
  status = $state<TodayStatus>('loading');
  error = $state<unknown>(null);
  today = $state.raw<Today | null>(null);
  folded = $state(false);
  /** Album suggestions with an answer on its way; their buttons are busy. */
  readonly answering = new SvelteSet<string>();

  #ctrl = new AbortController();

  /** Reads the card and the fold of this project. */
  async load(): Promise<void> {
    this.#ctrl.abort();
    const mine = (this.#ctrl = new AbortController());
    this.status = 'loading';
    this.folded = this.#readFold();
    try {
      const today = await getToday(mine.signal);
      if (mine.signal.aborted) return;
      this.today = today;
      this.status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  /** Stops what is on its way (the screen is leaving). */
  close(): void {
    this.#ctrl.abort();
  }

  toggleFold(): void {
    this.folded = !this.folded;
    try {
      sessionStorage.setItem(
        `${FOLD_KEY}:${activeProjectKey()}`,
        this.folded ? '1' : '0',
      );
    } catch {
      // Without storage the fold lasts until the page is left.
    }
  }

  /** Tells the server this memory was opened from the card. A failed mark is not shown: the
   *  person is already on their way to the memory. */
  async opened(memoryId: string): Promise<void> {
    try {
      await markMemoryOpened(memoryId);
    } catch {
      // The mark only feeds what is shown tomorrow.
    }
  }

  /** "Make album": the suggestion becomes an album and leaves the card. */
  make(albumId: string, title: string): Promise<void> {
    return this.#answer(albumId, saveCalendarAlbum, `Album "${title}" made`);
  }

  /** "Not now": the suggestion leaves the card and is not suggested again. */
  notNow(albumId: string, title: string): Promise<void> {
    return this.#answer(
      albumId,
      dismissCalendarAlbum,
      `"${title}" will not be suggested again`,
    );
  }

  async #answer(
    albumId: string,
    send: (albumId: string) => Promise<unknown>,
    said: string,
  ): Promise<void> {
    if (this.answering.has(albumId) || !this.today) return;
    this.answering.add(albumId);
    try {
      await send(albumId);
      const today = this.today;
      if (today)
        this.today = {
          ...today,
          album_suggestions: today.album_suggestions.filter(
            (a) => a.smart_album_id !== albumId,
          ),
        };
      toastStore.success(said);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      this.answering.delete(albumId);
    }
  }

  #readFold(): boolean {
    try {
      return sessionStorage.getItem(`${FOLD_KEY}:${activeProjectKey()}`) === '1';
    } catch {
      return false;
    }
  }
}

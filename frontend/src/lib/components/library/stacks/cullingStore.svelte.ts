/**
 * The culling screen's state: the profile, one page of suggestions with the served counts, and
 * the two-step apply (a dry run that says how many photos it would mark, then the write, which
 * is one undoable operation). Nothing here decides a pick or a reject; the server does, and
 * nothing is written until the person presses Apply.
 */
import type {
  CullingProfile,
  CullingSuggestion,
  CullingCounts,
  LibraryFilter,
  LibrarySelection,
} from '$contracts/ts/libraryWire';
import {
  SUGGESTIONS_PAGE_LIMIT,
  applyCulling,
  getCullingProfile,
  getCullingSuggestions,
  putCullingProfile,
} from '$lib/api_libraryStacks';
import { apiErrorText } from '$lib/api_errors';
import { runAct } from '$lib/library/libraryActs';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { toastStore } from '$stores/toast.svelte';

const NO_COUNTS: CullingCounts = {
  pick: 0,
  reject: 0,
  none: 0,
  pick_capped: false,
  reject_capped: false,
};

export class CullingStore {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  suggestions = $state.raw<CullingSuggestion[]>([]);
  counts = $state.raw<CullingCounts>(NO_COUNTS);
  total = $state(0);
  totalCapped = $state(false);
  totalUnknown = $state(false);
  nextCursor = $state<string | null>(null);
  moreBusy = $state(false);
  /** The last page read failed; the list shows it with a Retry and reads no further behind it. */
  moreError = $state<unknown>(null);

  profile = $state.raw<CullingProfile | null>(null);
  profileError = $state<unknown>(null);
  saving = $state(false);

  accept = $state<string>('both');
  /** How many photos the dry run says an apply would mark; null until asked. */
  preview = $state<number | null>(null);
  previewBusy = $state(false);
  applying = $state(false);

  readonly #filter: LibraryFilter = NO_FILTER;
  #ctrl = new AbortController();

  /** The photos an apply covers: everything the filter keeps; the server marks only those it
   *  suggests something for. */
  #selection(): LibrarySelection {
    return { image_ids: null, filter: this.#filter, buckets: null };
  }

  /** Reads the suggestions and the profile; `quiet` keeps them on screen meanwhile. */
  async load(quiet = false): Promise<void> {
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    const signal = this.#ctrl.signal;
    if (!quiet) this.status = 'loading';
    this.error = null;
    this.preview = null;
    try {
      const [page, profile] = await Promise.all([
        getCullingSuggestions(
          { ...this.#filter, cursor: null, limit: SUGGESTIONS_PAGE_LIMIT },
          signal,
        ),
        getCullingProfile(signal),
      ]);
      this.suggestions = page.photos;
      this.counts = page.counts;
      this.total = page.total;
      this.totalCapped = page.total_capped;
      this.totalUnknown = page.total_unknown;
      this.nextCursor = page.next_cursor;
      this.profile = profile;
      this.status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  async more(): Promise<void> {
    if (this.moreBusy || this.nextCursor === null) return;
    const signal = this.#ctrl.signal;
    this.moreBusy = true;
    this.moreError = null;
    try {
      const page = await getCullingSuggestions(
        { ...this.#filter, cursor: this.nextCursor, limit: SUGGESTIONS_PAGE_LIMIT },
        signal,
      );
      this.suggestions = [...this.suggestions, ...page.photos];
      this.nextCursor = page.next_cursor;
    } catch (e) {
      if (!signal.aborted) this.moreError = e;
    } finally {
      this.moreBusy = false;
    }
  }

  /** Asks the server how many photos Apply would mark; nothing is written. */
  async askPreview(): Promise<void> {
    if (this.previewBusy) return;
    this.previewBusy = true;
    try {
      const res = await applyCulling({
        selection: this.#selection(),
        accept: this.accept,
        dry_run: true,
      });
      this.preview = res.n_photos;
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      this.previewBusy = false;
    }
  }

  cancelPreview(): void {
    this.preview = null;
  }

  /** Writes what the dry run counted, with the served count and Undo; reads the page again. */
  async apply(): Promise<void> {
    if (this.applying) return;
    this.applying = true;
    const accept = this.accept;
    const ok = await runAct(
      {
        write: (selection) => applyCulling({ selection, accept, dry_run: false }),
        done: (photos) => `${photos} marked`,
      },
      [this.#selection()],
      () => void this.load(true),
    );
    this.applying = false;
    if (ok) this.preview = null;
  }

  /** Saves the profile against the revision on screen; a stale revision reads it again. */
  async saveProfile(
    draft: Pick<CullingProfile, 'thresholds' | 'weights'>,
  ): Promise<boolean> {
    const current = this.profile;
    if (!current || this.saving) return false;
    this.saving = true;
    this.profileError = null;
    try {
      this.profile = await putCullingProfile({
        ...draft,
        expected_revision: current.revision,
      });
      await this.load(true);
      return true;
    } catch (e) {
      this.profileError = e;
      return false;
    } finally {
      this.saving = false;
    }
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}

/**
 * The selection and the acts of a flat list of photos (search results, the photos of a thing):
 * one scope for every photo, press and check on a tile, the library's bulk acts on the selection
 * and the keys that select and clear it. A list screen builds one, gives it the way to re-read
 * its photos, and calls `listen()` from an effect. A screen that also gives its `WholeList` (an
 * album in an order of its own) has the timeline's range and whole-list selection and its act
 * keys: Shift extends over the loaded photos, select all is the filter itself.
 */
import { goto } from '$app/navigation';
import { resolve } from '$app/paths';
import type {
  LibraryFilter,
  LibrarySelection as WireSelection,
} from '$contracts/ts/libraryWire';
import { ACTS } from '$lib/library/bulkActions';
import { runAct, type Act } from '$lib/library/libraryActs';
import { libraryHref } from '$lib/library/libraryUrl';
import { LibrarySelection, type PhotoRef } from '$lib/library/librarySelection.svelte';
import { keyboardStore } from '$stores/keyboard.svelte';

interface Tile {
  image_id: string;
}

/** A list as a whole: what a Shift range walks and what select all chooses. */
export interface WholeList {
  /** The loaded photos' ids, in the list's order. */
  ids(): readonly string[];
  /** How many photos the list holds, loaded or not. */
  total(): number;
}

function openBare(photo: Tile): void {
  void goto(
    resolve(libraryHref(`/library/photo/${encodeURIComponent(photo.image_id)}`) as '/'),
  );
}

export class FlatPhotoList {
  readonly selection: LibrarySelection;
  /** The act running now; null when none. */
  busy = $state<string | null>(null);
  /** The month every photo of the list is selected under. */
  readonly scope: string;
  readonly #filter: () => LibraryFilter;
  readonly #refresh: () => void;
  readonly #open: (photo: Tile) => void;
  readonly #whole: WholeList | null;

  /** `scope` is the month every photo of the list is selected under (the selection keys photos
   *  by month); `filter` is the list's current filter; `refresh` re-reads the list after an act;
   *  `open` opens a pressed photo (the bare viewer unless the list hands the viewer its own list);
   *  `whole` turns on the range, select all and the act keys. */
  constructor(
    scope: string,
    filter: () => LibraryFilter,
    refresh: () => void,
    open: (photo: Tile) => void = openBare,
    whole: WholeList | null = null,
  ) {
    this.scope = scope;
    this.#filter = filter;
    this.#refresh = refresh;
    this.#open = open;
    this.#whole = whole;
    // The selection keys photos by month: the whole list is the one month it has.
    this.selection = new LibrarySelection({
      get buckets() {
        return whole ? [{ key: scope, count: whole.total() }] : [];
      },
      photosOf: () => whole?.ids() ?? null,
    });
  }

  /** The photo as the selection knows it. */
  ref(photo: Tile): PhotoRef {
    return { id: photo.image_id, month: this.scope };
  }

  has(photo: Tile): boolean {
    return this.selection.has(this.ref(photo));
  }

  /** The tile was pressed: open the photo, or select it with a modifier or while selecting. */
  press(photo: Tile, e: MouseEvent): void {
    if (e.shiftKey || e.ctrlKey || e.metaKey || !this.selection.empty) {
      this.check(photo, e);
    } else {
      this.#open(photo);
    }
  }

  /** The round check of the tile was pressed. */
  check(photo: Tile, e?: MouseEvent): void {
    if (e?.shiftKey && this.#whole) this.selection.extendTo(this.ref(photo));
    else this.selection.toggle(this.ref(photo));
  }

  /** Every photo of a whole list. */
  selectAll(): void {
    this.selection.selectAll();
  }

  /** The selection as the parts the server takes. The list chosen whole is everything its filter
   *  holds, not a timeline month, so no bucket narrows it. */
  parts(): WireSelection[] {
    return this.selection
      .parts(this.#filter())
      .map((part) => ({ ...part, buckets: null }));
  }

  /** Runs a bulk act on the selection, or on the focused photo when nothing is selected; the
   *  selection is cleared when it worked. */
  async act(id: string, chosen: Act): Promise<void> {
    if (this.busy) return;
    const focused = this.#focused();
    const parts: WireSelection[] = !this.selection.empty
      ? this.parts()
      : focused
        ? [{ image_ids: [focused.id], filter: null, buckets: null }]
        : [];
    if (parts.length === 0) return;
    this.busy = id;
    const ok = await runAct(chosen, parts, this.#refresh);
    this.busy = null;
    if (ok) this.selection.clear();
  }

  #focused(): PhotoRef | null {
    const el = document.activeElement?.closest<HTMLElement>('[data-image-id]');
    return el ? { id: el.dataset.imageId!, month: this.scope } : null;
  }

  /** Registers the keys that toggle the focused photo and clear the selection, and for a whole
   *  list those that select all and act; returns the function that takes them off again. */
  listen(): () => void {
    keyboardStore.setScope('library');
    const offs = [
      keyboardStore.registerAction(
        'library.toggle_select',
        () => {
          const focused = this.#focused();
          if (!focused) return false;
          this.selection.toggle(focused);
        },
        'library',
      ),
      keyboardStore.registerAction(
        'library.escape',
        () => {
          if (this.selection.empty) return false;
          this.selection.clear();
        },
        'library',
      ),
    ];
    if (this.#whole) {
      offs.push(
        keyboardStore.registerAction(
          'library.select_all',
          () => this.selectAll(),
          'library',
        ),
        ...(['favourite', 'trash', 'pick', 'reject', 'unflag'] as const).map((id) =>
          keyboardStore.registerAction(
            `library.${id}`,
            () => void this.act(id, ACTS[id]),
            'library',
          ),
        ),
      );
    }
    return () => offs.forEach((off) => off());
  }
}

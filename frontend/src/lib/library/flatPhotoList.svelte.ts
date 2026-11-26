/**
 * The selection and the acts of a flat list of photos (search results, the photos of a thing):
 * one scope for every photo, press and check on a tile, the library's bulk acts on the selection
 * and the keys that select and clear it. A list screen builds one, gives it the way to re-read
 * its photos, and calls `listen()` from an effect.
 */
import { goto } from '$app/navigation';
import { resolve } from '$app/paths';
import type {
  LibraryFilter,
  LibrarySelection as WireSelection,
} from '$contracts/ts/libraryWire';
import { runAct, type Act } from '$lib/library/libraryActs';
import { libraryHref } from '$lib/library/libraryUrl';
import { LibrarySelection, type PhotoRef } from '$lib/library/librarySelection.svelte';
import { keyboardStore } from '$stores/keyboard.svelte';

interface Tile {
  image_id: string;
}

function openBare(photo: Tile): void {
  void goto(
    resolve(libraryHref(`/library/photo/${encodeURIComponent(photo.image_id)}`) as '/'),
  );
}

export class FlatPhotoList {
  readonly selection = new LibrarySelection({ buckets: [], photosOf: () => null });
  /** The act running now; null when none. */
  busy = $state<string | null>(null);
  /** The month every photo of the list is selected under. */
  readonly scope: string;
  readonly #filter: () => LibraryFilter;
  readonly #refresh: () => void;
  readonly #open: (photo: Tile) => void;

  /** `scope` is the month every photo of the list is selected under (the selection keys photos
   *  by month); `filter` is the list's current filter; `refresh` re-reads the list after an act;
   *  `open` opens a pressed photo (the bare viewer unless the list hands the viewer its own list). */
  constructor(
    scope: string,
    filter: () => LibraryFilter,
    refresh: () => void,
    open: (photo: Tile) => void = openBare,
  ) {
    this.scope = scope;
    this.#filter = filter;
    this.#refresh = refresh;
    this.#open = open;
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
      this.selection.toggle(this.ref(photo));
    } else {
      this.#open(photo);
    }
  }

  /** The round check of the tile was pressed. */
  check(photo: Tile): void {
    this.selection.toggle(this.ref(photo));
  }

  /** The selection as the parts the server takes. */
  parts(): WireSelection[] {
    return this.selection.parts(this.#filter());
  }

  /** Runs a bulk act on the selection; the selection is cleared when it worked. */
  async act(id: string, chosen: Act): Promise<void> {
    if (this.busy || this.selection.empty) return;
    this.busy = id;
    const ok = await runAct(chosen, this.parts(), this.#refresh);
    this.busy = null;
    if (ok) this.selection.clear();
  }

  #focused(): PhotoRef | null {
    const el = document.activeElement?.closest<HTMLElement>('[data-image-id]');
    return el ? { id: el.dataset.imageId!, month: this.scope } : null;
  }

  /** Registers the keys that toggle the focused photo and clear the selection; returns the
   *  function that takes them off again. */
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
    return () => offs.forEach((off) => off());
  }
}

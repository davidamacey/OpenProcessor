/**
 * The library's mount points: named places in shared components that a later chapter fills
 * without editing the component that offers them. Each slot lists its fillers; it is empty, and
 * shows nothing, until a filler is appended here (one line per filler, nothing else).
 */
import type { Component } from 'svelte';
import type { MenuItem } from '$components/ui/Menu.svelte';
import type { LibraryFilter, PhotoDetail, PhotoTile } from '$contracts/ts/libraryWire';

export interface LibrarySlots {
  /** Drawn beside the served badges of a tile (`PhotoTile`). */
  'tile.badge': Component<{ photo: PhotoTile }>[];
  /** Drawn in the filter bar above every list screen (`FilterBar`). */
  'list.filterbar': Component<{ filter: LibraryFilter }>[];
  /** Items added to the menu of an object class chip (`ClassChip`). */
  'class.chip.menu': ((className: string) => MenuItem[])[];
  /** Drawn in a bar above the picture in the photo viewer (`PhotoViewer`). */
  'viewer.banner': Component<{ photo: PhotoDetail }>[];
}

export const SLOTS: LibrarySlots = {
  'tile.badge': [],
  'list.filterbar': [],
  'class.chip.menu': [],
  'viewer.banner': [],
};

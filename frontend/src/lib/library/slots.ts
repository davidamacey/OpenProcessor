/**
 * The library's mount points: named places in shared components that a later chapter fills
 * without editing the component that offers them. Each slot lists its fillers; it is empty, and
 * shows nothing, until a filler is appended here (one line per filler, nothing else).
 */
import type { Component } from 'svelte';
import MemberFiles from '$components/library/bundles/MemberFiles.svelte';
import ExcludedBanner from '$components/library/exclusions/ExcludedBanner.svelte';
import ExcludedInfo from '$components/library/exclusions/ExcludedInfo.svelte';
import {
  excludeClassItems,
  excludePersonItems,
} from '$components/library/exclusions/excludeMenu';
import { personShareItems } from '$components/sharing/owner/personShareMenu';
import ThingsInPhoto from '$components/library/things/ThingsInPhoto.svelte';
import StackBadge from '$components/library/stacks/StackBadge.svelte';
import StackFilterControls from '$components/library/stacks/StackFilterControls.svelte';
import ShowObjectsLink, {
  showsObjects,
} from '$components/library/viewer/ShowObjectsLink.svelte';
import type { MenuItem } from '$components/ui/Menu.svelte';
import type {
  LibraryFilter,
  Person,
  PhotoDetail,
  PhotoTile,
} from '$contracts/ts/libraryWire';

export interface LibraryAction {
  component: Component<{ photo: PhotoDetail }>;
  applies: (photo: PhotoDetail) => boolean;
}

export interface LibrarySlots {
  /** Drawn beside the served badges of a tile (`PhotoTile`). */
  'tile.badge': Component<{ photo: PhotoTile }>[];
  /** Drawn in the filter bar above every list screen (`FilterBar`). */
  'list.filterbar': Component<{ filter: LibraryFilter }>[];
  /** Items added to the menu of an object class chip (`ClassChip`). */
  'class.chip.menu': ((className: string) => MenuItem[])[];
  /** Drawn in a bar above the picture in the photo viewer (`PhotoViewer`). */
  'viewer.banner': Component<{ photo: PhotoDetail }>[];
  /** Drawn as the last section of the photo info panel (`InfoPanel`). */
  'info.panel': Component<{ photo: PhotoDetail }>[];
  /** Drawn in the info panel's Files section, after the photo's own file (`InfoPanel`). */
  files: Component<{ photo: PhotoDetail }>[];
  /**
   * Drawn in the info panel's row of links to what else the photo is in (`InfoPanel`). An action
   * declares whether it has anything to show for the item; the row is drawn only when one does.
   */
  actions: LibraryAction[];
  /** Items added to the menu of a person's page (`PersonMenu`). */
  'person.menu': ((person: Person) => MenuItem[])[];
}

export const SLOTS: LibrarySlots = {
  'tile.badge': [StackBadge],
  'list.filterbar': [StackFilterControls],
  'class.chip.menu': [excludeClassItems],
  'viewer.banner': [ExcludedBanner],
  'info.panel': [ExcludedInfo, ThingsInPhoto],
  files: [MemberFiles],
  actions: [{ component: ShowObjectsLink, applies: showsObjects }],
  'person.menu': [excludePersonItems, personShareItems],
};

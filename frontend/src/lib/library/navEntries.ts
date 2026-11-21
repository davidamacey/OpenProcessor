/**
 * The one list the library sidebar is built from: every gallery screen, in the order and the
 * group the sidebar shows it. A screen whose lane has not landed yet links to its route, which
 * shows an empty state until then. Later lanes append their own entry (one line each) and change
 * nothing else.
 */
import type { IconName } from '$components/ui/iconRegistry';
import type { LibrarySummary } from '$contracts/ts/libraryWire';
import type { LibraryPath } from '$lib/library/libraryUrl';

export const LIBRARY_NAV_GROUPS = [
  { id: 'library', heading: 'Library' },
  { id: 'collections', heading: 'Collections' },
  { id: 'people', heading: 'People' },
  { id: 'utilities', heading: 'Utilities' },
] as const;
export type LibraryNavGroupId = (typeof LIBRARY_NAV_GROUPS)[number]['id'];

/** The served `LibrarySummary` counts a sidebar entry shows beside its label. */
type SummaryCount = 'photos_total' | 'favourites' | 'albums' | 'places_total';

export interface LibraryNavEntry {
  id: string;
  label: string;
  path: LibraryPath;
  icon: IconName;
  group: LibraryNavGroupId;
  count?: SummaryCount & keyof LibrarySummary;
}

export const NAV_ENTRIES: readonly LibraryNavEntry[] = [
  {
    id: 'photos',
    label: 'Photos',
    path: '/library',
    icon: 'library',
    group: 'library',
    count: 'photos_total',
  },
  {
    id: 'favourites',
    label: 'Favourites',
    path: '/library/albums/favourites',
    icon: 'favourite',
    group: 'library',
    count: 'favourites',
  },
  {
    id: 'places',
    label: 'Places',
    path: '/library/places',
    icon: 'map',
    group: 'library',
    count: 'places_total',
  },
  {
    id: 'search',
    label: 'Search',
    path: '/library/search',
    icon: 'search',
    group: 'library',
  },
  {
    id: 'albums',
    label: 'Albums',
    path: '/library/albums',
    icon: 'album',
    group: 'collections',
    count: 'albums',
  },
  {
    id: 'smart-albums',
    label: 'Smart albums',
    path: '/library/smart-albums',
    icon: 'smart-album',
    group: 'collections',
  },
  {
    id: 'keywords',
    label: 'Keywords',
    path: '/library/keywords',
    icon: 'keyword',
    group: 'collections',
  },
  {
    id: 'recent',
    label: 'Recently added',
    path: '/library/recent',
    icon: 'recent',
    group: 'collections',
  },
  {
    id: 'people',
    label: 'People',
    path: '/library/people',
    icon: 'people',
    group: 'people',
  },
  {
    id: 'duplicates',
    label: 'Duplicates',
    path: '/library/duplicates',
    icon: 'duplicates',
    group: 'utilities',
  },
  {
    id: 'hidden',
    label: 'Hidden',
    path: '/library/hidden',
    icon: 'eye-off',
    group: 'utilities',
  },
  {
    id: 'archived',
    label: 'Archived',
    path: '/library/archived',
    icon: 'archived',
    group: 'utilities',
  },
  {
    id: 'trash',
    label: 'Trash',
    path: '/library/trash',
    icon: 'trash',
    group: 'utilities',
  },
  {
    id: 'metadata',
    label: 'Metadata',
    path: '/library/metadata',
    icon: 'metadata',
    group: 'utilities',
  },
];

/** The entry a library path belongs to: the one whose path is the longest prefix of it, so
 *  `/library/albums/abc` is Albums and `/library/albums/favourites` is Favourites. */
export function entryOf(path: string): LibraryNavEntry | null {
  let best: LibraryNavEntry | null = null;
  for (const e of NAV_ENTRIES) {
    const hit = path === e.path || path.startsWith(`${e.path}/`);
    if (hit && (!best || e.path.length > best.path.length)) best = e;
  }
  return best;
}

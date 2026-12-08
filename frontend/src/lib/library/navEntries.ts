/**
 * The one list the library sidebar is built from: every gallery screen, in the order and the
 * group the sidebar shows it. The order follows the photo apps (Apple Photos: Library, then
 * Collections with Memories first, then Media Types and Utilities; Immich: the library, then
 * explore and sharing, then utilities): what a person looks at first (their photos, then their
 * memories, events and collections) comes first, tools and the server last. A screen whose lane has not landed yet links to its route, which
 * shows an empty state until then. Later lanes append their own entry (one line each) and change
 * nothing else.
 */
import type { IconName } from '$components/ui/iconRegistry';
import type { LibrarySummary } from '$contracts/ts/libraryWire';
import type { LibraryPath } from '$lib/library/libraryUrl';

export const LIBRARY_NAV_GROUPS = [
  { id: 'library', heading: 'Library' },
  { id: 'collections', heading: 'Collections' },
  { id: 'create', heading: 'Create' },
  { id: 'curate', heading: 'Curate' },
  { id: 'utilities', heading: 'Utilities' },
  { id: 'server', heading: 'Server' },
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
  /** Other paths this entry owns besides its own (a track page belongs to Places). */
  owns?: readonly LibraryPath[];
  /** The server answers only an administrator on this screen: a member's sidebar and palette leave it out. */
  admin?: true;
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
    label: 'Favorites',
    path: '/library/albums/favourites',
    icon: 'favourite',
    group: 'library',
    count: 'favourites',
  },
  {
    id: 'recent',
    label: 'Recently added',
    path: '/library/recent',
    icon: 'recent',
    group: 'library',
  },
  {
    id: 'videos',
    label: 'Videos',
    path: '/library/videos',
    icon: 'video',
    group: 'library',
  },
  {
    id: 'folders',
    label: 'Folders',
    path: '/library/folders',
    icon: 'folders',
    group: 'library',
  },
  {
    id: 'search',
    label: 'Search',
    path: '/library/search',
    icon: 'search',
    group: 'library',
  },
  {
    id: 'memories',
    label: 'Memories',
    path: '/library/memories',
    icon: 'memories',
    group: 'collections',
  },
  {
    id: 'events',
    label: 'Events and trips',
    path: '/library/events',
    icon: 'events',
    group: 'collections',
  },
  {
    id: 'people',
    label: 'People',
    path: '/library/people',
    icon: 'people',
    group: 'collections',
  },
  {
    id: 'vehicles',
    label: 'Vehicles',
    path: '/library/vehicles',
    icon: 'car',
    group: 'collections',
  },
  {
    id: 'places',
    label: 'Places',
    path: '/library/places',
    // The Places segment of the Places screen uses the same icon; `map` is only the Map view.
    icon: 'location',
    group: 'collections',
    count: 'places_total',
    owns: ['/library/tracks'],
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
    id: 'things',
    label: 'Things',
    path: '/library/things',
    icon: 'things',
    group: 'collections',
  },
  {
    id: 'sharing',
    label: 'Links and partners',
    path: '/library/sharing',
    icon: 'share',
    group: 'collections',
  },
  {
    id: 'prints',
    label: 'Prints and books',
    path: '/library/prints',
    icon: 'prints',
    group: 'create',
  },
  {
    id: 'calendars',
    label: 'Calendars',
    path: '/library/calendars',
    icon: 'calendar',
    group: 'create',
  },
  {
    id: 'music',
    label: 'Music',
    path: '/library/music',
    icon: 'music',
    group: 'create',
  },
  {
    id: 'exclusions',
    label: 'Exclusions',
    path: '/library/exclusions',
    icon: 'ban',
    group: 'curate',
  },
  {
    id: 'stacks',
    label: 'Stacks',
    path: '/library/stacks',
    icon: 'layers-2',
    group: 'curate',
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
    id: 'locked',
    label: 'Locked folder',
    path: '/library/locked',
    icon: 'lock',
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
    id: 'imports',
    label: 'Imports',
    path: '/library/imports',
    icon: 'imports',
    group: 'utilities',
  },
  {
    id: 'metadata',
    label: 'Metadata',
    path: '/library/metadata',
    icon: 'metadata',
    group: 'utilities',
  },
  {
    id: 'cleanup',
    label: 'Clean up',
    path: '/library/cleanup',
    icon: 'cleanup',
    group: 'utilities',
  },
  {
    id: 'rules',
    label: 'Rules',
    path: '/library/rules',
    icon: 'rules',
    group: 'utilities',
  },
  {
    id: 'statistics',
    label: 'Statistics',
    path: '/library/statistics',
    icon: 'statistics',
    group: 'utilities',
  },
  {
    id: 'health',
    label: 'Health',
    path: '/library/health',
    icon: 'health',
    group: 'server',
  },
  {
    id: 'backup',
    label: 'Backup',
    path: '/library/backup',
    icon: 'rotate-ccw',
    group: 'server',
    admin: true,
  },
  {
    id: 'jobs',
    label: 'Jobs',
    path: '/library/jobs',
    icon: 'jobs',
    group: 'server',
  },
  {
    id: 'phones',
    label: 'Phones',
    path: '/library/phones',
    icon: 'smartphone',
    group: 'server',
  },
  {
    id: 'outbound',
    label: 'What leaves this host',
    path: '/library/outbound',
    icon: 'outbound',
    group: 'server',
  },
  {
    id: 'library-settings',
    label: 'Library settings',
    path: '/library/settings',
    icon: 'settings',
    group: 'server',
  },
];

/** The entry a library path belongs to: the one whose path is the longest prefix of it, so
 *  `/library/albums/abc` is Albums and `/library/albums/favourites` is Favourites. */
export function entryOf(path: string): LibraryNavEntry | null {
  let best: LibraryNavEntry | null = null;
  let bestLength = -1;
  for (const e of NAV_ENTRIES) {
    for (const own of [e.path, ...(e.owns ?? [])]) {
      const hit = path === own || path.startsWith(`${own}/`);
      if (hit && own.length > bestLength) {
        best = e;
        bestLength = own.length;
      }
    }
  }
  return best;
}

/** The route that answers a library address no screen owns. */
const CATCH_ALL = '/library/[...screen]';

/** The sidebar entry to mark current for a page. `entryOf` gives the photos entry to any address
 *  under `/library/`, so an address that is no screen (the catch-all route answered it) marks
 *  nothing: the page says "not found" and Photos is not where the person is. */
export function currentEntryId(path: string, routeId: string | null): string {
  const found = entryOf(path ?? '/library');
  if (!found) return '';
  const unknown =
    found.path === '/library' &&
    path !== '/library' &&
    !path.startsWith('/library/photo/') &&
    (routeId?.endsWith(CATCH_ALL) ?? false);
  return unknown ? '' : found.id;
}

/** The entries the person may open: all of them for an administrator, the rest for a member. A
 *  member who is on an administrator screen (`open`, the current entry's id) still sees its entry,
 *  so the sidebar and the narrow select name where they are; the page says what the server refuses. */
export function entriesFor(admin: boolean, open = ''): readonly LibraryNavEntry[] {
  return admin ? NAV_ENTRIES : NAV_ENTRIES.filter((e) => !e.admin || e.id === open);
}

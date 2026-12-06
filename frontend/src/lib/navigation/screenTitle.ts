/**
 * The browser tab title of every screen: `<Screen> - Cropwright`, set in one place (the root
 * layout) from the route, so a tab and a history entry can be told apart. A library screen is
 * named by its sidebar entry (`navEntries`), so the tab says what the sidebar says.
 */
import { entryOf } from '$lib/library/navEntries';
import { libraryPathOf } from '$lib/library/libraryUrl';

export const SITE_NAME = 'Cropwright';

/** Pages below a list, named for what they are (route id, as SvelteKit gives it). */
const DETAIL_TITLES: Readonly<Record<string, string>> = {
  '/p/[project]/library/photo/[photoId]': 'Photo',
  '/p/[project]/library/memories/[memoryId]': 'Memory',
  '/p/[project]/library/events/[eventId]': 'Event',
  '/p/[project]/library/people/[personId]': 'Person',
  '/p/[project]/library/people/[personId]/review': 'Review a person',
  '/p/[project]/library/things/[thingId]': 'Thing',
  '/p/[project]/library/vehicles/[vehicleId]': 'Vehicle',
  '/p/[project]/library/tracks/[trackId]': 'Track',
  '/p/[project]/library/videos/[imageId]': 'Video',
  '/p/[project]/library/prints/[print_id]': 'Print',
  '/p/[project]/library/stacks/[group_id]': 'Stack',
  '/p/[project]/library/stacks/culling': 'Culling',
  '/p/[project]/library/smart-albums/[smartAlbumId]': 'Smart album',
  '/p/[project]/library/exclusions/[ruleId]': 'Exclusion rule',
  '/p/[project]/library/exclusions/[ruleId]/review': 'Review an exclusion rule',
};

/** Screens outside the library. */
const SCREEN_TITLES: Readonly<Record<string, string>> = {
  '/account': 'Account',
  '/admin/audit': 'Audit log',
  '/admin/users': 'Users',
  '/connect/phone': 'Connect a phone',
  '/login': 'Sign in',
  '/projects': 'Projects',
  '/projects/combine': 'Combine projects',
  '/shared': 'Shared with you',
  '/p/[project]/bakeoff': 'Bake-off',
  '/p/[project]/classes': 'Classes',
  '/p/[project]/dashboard': 'Dashboard',
  '/p/[project]/export': 'Export',
  '/p/[project]/ingest': 'Ingest',
  '/p/[project]/models': 'Models',
  '/p/[project]/settings': 'Settings',
  '/p/[project]/train': 'Train model',
  '/p/[project]/workspace': 'Workspace',
};

export function screenTitle(pathname: string, routeId: string | null): string {
  const name = routeId ? nameOf(pathname, routeId) : null;
  return name ? `${name} - ${SITE_NAME}` : SITE_NAME;
}

function nameOf(pathname: string, routeId: string): string | null {
  const detail = DETAIL_TITLES[routeId];
  if (detail) return detail;
  const libraryPath = libraryPathOf(pathname);
  if (libraryPath && routeId.includes('/library')) {
    if (routeId.endsWith('/library/[...screen]')) return null;
    if (libraryPath.startsWith('/library/albums/') && routeId.endsWith('[albumId]')) {
      return entryOf(libraryPath)?.id === 'favourites' ? 'Favorites' : 'Album';
    }
    return entryOf(libraryPath)?.label ?? null;
  }
  return SCREEN_TITLES[routeId] ?? null;
}

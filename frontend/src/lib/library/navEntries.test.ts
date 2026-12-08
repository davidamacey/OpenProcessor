import { describe, expect, it } from 'vitest';
import { ICONS } from '$components/ui/iconRegistry';
import { filterOf, libraryPathOf, withStackTerms } from '$lib/library/libraryUrl';
import {
  LIBRARY_NAV_GROUPS,
  NAV_ENTRIES,
  currentEntryId,
  entriesFor,
  entryOf,
} from '$lib/library/navEntries';

describe('the library sidebar entries', () => {
  it('lists every gallery screen once, with a registered icon and a known group', () => {
    const ids = NAV_ENTRIES.map((e) => e.id);
    expect(ids).toEqual([
      'photos',
      'favourites',
      'recent',
      'videos',
      'folders',
      'search',
      'memories',
      'events',
      'people',
      'vehicles',
      'places',
      'albums',
      'smart-albums',
      'keywords',
      'things',
      'sharing',
      'prints',
      'calendars',
      'music',
      'exclusions',
      'stacks',
      'duplicates',
      'hidden',
      'archived',
      'locked',
      'trash',
      'imports',
      'metadata',
      'cleanup',
      'rules',
      'statistics',
      'health',
      'backup',
      'jobs',
      'phones',
      'outbound',
      'library-settings',
    ]);
    expect(new Set(NAV_ENTRIES.map((e) => e.path)).size).toBe(ids.length);
    const groups: string[] = LIBRARY_NAV_GROUPS.map((g) => g.id);
    for (const e of NAV_ENTRIES) {
      expect(e.icon in ICONS, e.id).toBe(true);
      expect(groups, e.id).toContain(e.group);
    }
  });

  it('shows the groups in the photo-app order, collections before utilities and the server', () => {
    expect(LIBRARY_NAV_GROUPS.map((g) => g.heading)).toEqual([
      'Library',
      'Collections',
      'Create',
      'Curate',
      'Utilities',
      'Server',
    ]);
    // Entries are listed group by group, so the sidebar and the select follow the array.
    const rank = (id: string) => LIBRARY_NAV_GROUPS.findIndex((g) => g.id === id);
    const groupsInOrder = NAV_ENTRIES.map((e) => rank(e.group));
    expect(groupsInOrder).toEqual([...groupsInOrder].sort((x, y) => x - y));
    const first = (group: string) => NAV_ENTRIES.findIndex((e) => e.group === group);
    for (const id of ['memories', 'events', 'albums', 'keywords', 'people']) {
      const at = NAV_ENTRIES.findIndex((e) => e.id === id);
      expect(NAV_ENTRIES[at]!.group, id).toBe('collections');
      expect(at, id).toBeLessThan(first('utilities'));
      expect(at, id).toBeLessThan(first('server'));
    }
    expect(NAV_ENTRIES.find((e) => e.id === 'memories')).toMatchObject({
      group: 'collections',
    });
    expect(NAV_ENTRIES.find((e) => e.id === 'favourites')).toMatchObject({
      label: 'Favorites',
      group: 'library',
    });
  });

  it('lists the locked folder in the utilities group with the lock icon', () => {
    expect(NAV_ENTRIES.find((e) => e.id === 'locked')).toMatchObject({
      label: 'Locked folder',
      path: '/library/locked',
      icon: 'lock',
      group: 'utilities',
    });
    expect(entryOf('/library/locked')?.id).toBe('locked');
  });

  it('lists the chapter 9 screens under their groups, each owning its sub-pages', () => {
    const where = (id: string) => NAV_ENTRIES.find((e) => e.id === id);
    expect(where('folders')).toMatchObject({
      path: '/library/folders',
      group: 'library',
    });
    for (const id of ['cleanup', 'imports', 'rules', 'statistics']) {
      expect(where(id)?.group, id).toBe('utilities');
      expect(entryOf(`/library/${id}/x`)?.id, id).toBe(id);
    }
    for (const id of ['health', 'backup', 'jobs', 'phones', 'outbound']) {
      expect(where(id)?.group, id).toBe('server');
      expect(entryOf(`/library/${id}`)?.id, id).toBe(id);
    }
    expect(where('outbound')?.label).toBe('What leaves this host');
    expect(where('backup')).toMatchObject({ label: 'Backup', path: '/library/backup' });
    expect(entryOf('/library/folders/2019/summer')?.id).toBe('folders');
  });

  it("leaves the Backup screen out of a member's entries and keeps it for an administrator", () => {
    expect(entriesFor(false).map((e) => e.id)).not.toContain('backup');
    expect(entriesFor(true).map((e) => e.id)).toContain('backup');
    expect(entriesFor(false)).toHaveLength(NAV_ENTRIES.length - 1);
  });

  it("keeps the administrator screen a member is on in the member's entries, so the sidebar and its select show where they are", () => {
    expect(entriesFor(false, 'backup').map((e) => e.id)).toContain('backup');
    expect(entriesFor(false, 'photos')).toHaveLength(NAV_ENTRIES.length - 1);
    expect(entriesFor(false, '')).toHaveLength(NAV_ENTRIES.length - 1);
  });

  it('has the curate group between create and utilities', () => {
    const ids: string[] = LIBRARY_NAV_GROUPS.map((g) => g.id);
    expect(ids.indexOf('curate')).toBe(ids.indexOf('create') + 1);
    expect(ids.indexOf('curate')).toBe(ids.indexOf('utilities') - 1);
  });

  it('puts the exclusions screen and its rule pages in the curate group', () => {
    expect(NAV_ENTRIES.find((e) => e.id === 'exclusions')?.group).toBe('curate');
    expect(entryOf('/library/exclusions')?.id).toBe('exclusions');
    expect(entryOf('/library/exclusions/r1/review')?.id).toBe('exclusions');
  });

  it('has the group the create screens (events, calendars, memories) are listed under', () => {
    expect(LIBRARY_NAV_GROUPS.find((g) => g.id === 'create')?.heading).toBe('Create');
  });

  it('lists Memories under Collections and Music under Create, and a memory page belongs to Memories', () => {
    expect(NAV_ENTRIES.find((e) => e.id === 'memories')?.group).toBe('collections');
    expect(NAV_ENTRIES.find((e) => e.id === 'music')?.group).toBe('create');
    expect(entryOf('/library/memories/m1')?.id).toBe('memories');
    expect(entryOf('/library/music')?.id).toBe('music');
  });

  it('lists Prints and books under Create, and a document page belongs to it', () => {
    const entry = NAV_ENTRIES.find((e) => e.id === 'prints');
    expect(entry).toMatchObject({
      label: 'Prints and books',
      path: '/library/prints',
      group: 'create',
    });
    expect(entryOf('/library/prints')?.id).toBe('prints');
    expect(entryOf('/library/prints/p1')?.id).toBe('prints');
    expect(entryOf('/library/calendars')?.id).toBe('calendars');
  });

  it('marks the entry whose path is the longest prefix of the page', () => {
    expect(entryOf('/library')?.id).toBe('photos');
    expect(entryOf('/library/albums')?.id).toBe('albums');
    expect(entryOf('/library/albums/a1')?.id).toBe('albums');
    expect(entryOf('/library/albums/favourites')?.id).toBe('favourites');
    expect(entryOf('/library/photo/p1')?.id).toBe('photos');
    expect(entryOf('/library/trashcan')?.id).toBe('photos');
  });

  it('the Places entry uses the Places segment icon, and a track page belongs to it', () => {
    expect(NAV_ENTRIES.find((e) => e.id === 'places')!.icon).toBe('location');
    expect(entryOf('/library/places')?.id).toBe('places');
    expect(entryOf('/library/tracks/x')?.id).toBe('places');
    expect(entryOf('/library/tracks')?.id).toBe('places');
  });

  it('reads the library part of a project pathname', () => {
    expect(libraryPathOf('/p/holiday/library')).toBe('/library');
    expect(libraryPathOf('/p/holiday/library/albums/a1')).toBe('/library/albums/a1');
    expect(libraryPathOf('/p/holiday/workspace')).toBeNull();
  });

  it('reads the classes a list is narrowed to from the URL', () => {
    const url = new URL('http://x/p/h/library?class=widget&class=gadget&q=1');
    expect(filterOf(url).class_name).toEqual(['widget', 'gadget']);
    expect(filterOf(new URL('http://x/p/h/library')).class_name).toBeNull();
    expect(filterOf(url).visibility).toBe('default');
  });

  it('reads the stack and quality terms from the URL, and leaves them out when absent', () => {
    const bare = filterOf(new URL('http://x/p/h/library'));
    expect(bare.collapse_stacks).toBeNull();
    expect(bare.quality).toBeNull();
    const open = filterOf(
      new URL('http://x/p/h/library?collapse_stacks=false&quality=low'),
    );
    expect(open.collapse_stacks).toBe(false);
    expect(open.quality).toBe('low');
    expect(
      filterOf(new URL('http://x/p/h/library?collapse_stacks=true')).collapse_stacks,
    ).toBe(true);
    // A value the wire does not know is not sent.
    const odd = filterOf(
      new URL('http://x/p/h/library?collapse_stacks=maybe&quality=best'),
    );
    expect(odd.collapse_stacks).toBeNull();
    expect(odd.quality).toBeNull();
  });

  it('writes the stack and quality terms into an address and keeps the rest', () => {
    const url = { pathname: '/p/h/library', search: '?class=widget&quality=low' };
    expect(withStackTerms(url, { collapse_stacks: false })).toBe(
      '/p/h/library?class=widget&quality=low&collapse_stacks=false',
    );
    expect(withStackTerms(url, { quality: null })).toBe('/p/h/library?class=widget');
    expect(withStackTerms(url, { collapse_stacks: null, quality: 'ok' })).toBe(
      '/p/h/library?class=widget&quality=ok',
    );
    const back = filterOf(
      new URL(`http://x${withStackTerms(url, { collapse_stacks: true, quality: 'ok' })}`),
    );
    expect(back.collapse_stacks).toBe(true);
    expect(back.quality).toBe('ok');
  });
});

describe('the sidebar entry marked current', () => {
  const CATCH_ALL = '/p/[project]/library/[...screen]';

  it('marks nothing on an address no screen owns, not Photos', () => {
    expect(currentEntryId('/library/nothing-here', CATCH_ALL)).toBe('');
    expect(currentEntryId('/library/nothing-here', '/p/[project]/library/search')).toBe(
      'photos',
    );
  });

  it('keeps Photos for Photos, the viewer and every screen with an entry', () => {
    expect(currentEntryId('/library', '/p/[project]/library')).toBe('photos');
    expect(currentEntryId('/library/photo/abc', CATCH_ALL)).toBe('photos');
    expect(currentEntryId('/library/places', CATCH_ALL)).toBe('places');
  });
});

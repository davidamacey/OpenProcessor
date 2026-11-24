import { describe, expect, it } from 'vitest';
import { ICONS } from '$components/ui/iconRegistry';
import { filterOf, libraryPathOf, withoutClass } from '$lib/library/libraryUrl';
import { LIBRARY_NAV_GROUPS, NAV_ENTRIES, entryOf } from '$lib/library/navEntries';

describe('the library sidebar entries', () => {
  it('lists every gallery screen once, with a registered icon and a known group', () => {
    const ids = NAV_ENTRIES.map((e) => e.id);
    expect(ids).toEqual([
      'photos',
      'favourites',
      'places',
      'search',
      'albums',
      'smart-albums',
      'keywords',
      'recent',
      'people',
      'exclusions',
      'duplicates',
      'hidden',
      'archived',
      'trash',
      'metadata',
      'things',
      'calendars',
      'events',
      'memories',
      'music',
      'library-settings',
    ]);
    expect(new Set(NAV_ENTRIES.map((e) => e.path)).size).toBe(ids.length);
    const groups: string[] = LIBRARY_NAV_GROUPS.map((g) => g.id);
    for (const e of NAV_ENTRIES) {
      expect(e.icon in ICONS, e.id).toBe(true);
      expect(groups, e.id).toContain(e.group);
    }
  });

  it('has the curate group between people and utilities', () => {
    const ids: string[] = LIBRARY_NAV_GROUPS.map((g) => g.id);
    expect(ids.indexOf('curate')).toBe(ids.indexOf('people') + 1);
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

  it('lists Memories and Music under Create, and a memory page belongs to Memories', () => {
    expect(NAV_ENTRIES.find((e) => e.id === 'memories')?.group).toBe('create');
    expect(NAV_ENTRIES.find((e) => e.id === 'music')?.group).toBe('create');
    expect(entryOf('/library/memories/m1')?.id).toBe('memories');
    expect(entryOf('/library/music')?.id).toBe('music');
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

  it('reads the classes a list is narrowed to from the URL, and takes one out', () => {
    const url = new URL('http://x/p/h/library?class=widget&class=gadget&q=1');
    expect(filterOf(url).class_name).toEqual(['widget', 'gadget']);
    expect(filterOf(new URL('http://x/p/h/library')).class_name).toBeNull();
    expect(filterOf(url).visibility).toBe('default');
    expect(withoutClass(url, 'widget')).toBe('/p/h/library?q=1&class=gadget');
    expect(withoutClass(new URL('http://x/p/h/library?class=widget'), 'widget')).toBe(
      '/p/h/library',
    );
  });
});

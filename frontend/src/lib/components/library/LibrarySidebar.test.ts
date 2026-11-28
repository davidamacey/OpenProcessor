import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { LibrarySummary } from '$contracts/ts/libraryWire';
import LibrarySidebar from './LibrarySidebar.svelte';

const summary = {
  photos_total: 4541,
  favourites: 0,
  albums: 0,
  places_total: 12,
} as LibrarySummary;

describe('LibrarySidebar', () => {
  it('shows the served counts and leaves out a badge that would only say 0', () => {
    const el = mountUi(LibrarySidebar, { summary });
    const text = el.textContent ?? '';
    expect(text).toContain('4,541');
    expect(text).toContain('12');
    const favourites = [...el.querySelectorAll('a')].find((a) =>
      a.textContent?.includes('Favourites'),
    );
    expect(favourites?.textContent?.trim()).toBe('Favourites');
  });
});

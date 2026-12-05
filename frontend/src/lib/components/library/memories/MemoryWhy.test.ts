import { describe, expect, it, vi } from 'vitest';
import type { MemoryAboutFact } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import MemoryWhy from './MemoryWhy.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const about = (
  kind: string,
  id: string,
  label: string,
  place: string | null = null,
): MemoryAboutFact => ({ kind, id, label, place });
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('why a memory was made', () => {
  it('shows nothing when the server states neither a reason nor a subject', () => {
    const el = mountUi(MemoryWhy, { why: [], about: [], reasons: [] });
    expect(q(el, 'memory-why')).toBeNull();
  });

  it('prints each served sentence as given', () => {
    const el = mountUi(MemoryWhy, {
      why: ['Made from one trip.', 'You last saw Ana here 14 months ago.'],
      about: [],
      reasons: [],
    });
    expect(
      [...q(el, 'memory-why')!.querySelectorAll('li')].map((l) => l.textContent),
    ).toEqual(['Made from one trip.', 'You last saw Ana here 14 months ago.']);
    expect(q(el, 'memory-about')).toBeNull();
  });

  it('keeps the served reasons, label over value, in the same block', () => {
    const el = mountUi(MemoryWhy, {
      why: [],
      about: [],
      reasons: [{ label: 'Photos from one trip', value: '92%' }],
    });
    const pair = q(el, 'memory-reasons')!.querySelector('dt')!.parentElement!;
    expect(pair.querySelector('dt')!.textContent).toBe('Photos from one trip');
    expect(pair.querySelector('dd')!.textContent).toBe('92%');
    expect(el.querySelectorAll('h2')).toHaveLength(1);
  });

  it('links a person, an event and a trip to their pages and leaves the rest as text', () => {
    const el = mountUi(MemoryWhy, {
      why: [],
      about: [
        about('person', 'p/1', 'Ana'),
        about('group', 'g1', 'Ana and Bruno'),
        about('event', 'e1', 'Saturday in Sintra'),
        about('trip', 't1', 'Trip to Porto'),
        about('holiday', 'h1', 'Midsummer'),
        about('place', 'pl1', 'Lisbon'),
      ],
      reasons: [],
    });
    const chips = [...q(el, 'memory-about')!.querySelectorAll('li > *')];
    expect(chips.map((c) => [c.tagName, c.textContent!.trim()])).toEqual([
      ['A', 'Ana'],
      ['SPAN', 'Ana and Bruno'],
      ['A', 'Saturday in Sintra'],
      ['A', 'Trip to Porto'],
      ['SPAN', 'Midsummer'],
      ['SPAN', 'Lisbon'],
    ]);
    const hrefs = chips
      .filter((c) => c.tagName === 'A')
      .map((c) => c.getAttribute('href'));
    expect(hrefs[0]).toContain('/library/people/p%2F1');
    expect(hrefs[1]).toContain('/library/events/e1');
    expect(hrefs[2]).toContain('/library/events/t1');
  });
});

describe('a place subject', () => {
  it('opens the photos of the place the server keyed, and is text without a key', () => {
    const el = mountUi(MemoryWhy, {
      why: [],
      about: [
        about('place', 'pl1', 'Lisbon', 'locality:2267057'),
        about('place', 'pl2', 'Home'),
      ],
      reasons: [],
    });
    const chips = [...q(el, 'memory-about')!.querySelectorAll('li > *')];
    expect(chips.map((c) => [c.tagName, c.textContent!.trim()])).toEqual([
      ['A', 'Lisbon'],
      ['SPAN', 'Home'],
    ]);
    const href = chips[0]!.getAttribute('href')!;
    expect(href).toContain('/library/search');
    expect(new URL(href, 'http://x').searchParams.get('place')).toBe('locality:2267057');
  });
});

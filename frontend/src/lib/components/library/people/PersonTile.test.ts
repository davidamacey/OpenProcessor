import { describe, expect, it } from 'vitest';
import type { PersonCard } from '$contracts/ts/libraryWire';
import PersonTile from '$lib/components/library/people/PersonTile.svelte';
import { mountUi } from '$lib/test/mountUi';

const card = (over: Partial<PersonCard> = {}): PersonCard => ({
  person_id: 'p1',
  name: 'Ana',
  hidden: false,
  photo_count: 4,
  cover_url: null,
  pinned: false,
  ...over,
});

const tile = (person: PersonCard) =>
  mountUi(PersonTile, { person, selected: false, selecting: false, ontoggle: () => {} });

describe('PersonTile', () => {
  it('says a pinned person is pinned, in the link name and on the card', () => {
    const host = tile(card({ pinned: true }));
    expect(host.querySelector('a')!.getAttribute('aria-label')).toBe(
      'Ana, 4 photos, pinned',
    );
    expect(host.querySelector('[data-testid=person-pinned]')!.textContent).toContain(
      'Pinned',
    );
  });

  it('shows no pin for a person who is not pinned', () => {
    const host = tile(card());
    expect(host.querySelector('a')!.getAttribute('aria-label')).toBe('Ana, 4 photos');
    expect(host.querySelector('[data-testid=person-pinned]')).toBeNull();
  });
});

describe('PersonTile name cue', () => {
  const withCue = (person: PersonCard, nameCue: boolean) =>
    mountUi(PersonTile, {
      person,
      selected: false,
      selecting: false,
      ontoggle: () => {},
      nameCue,
    });

  it('tells how to name an unnamed person when asked to, and only then', () => {
    expect(
      withCue(card({ name: null }), true).querySelector('[data-testid=name-cue]')!
        .textContent,
    ).toContain('Open to name them');
    expect(
      withCue(card({ name: null }), false).querySelector('[data-testid=name-cue]'),
    ).toBeNull();
    expect(withCue(card(), true).querySelector('[data-testid=name-cue]')).toBeNull();
  });
});

import { flushSync } from 'svelte';
import type { Person } from '$contracts/ts/libraryWire';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import PersonMenu from '$lib/components/library/people/PersonMenu.svelte';
import { SLOTS } from '$lib/library/slots';
import { mountUi } from '$lib/test/mountUi';
import { person as personFixture } from '$lib/test/fixtures/libraryWire';

const person: Person = personFixture({
  name: 'Ana',
  photo_count: 4,
  face_count: 5,
  state: 'named',
});
const noop = () => {};

let real: (typeof SLOTS)['person.menu'] = [];

// The real fillers are kept aside so a test starts from an empty slot and puts them back after.
beforeEach(() => {
  real = [...SLOTS['person.menu']];
  SLOTS['person.menu'].length = 0;
});

afterEach(() => {
  SLOTS['person.menu'].splice(0, SLOTS['person.menu'].length, ...real);
  document.body.textContent = '';
});

function open(over: Partial<Person> = {}) {
  const host = mountUi(PersonMenu, {
    person: { ...person, ...over },
    onrename: noop,
    onhide: noop,
    onpin: noop,
    onforget: noop,
  });
  host.querySelector<HTMLButtonElement>('[data-testid=person-menu]')!.click();
  flushSync();
  return [...document.querySelectorAll('[role=menuitem]')].map((e) =>
    (
      document.getElementById(e.getAttribute('aria-labelledby') ?? '') ?? e
    ).textContent?.trim(),
  );
}

const hintOf = (testid: string): string | undefined => {
  const item = document.querySelector(`[data-testid=${testid}]`)!;
  return document
    .getElementById(item.getAttribute('aria-describedby') ?? '')
    ?.textContent?.trim();
};

describe('PersonMenu', () => {
  it('offers rename, hide and forget, and nothing else while the person.menu slot is empty', () => {
    expect(open()).toEqual([
      'Rename',
      'Hide from people',
      'Pin to the top',
      'Forget this person',
    ]);
  });

  it('says what each act does for an unnamed or a hidden person', () => {
    expect(open({ name: null, hidden: true })).toEqual([
      'Name this person',
      'Show in people',
      'Pin to the top',
      'Forget this person',
    ]);
  });

  it('offers Unpin for a pinned person', () => {
    expect(open({ pinned: true })).toContain('Unpin');
    expect(open({ pinned: true })).not.toContain('Pin to the top');
  });

  it('adds the items of the person.menu slot before forget, with the person', () => {
    SLOTS['person.menu'].push((p) => [
      { id: 'more', label: `More about ${p.name}`, onselect: noop },
    ]);
    expect(open()).toEqual([
      'Rename',
      'Hide from people',
      'Pin to the top',
      'More about Ana',
      'Forget this person',
    ]);
  });

  it('says what Hide from people does, so it is not mistaken for Exclude', () => {
    open();
    expect(hintOf('person-menu-hide')).toBe(
      'Keeps this person off the People page. Their photos stay in your library.',
    );
  });

  it('says what Show in people does for a hidden person', () => {
    open({ hidden: true });
    expect(hintOf('person-menu-hide')).toBe('Puts this person back on the People page.');
  });
});

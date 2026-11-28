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
    e.textContent?.trim(),
  );
}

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
});

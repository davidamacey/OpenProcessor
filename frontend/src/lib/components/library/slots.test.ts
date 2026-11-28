/**
 * The mount points chapter 5 fills: empty, each shows nothing; with a filler, the component that
 * offers it draws the filler (with its props) or adds its menu items, without being edited.
 */
import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { mountUi, snip } from '$lib/test/mountUi';
import { SLOTS } from '$lib/library/slots';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import ClassChip from '$components/library/ClassChip.svelte';
import FilterBar from '$components/library/FilterBar.svelte';
import PhotoTile from '$components/library/PhotoTile.svelte';
import SlotProbe from '$components/library/SlotProbe.test.svelte';

const photo = {
  image_id: 'p1',
  aspect: 1.5,
  thumbhash: null,
  thumbnail_url: '/t/p1',
  taken_local: null,
  favourite: false,
  pick: 'none',
  badges: [],
  alt: 'Photo of June 1, 2024',
};
const tileProps = {
  photo,
  box: { top: 0, left: 0, width: 150, height: 100 },
  month: '2024-06',
  selected: false,
  selecting: false,
  onpress: () => {},
  oncheck: () => {},
};

const SLOT_NAMES = ['tile.badge', 'list.filterbar', 'class.chip.menu'] as const;
const real = new Map<string, unknown[]>();

// The real fillers are kept aside so a test starts from an empty slot and puts them back after.
beforeEach(() => {
  for (const name of SLOT_NAMES) {
    const slot: unknown[] = SLOTS[name];
    real.set(name, [...slot]);
    slot.length = 0;
  }
});

afterEach(() => {
  for (const name of SLOT_NAMES) {
    const slot: unknown[] = SLOTS[name];
    slot.splice(0, slot.length, ...(real.get(name) ?? []));
  }
});

describe('tile.badge', () => {
  it('is empty by default and draws a filler beside the served badges', () => {
    expect(
      mountUi(PhotoTile, tileProps).querySelector('[data-testid=slot-probe]'),
    ).toBeNull();
    SLOTS['tile.badge'].push(SlotProbe);
    const probe = mountUi(PhotoTile, tileProps).querySelector('[data-testid=slot-probe]');
    expect(probe?.textContent).toBe('photo');
  });
});

describe('list.filterbar', () => {
  it('is absent with nothing in it, and draws a filler with the filter', () => {
    expect(mountUi(FilterBar, { filter: NO_FILTER }).textContent?.trim()).toBe('');
    SLOTS['list.filterbar'].push(SlotProbe);
    const bar = mountUi(FilterBar, { filter: NO_FILTER });
    expect(bar.querySelector('[role=toolbar]')).not.toBeNull();
    expect(bar.querySelector('[data-testid=slot-probe]')?.textContent).toBe('filter');
  });

  it('holds the screen own chips', () => {
    const bar = mountUi(FilterBar, {
      filter: NO_FILTER,
      children: snip('<b>widget</b>'),
    });
    expect(bar.querySelector('[role=toolbar]')?.textContent?.trim()).toBe('widget');
  });
});

describe('class.chip.menu', () => {
  it('is a plain chip with no menu item, and a menu with the filler items', () => {
    expect(
      mountUi(ClassChip, { className: 'widget' }).querySelector('button'),
    ).toBeNull();
    SLOTS['class.chip.menu'].push((name) => [
      { id: 'more', label: `More like ${name}`, onselect: () => {} },
    ]);
    const chip = mountUi(ClassChip, { className: 'widget' });
    chip.querySelector<HTMLButtonElement>('[data-testid=class-chip]')!.click();
    flushSync();
    expect(document.body.textContent).toContain('More like widget');
  });
});

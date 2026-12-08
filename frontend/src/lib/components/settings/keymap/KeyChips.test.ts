import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import KeyChips from './KeyChips.svelte';

const mount = (label: string) =>
  mountUi(KeyChips, {
    ctl: {},
    keys: ['d', 'x'],
    label,
    capturing: false,
    onremove: () => {},
    onstart: () => {},
  });

describe('KeyChips accessible names carry the row', () => {
  it('names the Change button and every remove button after what the keys do', () => {
    const el = mount('Discard');
    const names = [...el.querySelectorAll('button')].map((b) =>
      b.getAttribute('aria-label'),
    );
    expect(names).toEqual([
      'Remove D from Discard',
      'Remove X from Discard',
      'Change the shortcut for Discard',
    ]);
  });

  it('two rows never share a button name', () => {
    const a = [...mount('Keep').querySelectorAll('button')].map((b) =>
      b.getAttribute('aria-label'),
    );
    const b = [...mount('Skip').querySelectorAll('button')].map((b) =>
      b.getAttribute('aria-label'),
    );
    expect(a.filter((n) => b.includes(n))).toEqual([]);
  });
});

describe('KeyChips name the arrow keys', () => {
  it('prints Left arrow and Shift+Up arrow, not the glyphs', () => {
    const el = mountUi(KeyChips, {
      ctl: {},
      keys: ['arrowleft', 'shift+arrowup'],
      label: 'Skip',
      capturing: false,
      onremove: () => {},
      onstart: () => {},
    });
    const chips = [...el.querySelectorAll('span.rounded')].map((c) =>
      (c.textContent ?? '').trim(),
    );
    expect(chips).toEqual(['Left arrow', 'Shift+Up arrow']);
    expect(
      [...el.querySelectorAll('button')].map((b) => b.getAttribute('aria-label')),
    ).toEqual([
      'Remove Left arrow from Skip',
      'Remove Shift+Up arrow from Skip',
      'Change the shortcut for Skip',
    ]);
  });
});

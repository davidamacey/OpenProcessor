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

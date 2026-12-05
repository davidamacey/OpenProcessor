import { beforeEach, describe, expect, it } from 'vitest';
import { mountUi, snip } from '$lib/test/mountUi';
import JustifiedSection from './JustifiedSection.svelte';

function heading(noun: string, count: number): string {
  document.body.innerHTML = '';
  const el = mountUi(JustifiedSection, {
    view: {
      bucket: {
        key: '2026-07',
        label: 'July 2026',
        short_label: 'Jul',
        noun,
        count,
        first_taken_local: null,
        last_taken_local: null,
      },
      section: undefined,
      top: 0,
      height: 200,
      boxes: [],
    },
    left: 0,
    onretry: () => {},
    tile: snip(''),
  });
  return el.querySelector('h2')!.textContent!.replace(/\s+/g, ' ').trim();
}

beforeEach(() => {
  document.body.innerHTML = '';
});

describe('JustifiedSection heading', () => {
  it('counts with the noun the server served for the bucket', () => {
    expect(heading('video', 142)).toBe('July 2026 142 videos');
    expect(heading('video', 1)).toBe('July 2026 1 video');
    expect(heading('photo', 1)).toBe('July 2026 1 photo');
    expect(heading('photo', 412)).toBe('July 2026 412 photos');
  });
});

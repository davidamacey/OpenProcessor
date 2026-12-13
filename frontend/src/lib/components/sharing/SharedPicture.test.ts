import { flushSync } from 'svelte';
import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import SharedPicture from './SharedPicture.svelte';

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('SharedPicture', () => {
  it('draws the served picture', () => {
    mountUi(SharedPicture, { src: '/p/thumbnail', pending: false, 'data-testid': 'pic' });
    expect(q('pic')!.getAttribute('src')).toBe('/p/thumbnail');
    expect(q('picture-placeholder')).toBeNull();
  });

  it('draws the placeholder while the picture is pending, requesting nothing', () => {
    mountUi(SharedPicture, { src: '/p/thumbnail', pending: true, 'data-testid': 'pic' });
    expect(document.querySelector('img')).toBeNull();
    expect(q('picture-placeholder')).not.toBeNull();
  });

  it('draws the placeholder when the picture answer is an error such as a 409', () => {
    mountUi(SharedPicture, { src: '/p/preview', pending: false, 'data-testid': 'pic' });
    q('pic')!.dispatchEvent(new Event('error'));
    flushSync();
    expect(q('pic')).toBeNull();
    expect(q('picture-placeholder')).not.toBeNull();
  });
});

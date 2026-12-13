/**
 * The cover of a collection card: the served blur and cover are drawn over the cover photo, and a cover
 * whose boxes are pending is covered whole. The same cover serves the album, smart album, memory, print
 * and thing cards.
 */
import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import CollectionCard from './CollectionCard.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const base = { href: '/a', title: 'Trip', detail: '3 photos', icon: 'album' as const };

function loaded(el: HTMLElement): void {
  const img = el.querySelector('img')!;
  Object.defineProperty(img, 'naturalWidth', { value: 1000 });
  Object.defineProperty(img, 'naturalHeight', { value: 1500 });
  img.dispatchEvent(new Event('load'));
  flushSync();
}

describe('CollectionCard cover', () => {
  it('draws the boxes served for the cover photo, in the photo, once it is loaded', () => {
    const el = mountUi(CollectionCard, {
      ...base,
      coverUrl: '/t/1',
      redact: [{ kind: 'face', style: 'blur', box: [0.3, 0.1, 0.5, 0.3] }],
      redactPending: false,
    });
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
    loaded(el);
    expect(el.querySelectorAll('[data-testid=redact-box]')).toHaveLength(1);
    expect(el.querySelector('[data-testid=redact-pending]')).toBeNull();
  });

  it('covers the whole cover while its boxes are pending', () => {
    const el = mountUi(CollectionCard, {
      ...base,
      coverUrl: '/t/1',
      redactPending: true,
    });
    loaded(el);
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
  });

  it('shows a plain cover when nothing is served to draw, and the icon when there is no cover', () => {
    const plain = mountUi(CollectionCard, { ...base, coverUrl: '/t/1' });
    expect(plain.querySelector('img')).not.toBeNull();
    expect(plain.querySelector('[data-testid=redact-pending]')).toBeNull();
    const none = mountUi(CollectionCard, { ...base, coverUrl: null });
    expect(none.querySelector('img')).toBeNull();
  });
});

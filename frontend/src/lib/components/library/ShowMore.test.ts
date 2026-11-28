import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import ShowMore from './ShowMore.svelte';

describe('ShowMore', () => {
  it('says how many of the list are on screen beside the button', () => {
    const el = mountUi(ShowMore, {
      shown: 48,
      total: 268,
      capped: false,
      unknown: false,
      noun: 'people',
      onmore: vi.fn(),
    });
    expect(el.querySelector('[data-testid="show-more-count"]')!.textContent).toBe(
      'Showing 48 of 268 people',
    );
    expect(el.querySelector('button')!.textContent).toContain('Show more people');
  });

  it('shows only the shown count when the total is not known', () => {
    const el = mountUi(ShowMore, {
      shown: 48,
      total: 0,
      capped: false,
      unknown: true,
      noun: 'photos',
      onmore: vi.fn(),
    });
    expect(el.querySelector('[data-testid="show-more-count"]')!.textContent).toBe(
      'Showing 48 photos',
    );
  });

  it('asks for more when pressed', () => {
    const onmore = vi.fn();
    const el = mountUi(ShowMore, {
      shown: 1,
      total: 2,
      capped: false,
      unknown: false,
      noun: 'photos',
      onmore,
    });
    el.querySelector('button')!.click();
    expect(onmore).toHaveBeenCalledOnce();
  });
});

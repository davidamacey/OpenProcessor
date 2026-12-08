import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import HomeSuggestion from './HomeSuggestion.svelte';

const place = { key: 'locality:2267057', name: 'Lisbon' };
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('the home the library thinks it found', () => {
  it('says which place and since when, and confirms it on a press', () => {
    const onconfirm = vi.fn();
    const el = mountUi(HomeSuggestion, {
      place,
      since: '2025-03-04',
      busy: false,
      onconfirm,
    });
    const card = q(el, 'home-suggestion')!;
    expect(card.textContent).toContain('We think home is Lisbon');
    expect(card.textContent).toContain('since Mar 4, 2025');
    const confirm = q(el, 'use-suggested-home')!;
    expect(confirm.textContent!.trim()).toBe('Confirm');
    expect(confirm.getAttribute('aria-label')).toBe('Confirm Lisbon as home');
    confirm.click();
    expect(onconfirm).toHaveBeenCalledWith(place);
  });

  it('leaves the date out when the library does not say since when', () => {
    const el = mountUi(HomeSuggestion, {
      place,
      since: null,
      busy: false,
      onconfirm: vi.fn(),
    });
    expect(q(el, 'home-suggestion')!.textContent).not.toContain('since');
  });

  it('cannot be pressed while a write is under way', () => {
    const el = mountUi(HomeSuggestion, {
      place,
      since: null,
      busy: true,
      onconfirm: vi.fn(),
    });
    expect(q(el, 'use-suggested-home')!.hasAttribute('disabled')).toBe(true);
  });
});

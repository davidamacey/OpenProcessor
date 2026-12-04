import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import ReviewTheseButton from './ReviewTheseButton.svelte';

describe('ReviewTheseButton', () => {
  it('is the primary act while something matches and reviews on press', () => {
    const onreview = vi.fn();
    const el = mountUi(ReviewTheseButton, { total: 3, testid: 'r', onreview });
    const b = el.querySelector<HTMLButtonElement>('[data-testid="r"]')!;
    expect(b.className).toContain('btn-primary');
    b.click();
    expect(onreview).toHaveBeenCalledOnce();
  });

  it('with nothing matching is not primary, does nothing and says why', () => {
    const onreview = vi.fn();
    const el = mountUi(ReviewTheseButton, { total: 0, testid: 'r', onreview });
    const b = el.querySelector<HTMLButtonElement>('[data-testid="r"]')!;
    expect(b.className).not.toContain('btn-primary');
    expect(b.getAttribute('aria-disabled')).toBe('true');
    expect(b.title).toMatch(/nothing to review/i);
    b.click();
    expect(onreview).not.toHaveBeenCalled();
  });
});

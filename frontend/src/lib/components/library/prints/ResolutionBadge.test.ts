import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import ResolutionBadge from './ResolutionBadge.svelte';

describe('ResolutionBadge', () => {
  it('shows the served sentence, tinted by the served level, with the resolution as its tooltip', () => {
    const el = mountUi(ResolutionBadge, {
      level: 'soft',
      words: 'May look soft at this size.',
      ppi: 212.4,
    });
    const badge = el.querySelector('[data-testid="resolution-badge"]')!;
    expect(badge.textContent).toContain('May look soft at this size.');
    expect(badge.className).toContain('chip-warn');
    expect(badge.getAttribute('title')).toBe('212 pixels per inch');
  });

  it('tints each level and leaves an unknown one neutral', () => {
    const tone = (level: string) =>
      mountUi(ResolutionBadge, { level, words: 'w', ppi: 100 }).querySelector(
        '[data-testid="resolution-badge"]',
      )!.className;
    expect(tone('ok')).toContain('chip-success');
    expect(tone('low')).toContain('chip-danger');
    expect(tone('odd')).not.toMatch(/chip-(success|warn|danger)/);
  });

  it('shows nothing for a photo that is not there (no level, no words)', () => {
    const el = mountUi(ResolutionBadge, { level: null, words: null, ppi: null });
    expect(el.querySelector('[data-testid="resolution-badge"]')).toBeNull();
  });
});

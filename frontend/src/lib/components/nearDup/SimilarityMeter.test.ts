import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import SimilarityMeter from './SimilarityMeter.svelte';

const similarity = {
  band: 'very_similar' as const,
  words: 'Very similar',
  percent: 96,
};

describe('SimilarityMeter', () => {
  it('is a labelled meter with the served value and words', () => {
    const root = mountUi(SimilarityMeter, { similarity, cosine: 0.9881 });
    const meter = root.querySelector('[role="meter"]')!;
    expect(meter.getAttribute('aria-valuenow')).toBe('96');
    expect(meter.getAttribute('aria-valuemin')).toBe('0');
    expect(meter.getAttribute('aria-valuemax')).toBe('100');
    expect(meter.getAttribute('aria-valuetext')).toBe('Very similar');
    expect(meter.getAttribute('aria-label')).toBe('Similarity to the representative');
    expect(root.textContent).toContain('Very similar');
  });

  it('draws the bar from the served percent and tones it by the served band', () => {
    const root = mountUi(SimilarityMeter, {
      similarity: { band: 'nearly_identical', words: 'Nearly identical', percent: 99 },
      cosine: 0.998,
    });
    const fill = root.querySelector('[data-testid="similarity-fill"]') as HTMLElement;
    expect(fill.style.width).toBe('99%');
    expect(fill.className).toContain('bg-success');
  });

  it('keeps the cosine out of sight until the details are opened', () => {
    const root = mountUi(SimilarityMeter, { similarity, cosine: 0.9881 });
    const details = root.querySelector('details')!;
    expect(details.open).toBe(false);
    expect(details.textContent).toContain('0.988');
    expect(details.textContent).toContain('Cosine');
  });
});

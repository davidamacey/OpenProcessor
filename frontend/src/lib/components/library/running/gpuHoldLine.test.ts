import { describe, expect, it } from 'vitest';
import { gpuHoldLine } from './gpuHoldLine';

describe('gpuHoldLine', () => {
  it('keeps the served reason and adds when the hold began', () => {
    const line = gpuHoldLine({
      reason: 'Paused while training uses the GPU.',
      since: '2026-12-06T15:04:05+00:00',
    });
    expect(line.startsWith('Paused while training uses the GPU. Since ')).toBe(true);
    expect(line.endsWith('.')).toBe(true);
  });

  it('shows only the reason when the start is unknown', () => {
    expect(
      gpuHoldLine({ reason: 'Paused while training uses the GPU.', since: null }),
    ).toBe('Paused while training uses the GPU.');
  });
});

import { describe, expect, it } from 'vitest';
import { accuracyBadge } from '$lib/modelAccuracy';
import type { ModelAccuracy } from '$lib/types_models';

const base: ModelAccuracy = {
  measured: true,
  warning: false,
  executor: 'rust',
  precision: 'fp16',
  text: 'FP16 keeps 99.9% of FP32 line hmean on COCO-Text',
  metric: 'det_line_hmean',
  dataset: 'COCO-Text C400',
  ratio: 0.999,
  delta_points: -0.1,
  measured_on: '2026-12-11',
};

describe('accuracyBadge', () => {
  it('shows nothing when the route served no accuracy', () => {
    expect(accuracyBadge({})).toBeNull();
  });

  it('shows nothing for a measurement at or above the bar', () => {
    expect(accuracyBadge({ accuracy: base })).toBeNull();
    expect(accuracyBadge({ accuracy: { ...base, ratio: 0.99 } })).toBeNull();
  });

  it('warns, with the served sentence and the measurement behind it, below the bar', () => {
    const b = accuracyBadge({
      accuracy: {
        ...base,
        warning: true,
        ratio: 0.97,
        delta_points: -3.1,
        text: 'Accuracy warning: FP16 -3.1 pts line hmean vs FP32 on COCO-Text C400',
      },
    });
    expect(b?.state).toBe('warning');
    expect(b?.text).toMatch(/^Accuracy warning: FP16 -3.1 pts/);
    expect(b?.detail).toBe('COCO-Text C400 · 97.0% of FP32 · measured 2026-12-11');
    expect(b?.icon).toBe('triangle-alert');
  });

  it('is neutral, not a warning, when the precision was not measured', () => {
    const b = accuracyBadge({
      accuracy: {
        measured: false,
        warning: false,
        executor: 'rust',
        precision: 'fp16',
        text: 'Accuracy at FP16 not measured on this card',
      },
    });
    expect(b?.state).toBe('not_measured');
    expect(b?.className).not.toMatch(/warn/);
    expect(b?.icon).toBe('circle-help');
  });
});

import { describe, expect, it } from 'vitest';
import { HIDE_LOW_QUALITY_HELP, HIDE_LOW_QUALITY_LABEL } from './lowQualityWords';

describe('the hide low-quality setting words', () => {
  it('are plain, in one spelling, and say nothing is deleted', () => {
    expect(HIDE_LOW_QUALITY_LABEL).toBe('Hide low-quality photos');
    expect(HIDE_LOW_QUALITY_HELP).not.toMatch(/blur limit/i);
    expect(HIDE_LOW_QUALITY_HELP).toContain('Nothing is deleted');
  });
});

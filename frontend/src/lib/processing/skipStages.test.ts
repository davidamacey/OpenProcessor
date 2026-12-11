import { describe, expect, it } from 'vitest';
import { skippedFrom, skipsOf } from './skipStages';

describe('skipsOf', () => {
  it('leaves the field out when nothing is skipped', () => {
    expect(skipsOf([])).toBeUndefined();
  });

  it('sends only the skipped stages, each false, never a true', () => {
    expect(skipsOf(['faces', 'ocr'])).toEqual({ faces: false, ocr: false });
  });

  it('reads a stored override back as the stages it skips', () => {
    expect(skippedFrom({ faces: false })).toEqual(['faces']);
    expect(skippedFrom(null)).toEqual([]);
  });
});

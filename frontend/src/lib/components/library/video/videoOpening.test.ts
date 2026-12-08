import { describe, expect, it } from 'vitest';
import { momentToOpenAt } from './videoOpening';

describe('momentToOpenAt', () => {
  it('opens at the second of the hit that was pressed, even before the moments are read', () => {
    expect(momentToOpenAt(41, null)).toBe(41);
    expect(momentToOpenAt(41, 3)).toBe(41);
    expect(momentToOpenAt(0, 3)).toBe(0);
  });

  it('opens at the best listed moment when the video was not opened from a hit', () => {
    expect(momentToOpenAt(null, 3)).toBe(3);
    expect(momentToOpenAt(null, null)).toBeNull();
  });
});

import { describe, expect, it } from 'vitest';
import { markCount } from './stackLabels';

const counts = { pick: 4, reject: 100, pick_capped: false, reject_capped: true };

describe('markCount', () => {
  it('adds both kinds and is capped when either is', () => {
    expect(markCount(counts, 'both')).toEqual({ n: 104, capped: true });
  });
  it('counts only the chosen kind and its own cap', () => {
    expect(markCount(counts, 'pick')).toEqual({ n: 4, capped: false });
    expect(markCount(counts, 'reject')).toEqual({ n: 100, capped: true });
  });
});

import { describe, expect, it } from 'vitest';
import { allowedChoices } from './zipChoices';

describe('allowedChoices', () => {
  it('offers all three where positions are stored as read', () => {
    expect(allowedChoices('store').map((c) => c.value)).toEqual([
      'keep',
      'coarse',
      'drop',
    ]);
  });

  it('never offers more than the policy keeps', () => {
    expect(allowedChoices('store_coarse').map((c) => c.value)).toEqual([
      'coarse',
      'drop',
    ]);
    expect(allowedChoices('drop').map((c) => c.value)).toEqual(['drop']);
  });
});

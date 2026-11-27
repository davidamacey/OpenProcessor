import { describe, expect, it } from 'vitest';
import { birthText } from '$lib/components/library/people/birthText';

describe('birthText', () => {
  it('writes the date and the served age', () => {
    expect(birthText({ day: 12, month: 3, year: 2020 }, 3)).toBe(
      '12 March 2020, 3 years old',
    );
    expect(birthText({ day: 1, month: 1, year: 2025 }, 1)).toBe(
      '1 January 2025, 1 year old',
    );
  });
  it('has no age without one, and no year without one', () => {
    expect(birthText({ day: 29, month: 2, year: null }, null)).toBe('29 February');
  });
  it('reads an empty date as the offer to add one', () => {
    expect(birthText({ day: null, month: null, year: null }, null)).toBe(
      'Add birth date',
    );
  });
});

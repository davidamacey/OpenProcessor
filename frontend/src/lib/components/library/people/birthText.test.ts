import { describe, expect, it } from 'vitest';
import { birthButtonLabel, birthText } from '$lib/components/library/people/birthText';

describe('birthText', () => {
  it('writes the date and the served age', () => {
    expect(birthText({ day: 12, month: 3, year: 2020 }, 3, 'en-US')).toBe(
      'Mar 12, 2020, 3 years old',
    );
    expect(birthText({ day: 1, month: 1, year: 2025 }, 1, 'en-US')).toBe(
      'Jan 1, 2025, 1 year old',
    );
  });
  it('follows the locale instead of a fixed order and language', () => {
    expect(birthText({ day: 12, month: 3, year: 2020 }, null, 'en-GB')).toBe(
      '12 Mar 2020',
    );
    expect(birthText({ day: 12, month: 3, year: 2020 }, null, 'de-DE')).toBe(
      '12.03.2020',
    );
  });
  it('has no age without one, and no year without one', () => {
    expect(birthText({ day: 29, month: 2, year: null }, null, 'en-US')).toBe(
      'February 29',
    );
  });

  it('puts a word before the date on the button that changes it', () => {
    expect(birthButtonLabel({ day: 12, month: 3, year: 2020 }, 3, 'en-US')).toBe(
      'Born Mar 12, 2020, 3 years old',
    );
  });
});

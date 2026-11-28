import { describe, expect, it } from 'vitest';
import {
  formatCount,
  formatTotal,
  pluralOrUnknown,
  pluralTotal,
  shownOfTotal,
} from './count';

describe('formatCount', () => {
  it('renders null as an em dash, not 0', () => {
    expect(formatCount(null)).toBe('—');
  });

  it('renders undefined as an em dash', () => {
    expect(formatCount(undefined)).toBe('—');
  });

  it('renders 0 as "0", not an em dash — a real zero is not unknown', () => {
    expect(formatCount(0)).toBe('0');
  });

  it('formats a real count with locale grouping', () => {
    expect(formatCount(1234)).toBe('1,234');
  });
});

describe('formatTotal', () => {
  it('formats an exact total with grouping', () => {
    expect(formatTotal(1204, false, false)).toBe('1,204');
  });

  it('marks a capped total with a plus', () => {
    expect(formatTotal(10000, true, false)).toBe('10,000+');
  });

  it('says "many" when the count did not finish, whatever the number', () => {
    expect(formatTotal(0, false, true)).toBe('many');
  });
});

describe('pluralTotal', () => {
  it('words an exact, a single and a capped total', () => {
    expect(pluralTotal(1204, false, 'photo')).toBe('1,204 photos');
    expect(pluralTotal(1, false, 'photo')).toBe('1 photo');
    expect(pluralTotal(10000, true, 'photo')).toBe('10,000+ photos');
  });
});

describe('pluralOrUnknown', () => {
  it('says an unknown count with a dash, never as 0', () => {
    expect(pluralOrUnknown(0, false, true, 'photo')).toBe('— photos');
  });

  it('is the exact, capped or single count otherwise', () => {
    expect(pluralOrUnknown(31, false, false, 'photo')).toBe('31 photos');
    expect(pluralOrUnknown(10000, true, false, 'photo')).toBe('10,000+ photos');
    expect(pluralOrUnknown(1, false, false, 'photo')).toBe('1 photo');
  });
});

describe('shownOfTotal', () => {
  it('says how many of the whole list are on screen', () => {
    expect(shownOfTotal(48, 268, false, false)).toBe('48 of 268');
    expect(shownOfTotal(1500, 12000, false, false)).toBe('1,500 of 12,000');
  });

  it('marks a capped total and leaves an uncounted one out', () => {
    expect(shownOfTotal(48, 10000, true, false)).toBe('48 of 10,000+');
    expect(shownOfTotal(48, 0, false, true)).toBe('48');
  });
});

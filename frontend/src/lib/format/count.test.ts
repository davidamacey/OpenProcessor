import { describe, expect, it } from 'vitest';
import { formatCount, formatTotal, pluralTotal } from './count';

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

import { describe, expect, it } from 'vitest';
import {
  formatDay,
  formatDayRange,
  formatInstant,
  formatMonth,
  formatMonthDay,
} from './date';

describe('formatInstant', () => {
  it('writes an instant in the given locale and zone, not ISO', () => {
    expect(formatInstant('2026-09-24T21:13:41.995236+00:00', 'en-US', 'UTC')).toBe(
      'Sep 24, 2026, 9:13 PM',
    );
    expect(formatInstant('2026-09-24T21:13:41+00:00', 'de-DE', 'UTC')).toBe(
      '24.09.2026, 21:13',
    );
  });

  it('moves the instant into the asked zone', () => {
    expect(formatInstant('2026-09-24T23:13:41-02:00', 'en-US', 'UTC')).toBe(
      'Sep 25, 2026, 1:13 AM',
    );
  });

  it('renders a dash for a missing value and the raw text when unparseable', () => {
    expect(formatInstant(null)).toBe('—');
    expect(formatInstant('yesterday')).toBe('yesterday');
  });
});

describe('formatMonth and formatMonthDay', () => {
  it('name a month, and a day of an unknown year, in the given locale', () => {
    expect(formatMonth(3, 'en-US')).toBe('March');
    expect(formatMonth(3, 'de-DE')).toBe('März');
    expect(formatMonthDay(2, 29, 'en-US')).toBe('February 29');
    expect(formatMonthDay(2, 29, 'en-GB')).toBe('29 February');
  });
});

describe('formatDay', () => {
  it('follows the locale instead of a fixed US order', () => {
    expect(formatDay('2026-04-29', 'en-US')).toBe('Apr 29, 2026');
    expect(formatDay('2026-04-29', 'en-GB')).toBe('29 Apr 2026');
  });

  it('never rolls a calendar day back, in any time zone', () => {
    const was = process.env.TZ;
    try {
      process.env.TZ = 'America/Los_Angeles';
      expect(formatDay('2026-04-29', 'en-US')).toBe('Apr 29, 2026');
    } finally {
      if (was === undefined) delete process.env.TZ;
      else process.env.TZ = was;
    }
  });

  it('formats a full instant by its day', () => {
    expect(formatDay('2026-04-29T12:00:00Z', 'en-US')).toMatch(/^Apr 2[89], 2026$/);
  });

  it('returns an em dash for empty and garbage input', () => {
    expect(formatDay(null)).toBe('—');
    expect(formatDay(undefined)).toBe('—');
    expect(formatDay('')).toBe('—');
    expect(formatDay('not-a-date')).toBe('—');
  });
});

// ICU puts thin spaces around the range dash; the test reads them as plain spaces.
const plain = (text: string): string => text.replace(/\s+/g, ' ');

describe('formatDayRange', () => {
  it('writes a span once, in the locale', () => {
    expect(plain(formatDayRange('2026-11-24', '2026-11-30', 'en-US'))).toBe(
      'Nov 24 – 30, 2026',
    );
    expect(plain(formatDayRange('2026-11-24', '2027-01-02', 'en-US'))).toBe(
      'Nov 24, 2026 – Jan 2, 2027',
    );
  });

  it('is one day when both ends are the same or the end is missing', () => {
    expect(formatDayRange('2026-11-24', '2026-11-24', 'en-US')).toBe('Nov 24, 2026');
    expect(formatDayRange('2026-11-24', null, 'en-US')).toBe('Nov 24, 2026');
  });

  it('returns an em dash without a start', () => {
    expect(formatDayRange(null, '2026-11-24')).toBe('—');
  });
});

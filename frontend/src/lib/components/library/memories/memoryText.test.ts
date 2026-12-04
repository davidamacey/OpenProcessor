import { describe, expect, it } from 'vitest';
import { memoryLine } from './memoryText';

describe('memoryLine', () => {
  it('puts the served subtitle before the dates and the count', () => {
    const line = memoryLine({
      subtitle: 'Photos from 2020 and 2022',
      recurring: false,
      period_start: '2022-11-24',
      period_end: '2022-11-30',
      photo_count: 27,
    });
    expect(line.startsWith('Photos from 2020 and 2022, ')).toBe(true);
    expect(line.endsWith(', 27\u00a0photos')).toBe(true);
  });

  it('is the dates and the count when there is no subtitle', () => {
    const line = memoryLine({
      subtitle: null,
      recurring: false,
      period_start: '2022-11-24',
      period_end: '2022-11-24',
      photo_count: 1,
    });
    expect(line.endsWith(', 1\u00a0photo')).toBe(true);
    expect(line).not.toContain('null');
  });

  it("prints a recurring memory's period without a year", () => {
    const line = memoryLine({
      subtitle: 'Photos from 2020 and 2024',
      recurring: true,
      period_start: '2020-09-10',
      period_end: '2024-09-13',
      photo_count: 40,
    });
    expect(line).toMatch(
      /^Photos from 2020 and 2024, Sep 10\s?[–-]\s?13, 40\u00a0photos$/,
    );
  });

  it('leaves the dates out when the title already names them', () => {
    const base = {
      subtitle: null,
      recurring: false,
      period_start: '2020-12-22',
      period_end: '2020-12-22',
      photo_count: 24,
    };
    expect(memoryLine({ ...base, title: 'December 22, 2020' })).toBe('24 photos');
    expect(memoryLine({ ...base, title: 'Salt air' })).toContain('Dec 22, 2020');
    expect(
      memoryLine({ ...base, title: 'Trip, December 2020', subtitle: '5 days' }),
    ).toContain('5 days, ');
  });
});

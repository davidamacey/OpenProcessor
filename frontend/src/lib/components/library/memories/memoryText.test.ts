import { describe, expect, it } from 'vitest';
import { memoryLine } from './memoryText';

describe('memoryLine', () => {
  it('puts the served subtitle before the dates and the count', () => {
    const line = memoryLine({
      subtitle: 'Photos from 2020 and 2022',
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
      period_start: '2022-11-24',
      period_end: '2022-11-24',
      photo_count: 1,
    });
    expect(line.endsWith(', 1\u00a0photo')).toBe(true);
    expect(line).not.toContain('null');
  });
});

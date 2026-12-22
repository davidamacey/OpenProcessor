import { describe, expect, it } from 'vitest';
import { formatBytes, formatMib } from './bytes';

describe('formatBytes', () => {
  it('counts in thousands (decimal), the unit the served sentences use', () => {
    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(999)).toBe('999 B');
    expect(formatBytes(1000)).toBe('1.0 KB');
    expect(formatBytes(1_500_000)).toBe('1.5 MB');
    expect(formatBytes(3_000_000_000)).toBe('3.0 GB');
    expect(formatBytes(2 * 1000 ** 4)).toBe('2.0 TB');
    expect(formatBytes(5000 * 1000 ** 4)).toBe('5000.0 TB');
  });

  it('agrees with the sizes the server writes: 3 GB of bytes reads 3.0 GB, never 2.8 GB', () => {
    expect(formatBytes(3 * 1000 ** 3)).toBe('3.0 GB');
    expect(formatBytes(410 * 1000 ** 2)).toBe('410.0 MB');
    expect(formatBytes(504_000_000)).toBe('504.0 MB');
  });

  it('moves up a unit when rounding would print 1000.0 of the smaller one', () => {
    expect(formatBytes(999_950)).toBe('1.0 MB');
    expect(formatBytes(999_949)).toBe('999.9 KB');
  });

  it('prints an em dash for a value that is not served', () => {
    expect(formatBytes(null)).toBe('—');
    expect(formatBytes(undefined)).toBe('—');
  });
});

describe('formatMib', () => {
  it('words card memory as the server words a model: MiB, then GB of 1024', () => {
    expect(formatMib(0)).toBe('0 MiB');
    expect(formatMib(1023)).toBe('1023 MiB');
    expect(formatMib(1024)).toBe('1.0 GB');
    expect(formatMib(12288)).toBe('12.0 GB');
  });

  it('never prints 0 for a figure that is not known', () => {
    expect(formatMib(null)).toBe('not known');
  });
});

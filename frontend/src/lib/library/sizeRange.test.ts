import { describe, expect, it } from 'vitest';
import { bytesToMegabytes, megabytesToBytes } from '$lib/library/sizeRange';

describe('a file size typed in megabytes', () => {
  it('is the number of bytes the filter takes', () => {
    expect(megabytesToBytes('1')).toBe(1_000_000);
    expect(megabytesToBytes(' 2.5 ')).toBe(2_500_000);
    expect(megabytesToBytes('0')).toBe(0);
  });

  it('is nothing when the box is empty', () => {
    expect(megabytesToBytes('')).toBeNull();
    expect(megabytesToBytes('   ')).toBeNull();
  });

  it('is refused when it is not a number of megabytes of zero or more', () => {
    for (const bad of ['abc', '-3', '1e3', '1,5', 'NaN', 'Infinity']) {
      expect(megabytesToBytes(bad), bad).toBe('invalid');
    }
  });

  it('shows the bytes of the address back as megabytes, without a trailing zero', () => {
    expect(bytesToMegabytes(1_000_000)).toBe('1');
    expect(bytesToMegabytes(2_500_000)).toBe('2.5');
    expect(bytesToMegabytes(null)).toBe('');
  });
});

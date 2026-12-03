import { describe, expect, it } from 'vitest';
import { keyFromHash } from './linkAddress';

describe('the link address', () => {
  it('reads the key after the #', () => {
    expect(keyFromHash('#abc-DEF_123')).toBe('abc-DEF_123');
    expect(keyFromHash('abc')).toBe('abc');
  });

  it('has no key in an empty or blank fragment', () => {
    expect(keyFromHash('')).toBeNull();
    expect(keyFromHash('#')).toBeNull();
    expect(keyFromHash('#  ')).toBeNull();
  });
});

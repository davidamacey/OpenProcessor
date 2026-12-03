import { describe, expect, it } from 'vitest';
import { keyFromHash, visitPath } from './linkAddress';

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

  it('the visit address names the link id and never a key', () => {
    expect(visitPath('c4d9e2b7')).toBe('/s/l/c4d9e2b7');
    expect(visitPath('a/b')).toBe('/s/l/a%2Fb');
  });
});

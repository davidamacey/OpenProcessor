import { describe, expect, it } from 'vitest';
import { middleTruncate } from '$lib/format/middleTruncate';

describe('middleTruncate', () => {
  it('leaves a name that fits alone', () => {
    expect(middleTruncate('Fujifilm X-T3', 28)).toBe('Fujifilm X-T3');
  });

  it('cuts a long name in the middle, never longer than the limit', () => {
    const out = middleTruncate('Canon EOS R5 Mark II (Body only, kit)', 20);
    expect(out).toHaveLength(20);
    expect(out.startsWith('Canon EOS')).toBe(true);
    expect(out.endsWith('kit)')).toBe(true);
    expect(out).toContain('…');
  });
});

import { describe, expect, it } from 'vitest';
import { safeReturnTo } from './safeReturn';

describe('safeReturnTo', () => {
  it('keeps a path of this app, query included', () => {
    expect(safeReturnTo('/p/default/dashboard?tab=a')).toBe('/p/default/dashboard?tab=a');
  });
  it.each([
    null,
    '',
    'https://evil.test/',
    '//evil.test',
    '/\\evil.test',
    'javascript:1',
  ])('sends %s to the start page', (raw) => {
    expect(safeReturnTo(raw)).toBe('/');
  });
});

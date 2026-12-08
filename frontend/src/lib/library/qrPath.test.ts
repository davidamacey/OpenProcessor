import { describe, expect, it } from 'vitest';
import { modulesPath } from '$lib/library/qrPath';

describe('modulesPath', () => {
  it('joins a run of dark modules into one rectangle per row', () => {
    // 3 x 3: row 0 dark dark light, row 1 light light dark, row 2 all light.
    const dark = [1, 1, 0, 0, 0, 1, 0, 0, 0];
    expect(modulesPath(3, dark)).toBe('M0 0h2v1h-2zM2 1h1v1h-1z');
  });

  it('draws nothing for an empty matrix', () => {
    expect(modulesPath(2, [0, 0, 0, 0])).toBe('');
  });

  it('does not run a row into the next one', () => {
    expect(modulesPath(2, [0, 1, 1, 0])).toBe('M1 0h1v1h-1zM0 1h1v1h-1z');
  });
});

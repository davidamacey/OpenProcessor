import { describe, expect, it } from 'vitest';
import { CHECK_SHOWN_ON_REACH, checkClass } from '$lib/library/selectCheck';

describe('the select check', () => {
  it('is the accent when selected and a dark-backed ring when not', () => {
    expect(checkClass(true)).toContain('bg-accent');
    expect(checkClass(false)).toContain('bg-black/50');
  });

  it('keeps a backing at least half black, which holds the white ring above 3:1 on white', () => {
    const alpha = Number(/bg-black\/(\d+)/.exec(checkClass(false))?.[1]);
    expect(alpha).toBeGreaterThanOrEqual(50);
  });

  it('shows on hover, on focus within the tile and where there is no hover', () => {
    for (const reach of [
      'group-hover:opacity-100',
      'group-focus-within:opacity-100',
      '[@media(hover:none)]:opacity-100',
    ])
      expect(CHECK_SHOWN_ON_REACH).toContain(reach);
  });
});

import { describe, expect, it } from 'vitest';
import type { PhotoTextLine } from '$contracts/ts/libraryWire';
import {
  copiedText,
  lineStyle,
  nextActive,
} from '$lib/components/library/viewer/textLines';

const line = (seq: number, text: string, box = [0.1, 0.2, 0.5, 0.3]): PhotoTextLine => ({
  seq,
  text,
  box,
  polygon: null,
  score: 0.9,
});

describe('copiedText', () => {
  it('joins the picked lines in reading order, one per line', () => {
    const lines = [line(0, 'Rua Augusta 24'), line(1, 'Lisboa'), line(2, 'Tel 21')];
    expect(copiedText(lines, new Set([2, 0]))).toEqual({
      text: 'Rua Augusta 24\nTel 21',
      count: 2,
    });
  });

  it('copies the one active line when none is picked', () => {
    const lines = [line(0, 'a'), line(1, 'b')];
    expect(copiedText(lines, new Set(), 1)).toEqual({ text: 'b', count: 1 });
  });

  it('copies nothing when nothing is picked and no line is active', () => {
    expect(copiedText([line(0, 'a')], new Set())).toEqual({ text: '', count: 0 });
  });
});

describe('nextActive', () => {
  it('moves one line and stops at the ends', () => {
    expect(nextActive(null, 3, 1)).toBe(0);
    expect(nextActive(0, 3, 1)).toBe(1);
    expect(nextActive(2, 3, 1)).toBe(2);
    expect(nextActive(0, 3, -1)).toBe(0);
    expect(nextActive(null, 0, 1)).toBeNull();
  });
});

describe('lineStyle', () => {
  it('places the served box in percent of the picture', () => {
    expect(lineStyle(line(0, 'x', [0.1, 0.2, 0.5, 0.3]), 500)).toMatchObject({
      left: '10%',
      top: '20%',
      width: '40%',
      height: '10%',
    });
  });

  it('sizes the glyphs to the height of the box in pixels', () => {
    expect(lineStyle(line(0, 'x', [0, 0, 1, 0.1]), 500)['font-size']).toBe('45px');
  });
});

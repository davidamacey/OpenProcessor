import { describe, expect, it } from 'vitest';
import {
  FILMSTRIP_GAP,
  FILMSTRIP_TILE,
  reachForCount,
  stripPadding,
  tilesThatFit,
} from '$lib/library/filmstripWindow';

const STEP = FILMSTRIP_TILE + FILMSTRIP_GAP;

describe('tilesThatFit', () => {
  it('fills a wide strip with as many tiles as fit, an odd number so one is centered', () => {
    // 12 tiles fit in 12 * STEP - GAP; the odd count below it is 11
    expect(tilesThatFit(12 * STEP - FILMSTRIP_GAP)).toBe(11);
    expect(tilesThatFit(11 * STEP - FILMSTRIP_GAP)).toBe(11);
    expect(tilesThatFit(11 * STEP - FILMSTRIP_GAP - 1)).toBe(9);
  });

  it('keeps a narrow strip centered on the current tile', () => {
    expect(tilesThatFit(330)).toBe(3);
    expect(tilesThatFit(3 * STEP - FILMSTRIP_GAP)).toBe(3);
  });

  it('is at least the current tile alone', () => {
    expect(tilesThatFit(0)).toBe(1);
    expect(tilesThatFit(40)).toBe(1);
  });
});

describe('reachForCount', () => {
  it('is the neighbors each side of the center', () => {
    expect(reachForCount(1)).toBe(0);
    expect(reachForCount(3)).toBe(1);
    expect(reachForCount(11)).toBe(5);
  });
});

describe('stripPadding', () => {
  it('needs none when the list has the full reach on both sides', () => {
    expect(stripPadding(5, 5, 5)).toEqual({ start: 0, end: 0 });
  });

  it('pads the start when the photo is the first, so it stays centered', () => {
    expect(stripPadding(0, 5, 5)).toEqual({ start: 5, end: 0 });
  });

  it('pads the end when the photo is the last', () => {
    expect(stripPadding(5, 0, 5)).toEqual({ start: 0, end: 5 });
  });

  it('pads both sides when the list is shorter than the strip', () => {
    expect(stripPadding(1, 2, 5)).toEqual({ start: 4, end: 3 });
  });

  it('pads nothing for a side that holds more than the reach', () => {
    expect(stripPadding(9, 9, 5)).toEqual({ start: 0, end: 0 });
  });
});

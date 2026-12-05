import { describe, expect, it } from 'vitest';
import { gridPack, listPack, rowOfItem } from './pack';

const items = (n: number) => Array.from({ length: n }, (_, i) => i);

describe('listPack', () => {
  it('makes one row per item', () => {
    expect(listPack(items(3))).toEqual([
      { start: 0, end: 1 },
      { start: 1, end: 2 },
      { start: 2, end: 3 },
    ]);
  });
});

describe('gridPack', () => {
  const pack = gridPack<number>({ min: 150, gap: 10 });

  it('fits as many columns as the measured width holds', () => {
    // 4 columns need 4 * 150 + 3 * 10 = 630; 5 need 790.
    expect(pack(items(9), 630).map((r) => r.columns)).toEqual([4, 4, 4]);
    expect(pack(items(9), 789)[0]!.columns).toBe(4);
    expect(pack(items(9), 790)[0]!.columns).toBe(5);
  });

  it('packs items into rows in order, the last row part full', () => {
    expect(pack(items(9), 630).map((r) => [r.start, r.end])).toEqual([
      [0, 4],
      [4, 8],
      [8, 9],
    ]);
  });

  it('keeps one column on a width narrower than one tile', () => {
    expect(pack(items(2), 90).map((r) => [r.start, r.end, r.columns])).toEqual([
      [0, 1, 1],
      [1, 2, 1],
    ]);
  });

  it('puts a full-width item on a row of its own and starts the next row after it', () => {
    const withHeadings = gridPack<number>({
      min: 150,
      gap: 10,
      full: (n) => n % 5 === 0,
    });
    expect(withHeadings(items(8), 630).map((r) => [r.start, r.end, r.columns])).toEqual([
      [0, 1, 1],
      [1, 5, 4],
      [5, 6, 1],
      [6, 8, 4],
    ]);
  });

  it('has no rows for no items', () => {
    expect(pack([], 630)).toEqual([]);
  });
});

describe('rowOfItem', () => {
  const rows = gridPack<number>({ min: 150, gap: 10 })(items(9), 630);
  it('finds the row that holds an item', () => {
    expect([0, 3, 4, 7, 8].map((i) => rowOfItem(rows, i))).toEqual([0, 0, 1, 1, 2]);
  });
  it('is -1 for an item no row holds', () => {
    expect(rowOfItem(rows, 9)).toBe(-1);
    expect(rowOfItem([], 0)).toBe(-1);
  });
});

import { describe, expect, it } from 'vitest';
import { justifiedPack } from './justifiedPack';
import { TILE_GAP } from './timelineLayout';

const photos = Array.from({ length: 40 }, (_, i) => ({
  aspect: i % 3 === 0 ? 0.75 : 1.5,
}));

describe('justifiedPack', () => {
  const rows = justifiedPack<{ aspect: number }>(
    (p) => p.aspect,
    (base) => base,
  )(photos, 1000);

  it('covers every photo once, in order', () => {
    expect(rows[0]!.start).toBe(0);
    expect(rows.at(-1)!.end).toBe(photos.length);
    for (let i = 1; i < rows.length; i++) expect(rows[i]!.start).toBe(rows[i - 1]!.end);
    expect(rows.length).toBeGreaterThan(1);
  });

  it('gives every row its height and a box per photo, placed inside the row', () => {
    for (const row of rows) {
      expect(row.boxes).toHaveLength(row.end - row.start);
      expect(row.height).toBeGreaterThan(0);
      for (const box of row.boxes!) {
        expect(box.top).toBe(0);
        expect(box.height).toBe(row.height);
        expect(box.left + box.width).toBeLessThanOrEqual(1000 + 0.5);
      }
    }
  });

  it('is the timeline layout cut into its rows', () => {
    // One row's boxes end where the next row starts, a gap apart in the whole layout.
    expect(TILE_GAP).toBeGreaterThan(0);
    const widths = rows[0]!.boxes!.map((b) => b.width);
    expect(
      widths.reduce((a, b) => a + b, 0) + TILE_GAP * (widths.length - 1),
    ).toBeCloseTo(1000, 0);
  });

  it('has no rows for no photos', () => {
    expect(
      justifiedPack<{ aspect: number }>(
        (p) => p.aspect,
        (base) => base,
      )([], 1000),
    ).toEqual([]);
  });
});

describe('justifiedPack at another tile size', () => {
  const pack = (scale: number) =>
    justifiedPack<{ aspect: number }>(
      (p) => p.aspect,
      (base) => base * scale,
    )(photos, 1000);

  it('aims at the scaled row height: bigger tiles make taller rows holding fewer photos', () => {
    const small = pack(0.6);
    const normal = pack(1);
    const large = pack(1.9);
    const mean = (rows: ReturnType<typeof pack>) =>
      rows.reduce((a, r) => a + r.height!, 0) / rows.length;
    expect(mean(small)).toBeLessThan(mean(normal));
    expect(mean(normal)).toBeLessThan(mean(large));
    expect(small.length).toBeLessThan(normal.length);
    expect(normal.length).toBeLessThan(large.length);
  });

  it('still covers every photo once at every size', () => {
    for (const scale of [0.6, 0.8, 1, 1.4, 1.9]) {
      const rows = pack(scale);
      expect(rows[0]!.start).toBe(0);
      expect(rows.at(-1)!.end).toBe(photos.length);
    }
  });
});

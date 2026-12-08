import { describe, expect, it } from 'vitest';
import { nearestInRow, neighbourId } from '$lib/library/gridKeys';

const t = (id: string, top: number, left: number, width = 100) => ({
  id,
  top,
  left,
  width,
  height: 100,
});

describe('moving the focus in the photo grid', () => {
  it('walks the served order left and right, and stops at the ends', () => {
    expect(neighbourId(['a', 'b', 'c'], 'b', 1)).toBe('c');
    expect(neighbourId(['a', 'b', 'c'], 'b', -1)).toBe('a');
    expect(neighbourId(['a', 'b', 'c'], 'c', 1)).toBeNull();
    expect(neighbourId(['a'], 'x', 1)).toBeNull();
  });

  it('goes to the closest photo of the next row, not the one further down', () => {
    const tiles = [
      t('a', 0, 0),
      t('b', 0, 104),
      t('c', 104, 0, 150),
      t('d', 104, 154),
      t('e', 208, 104),
    ];
    expect(nearestInRow(tiles[1]!, tiles, 'down')).toBe('d');
    expect(nearestInRow(tiles[4]!, tiles, 'up')).toBe('d');
    expect(nearestInRow(tiles[0]!, tiles, 'up')).toBeNull();
  });
});

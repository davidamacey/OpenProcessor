import { describe, expect, it } from 'vitest';
import { frameTileStyle } from './frameTile';

const frame = {
  sheet_url: '/s/0.jpg',
  x: 160,
  y: 90,
  w: 160,
  h: 90,
  sheet_w: 1600,
  sheet_h: 900,
};

describe('frameTileStyle', () => {
  it('scales the sheet so one tile fills the box and moves it to the tile', () => {
    const css = frameTileStyle(frame, '/api/s/0.jpg');
    expect(css).toContain('background-image:url("/api/s/0.jpg")');
    expect(css).toContain('background-size:1000% 1000%');
    // one column of nine to the right of the first, one row of nine down: 1/9 of the room left over
    expect(css).toContain(
      `background-position:${(160 / 1440) * 100}% ${(90 / 810) * 100}%`,
    );
    expect(css).toContain('aspect-ratio:160 / 90');
  });

  it('puts a one-tile sheet at the origin instead of dividing by zero', () => {
    const css = frameTileStyle({ ...frame, x: 0, y: 0, sheet_w: 160, sheet_h: 90 }, '/s');
    expect(css).toContain('background-position:0% 0%');
  });
});

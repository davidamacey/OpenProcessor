/**
 * The drawing of a QR code: one square path for every dark module of the matrix the QR library
 * built. The library does the encoding (`qrMatrix.ts`); this only turns its module bits into SVG
 * path data, so the page draws the code with no markup injected and no canvas.
 */

/** Path data (one unit per module) for the dark modules of a `size` x `size` matrix, row by row. */
export function modulesPath(size: number, dark: ArrayLike<number>): string {
  const parts: string[] = [];
  for (let row = 0; row < size; row++) {
    let col = 0;
    while (col < size) {
      if (!dark[row * size + col]) {
        col++;
        continue;
      }
      const start = col;
      while (col < size && dark[row * size + col]) col++;
      parts.push(`M${start} ${row}h${col - start}v1h-${col - start}z`);
    }
  }
  return parts.join('');
}

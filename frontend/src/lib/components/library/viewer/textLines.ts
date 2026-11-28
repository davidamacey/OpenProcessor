/** The pure parts of the text layer: where a served line sits, which line the keys are on, and
 *  what a copy puts on the clipboard. */
import type { PhotoTextLine } from '$contracts/ts/libraryWire';

/** Glyphs are a little smaller than the box so the ascenders stay inside it. */
const GLYPH_OF_BOX = 0.9;

/** The CSS of one line: its served box in percent of the picture, glyphs sized to the box height
 *  in pixels (`pictureHeight`). */
export function lineStyle(
  line: PhotoTextLine,
  pictureHeight: number,
): Record<string, string> {
  const [x1, y1, x2, y2] = line.box;
  const pct = (v: number) => `${Number((v * 100).toFixed(4))}%`;
  return {
    left: pct(x1),
    top: pct(y1),
    width: pct(x2 - x1),
    height: pct(y2 - y1),
    'font-size': `${Math.round((y2 - y1) * pictureHeight * GLYPH_OF_BOX)}px`,
  };
}

/** The line the arrow keys move to: one step, never past either end. */
export function nextActive(
  current: number | null,
  count: number,
  step: 1 | -1,
): number | null {
  if (count === 0) return null;
  if (current === null) return step === 1 ? 0 : count - 1;
  return Math.min(count - 1, Math.max(0, current + step));
}

/** What Ctrl+C copies: the picked lines in reading order, one per line, or the active line alone
 *  when none is picked. */
export function copiedText(
  lines: PhotoTextLine[],
  picked: ReadonlySet<number>,
  active: number | null = null,
): { text: string; count: number } {
  const chosen =
    picked.size > 0
      ? lines.filter((l) => picked.has(l.seq))
      : active !== null && lines[active]
        ? [lines[active]]
        : [];
  return { text: chosen.map((l) => l.text).join('\n'), count: chosen.length };
}

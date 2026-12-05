/**
 * What the slideshow shows at a moment, read from the served timeline. Every start, length and
 * dissolve time is the server's; nothing here places a cut or re-times a shot. The only
 * arithmetic is the picture's own: where a photo sits so a motion rectangle fills the frame.
 */
import type {
  TimelineDocument,
  TimelineEndCard,
  TimelineMotion,
  TimelineTitleCard,
} from '$contracts/ts/libraryWire';

export type Layer =
  | { kind: 'title'; card: TimelineTitleCard; opacity: number; offset: number }
  | { kind: 'shot'; index: number; progress: number; opacity: number; offset: number }
  | {
      kind: 'split';
      /** The consecutive shots shown side by side, left to right. */
      indexes: number[];
      progress: number;
      opacity: number;
      offset: number;
    }
  | { kind: 'end'; card: TimelineEndCard; opacity: number };

/** A layer that can be moved sideways. */
type Movable = Exclude<Layer, { kind: 'end' }>;

/** The chapter's title standing over the picture, with its own fade. */
export interface ChapterCard {
  title: string;
  opacity: number;
}

/** The layers to draw, bottom first (a crossfade or a slide is two), and the chapter card, if one
 *  stands now. `offset` is a share of the frame's width, in percent, the layer is moved sideways. */
export interface Frame {
  layers: Layer[];
  chapterCard: ChapterCard | null;
}

/** How long a chapter card takes to fade in and out, at most; a short card fades for a third. */
const CARD_FADE_S = 0.3;

function endOfShots(doc: TimelineDocument): number {
  const last = Math.max(0, ...doc.items.map((s) => s.start_s + s.duration_s));
  return doc.items.length > 0 ? last : (doc.title_card?.duration_s ?? 0);
}

/** Seconds from the first frame to the last: the end of the last shot plus the end card. */
export function totalDuration(doc: TimelineDocument): number {
  return endOfShots(doc) + (doc.end_card?.duration_s ?? 0);
}

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));

/** The first and last item of the frame item `i` is part of: itself for a shot on its own, the run
 *  of cells for a shot that shares its frame. */
function frameOf(doc: TimelineDocument, i: number): [number, number] {
  const split = doc.items[i]!.split;
  if (!split) return [i, i];
  const first = i - split.slot;
  return [first, Math.min(first + split.of - 1, doc.items.length - 1)];
}

function chapterCardAt(
  doc: TimelineDocument,
  first: number,
  into: number,
): ChapterCard | null {
  const item = doc.items[first]!;
  const length = item.chapter_card_s;
  if (!item.chapter_title || !length || into >= length) return null;
  const ramp = Math.min(CARD_FADE_S, length / 3);
  return {
    title: item.chapter_title,
    opacity: clamp01(Math.min(into / ramp, (length - into) / ramp)),
  };
}

/**
 * What is on screen at `time`. Every start, length and transition time is the server's. Under
 * reduced motion a slide is a crossfade (the pictures themselves are held still by the stage).
 */
export function frameAt(doc: TimelineDocument, time: number, reduced = false): Frame {
  const t = Math.min(Math.max(0, time), totalDuration(doc));
  if (doc.end_card && t >= endOfShots(doc)) {
    return only([{ kind: 'end', card: doc.end_card, opacity: 1 }]);
  }
  const at = doc.items.findLastIndex((item) => item.start_s <= t);
  if (at < 0) return only(beforeFirstShot(doc));

  const [first, last] = frameOf(doc, at);
  const lead = doc.items[first]!;
  const into = t - lead.start_s;
  const end = doc.items[last]!.start_s + doc.items[last]!.duration_s;
  const progress = clamp01(into / (end - lead.start_s));
  const card = chapterCardAt(doc, first, into);

  const joining =
    lead.transition !== 'cut' && lead.transition_s > 0 && into < lead.transition_s;
  const under = joining ? layerBefore(doc, first) : [];
  if (under.length === 0) return only([unitOf(doc, first, progress, 1, 0)], card);

  const p = clamp01(into / lead.transition_s);
  if (lead.transition === 'slide' && !reduced) {
    return only(
      [
        { ...under[0]!, offset: -100 * p },
        unitOf(doc, first, progress, 1, 100 * (1 - p)),
      ],
      card,
    );
  }
  return only([...under, unitOf(doc, first, progress, p, 0)], card);
}

/** The title card, or the first shot standing still when the memory has none. */
function beforeFirstShot(doc: TimelineDocument): Layer[] {
  if (doc.title_card)
    return [{ kind: 'title', card: doc.title_card, opacity: 1, offset: 0 }];
  if (doc.items.length === 0) return [];
  return [{ kind: 'shot', index: 0, progress: 0, opacity: 1, offset: 0 }];
}

/** What a join at `first` leaves behind: the shot before it, or the title card for the first. */
function layerBefore(doc: TimelineDocument, first: number): Movable[] {
  if (first > 0) return [unitOf(doc, first - 1, 1, 1, 0)];
  return doc.title_card
    ? [{ kind: 'title', card: doc.title_card, opacity: 1, offset: 0 }]
    : [];
}

function only(layers: Layer[], chapterCard: ChapterCard | null = null): Frame {
  return { layers, chapterCard };
}

/** One layer for the shot at `index`: a single picture, or the whole shared frame it belongs to. */
function unitOf(
  doc: TimelineDocument,
  index: number,
  progress: number,
  opacity: number,
  offset: number,
): Movable {
  const split = doc.items[index]!.split;
  if (!split) return { kind: 'shot', index, progress, opacity, offset };
  const from = index - split.slot;
  const indexes = Array.from({ length: split.of }, (_, k) => from + k);
  return { kind: 'split', indexes, progress, opacity, offset };
}

/** How far a rectangle's shape may be from the output's before the photo is shown whole. */
const SHAPE_TOLERANCE = 0.02;

/**
 * A motion rectangle whose shape is not the output's cannot fill the frame without cutting the
 * photo wrongly: the render shows the whole photo on a blurred fill instead, and so does the
 * preview. `photoAspect` is width over height; unknown means whole.
 */
export function isWholePhoto(
  motion: TimelineMotion,
  outputAspect: number,
  photoAspect: number | null,
): boolean {
  if (photoAspect === null) return true;
  return [motion.from, motion.to].some(([x0, y0, x1, y1]) => {
    const shape = ((x1! - x0!) / (y1! - y0!)) * photoAspect;
    return Math.abs(shape / outputAspect - 1) > SHAPE_TOLERANCE;
  });
}

/** The transform that puts the rectangle `progress` of the way from the start to the end
 *  rectangle over the frame. It is for a picture as large as the frame, with its origin at the top
 *  left: the picture is scaled up by the rectangle's size and moved so the rectangle's corner
 *  lands on the frame's. Percentages of a translate are of the element itself, so they are shares
 *  of the frame. A transform runs on the compositor; the box does not change size or place. */
export function cropTransform(motion: TimelineMotion, progress: number): string {
  const [x0, y0, x1, y1] = motion.from.map(
    (a, i) => a + (motion.to[i]! - a) * progress,
  ) as [number, number, number, number];
  const w = x1 - x0;
  const h = y1 - y0;
  const n = (v: number) => Number(v.toFixed(5));
  return `translate(${n((-100 * x0) / w)}%, ${n((-100 * y0) / h)}%) scale(${n(1 / w)}, ${n(1 / h)})`;
}

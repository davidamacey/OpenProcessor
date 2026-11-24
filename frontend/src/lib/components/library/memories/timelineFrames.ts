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
  | { kind: 'title'; card: TimelineTitleCard; opacity: number }
  | { kind: 'shot'; index: number; progress: number; opacity: number }
  | { kind: 'end'; card: TimelineEndCard; opacity: number };

/** The layers to draw, bottom first; a dissolve is two. */
export interface Frame {
  layers: Layer[];
}

function endOfShots(doc: TimelineDocument): number {
  const last = Math.max(0, ...doc.items.map((s) => s.start_s + s.duration_s));
  return doc.items.length > 0 ? last : (doc.title_card?.duration_s ?? 0);
}

/** Seconds from the first frame to the last: the end of the last shot plus the end card. */
export function totalDuration(doc: TimelineDocument): number {
  return endOfShots(doc) + (doc.end_card?.duration_s ?? 0);
}

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));

export function frameAt(doc: TimelineDocument, time: number): Frame {
  const t = Math.min(Math.max(0, time), totalDuration(doc));
  const shotsEnd = endOfShots(doc);
  const title = doc.title_card;
  const titleLayer = (): Layer[] =>
    title ? [{ kind: 'title', card: title, opacity: 1 }] : [];

  if (doc.end_card && t >= shotsEnd) {
    return { layers: [{ kind: 'end', card: doc.end_card, opacity: 1 }] };
  }
  const items = doc.items;
  let at = -1;
  for (let i = 0; i < items.length; i++) {
    if (items[i]!.start_s <= t) at = i;
  }
  if (at < 0) {
    const first: Layer[] =
      items.length > 0 ? [{ kind: 'shot', index: 0, progress: 0, opacity: 1 }] : [];
    return { layers: title ? titleLayer() : first };
  }
  const s = items[at]!;
  const into = t - s.start_s;
  const progress = clamp01(into / s.duration_s);
  const shotLayer = (opacity: number): Layer => ({
    kind: 'shot',
    index: at,
    progress,
    opacity,
  });

  if (s.transition === 'dissolve' && s.transition_s > 0 && into < s.transition_s) {
    const under: Layer[] =
      at > 0 ? [{ kind: 'shot', index: at - 1, progress: 1, opacity: 1 }] : titleLayer();
    if (under.length > 0)
      return { layers: [...under, shotLayer(clamp01(into / s.transition_s))] };
  }
  return { layers: [shotLayer(1)] };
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

/** The picture's box inside the frame, in percent of the frame, so the rectangle `progress` of
 *  the way from the start to the end rectangle fills it. */
export function cropPlacement(
  motion: TimelineMotion,
  progress: number,
): { left: number; top: number; width: number; height: number } {
  const [x0, y0, x1, y1] = motion.from.map(
    (a, i) => a + (motion.to[i]! - a) * progress,
  ) as [number, number, number, number];
  const w = x1 - x0;
  const h = y1 - y0;
  return {
    left: 0 - (100 * x0) / w,
    top: 0 - (100 * y0) / h,
    width: 100 / w,
    height: 100 / h,
  };
}

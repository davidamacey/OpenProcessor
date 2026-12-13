/**
 * The maths of the deep-zoom viewer, kept apart from the OpenSeadragon wrapper so the viewer, the
 * compare panes and the editor's level choice share one set of rules and so each rule is tested
 * without a canvas.
 *
 * Two units are used. A *scale* is CSS pixels on the screen per pixel of the photo's own file: the
 * photo shows at its true size ("100%") when one photo pixel covers one device pixel, which is a
 * scale of `1 / devicePixelRatio`. A *viewport* is the part of the photo on screen as three
 * numbers that mean the same on every pane: the centre as a share of the photo's width and height,
 * and `rel`, the zoom relative to the fitted photo (1 is fit). Panes of different sizes and photos
 * of different sizes follow one viewport and show the same part of their own photo.
 */

/** The `max_dim` values of the editor's whole-frame levels (the backend's `EDITOR_LEVELS`). */
export const EDITOR_LEVELS = [1280, 2560, 4096, 8192];

/** The most the viewer magnifies, in device pixels per photo pixel (a pixel is then four across). */
export const MAX_DEVICE_ZOOM = 4;

export interface Size {
  width: number;
  height: number;
}

/** The part of a photo on screen: the centre as a share of the photo, and the zoom relative to fit. */
export interface Viewport {
  cx: number;
  cy: number;
  rel: number;
}

/** A box in the photo as shares of its width and height: x1, y1, x2, y2. */
export type NormBox = readonly [number, number, number, number];

/** Where the whole photo sits in its pane, in CSS pixels from the pane's top left. */
export interface PhotoRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

const MIN_DPR = 0.5;

function clamp(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value));
}

function dprOf(dpr: number): number {
  return Number.isFinite(dpr) && dpr >= MIN_DPR ? dpr : 1;
}

/** The scale at which the whole photo fits the pane. */
export function fitScale(photo: Size, stage: Size): number {
  if (photo.width <= 0 || photo.height <= 0 || stage.width <= 0 || stage.height <= 0)
    return 1;
  return Math.min(stage.width / photo.width, stage.height / photo.height);
}

/** The scale of true size: one photo pixel per device pixel. */
export function trueScale(dpr: number): number {
  return 1 / dprOf(dpr);
}

/** The largest scale: four device pixels per photo pixel, and never less than fit. */
export function maxScale(photo: Size, stage: Size, dpr: number): number {
  return Math.max(fitScale(photo, stage), MAX_DEVICE_ZOOM / dprOf(dpr));
}

/** The zoom of the whole viewport in OpenSeadragon's terms (1: the photo's width fills the pane) for a scale. */
export function osdZoom(scale: number, photo: Size, stage: Size): number {
  return (scale * photo.width) / stage.width;
}

/** The scale an OpenSeadragon zoom stands for (the inverse of {@link osdZoom}). */
export function scaleOfOsdZoom(zoom: number, photo: Size, stage: Size): number {
  return (zoom * stage.width) / photo.width;
}

/** The viewport of a centre and a scale, the zoom taken relative to fit. */
export function toViewport(
  cx: number,
  cy: number,
  scale: number,
  photo: Size,
  stage: Size,
): Viewport {
  return { cx, cy, rel: scale / fitScale(photo, stage) };
}

/** The scale of a viewport on this photo and pane. */
export function scaleOf(vp: Viewport, photo: Size, stage: Size): number {
  return vp.rel * fitScale(photo, stage);
}

/**
 * Keeps a viewport legal: no zoom out past fit, none past {@link MAX_DEVICE_ZOOM}, and the photo
 * always covers the pane along any axis where it is larger than the pane (along a smaller axis the
 * photo is centred).
 */
export function clampViewport(
  vp: Viewport,
  photo: Size,
  stage: Size,
  dpr: number,
): Viewport {
  const fit = fitScale(photo, stage);
  const scale = clamp(vp.rel * fit, fit, maxScale(photo, stage, dpr));
  const halfW = stage.width / (2 * scale * photo.width);
  const halfH = stage.height / (2 * scale * photo.height);
  return {
    cx: halfW >= 0.5 ? 0.5 : clamp(vp.cx, halfW, 1 - halfW),
    cy: halfH >= 0.5 ? 0.5 : clamp(vp.cy, halfH, 1 - halfH),
    rel: scale / fit,
  };
}

/** The whole photo in the pane: the viewport "Fit" goes to. */
export const FIT: Viewport = { cx: 0.5, cy: 0.5, rel: 1 };

/** True size ("100%") centred on a point of the photo, kept inside the photo. */
export function trueSizeAt(
  cx: number,
  cy: number,
  photo: Size,
  stage: Size,
  dpr: number,
): Viewport {
  const rel = trueScale(dpr) / fitScale(photo, stage);
  return clampViewport({ cx, cy, rel }, photo, stage, dpr);
}

/** True size centred on a served focus target. */
export function focusViewport(
  box: NormBox,
  photo: Size,
  stage: Size,
  dpr: number,
): Viewport {
  return trueSizeAt((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, photo, stage, dpr);
}

/** The target after `index`, wrapping round; -1 (none chosen yet) gives the first. */
export function nextTarget(index: number, count: number): number {
  return count <= 0 ? -1 : (index + 1) % count;
}

/** The zoom in the toolbar: percent of true size, so 100 is one photo pixel per device pixel. */
export function percentOfTrueSize(scale: number, dpr: number): number {
  return Math.round(scale * dprOf(dpr) * 100);
}

/** A viewport zoomed by `factor` about the pane's centre, kept legal. */
export function zoomedBy(
  vp: Viewport,
  factor: number,
  photo: Size,
  stage: Size,
  dpr: number,
): Viewport {
  return clampViewport({ ...vp, rel: vp.rel * factor }, photo, stage, dpr);
}

/** The photo's rectangle in the pane for a viewport: what a layer drawn in photo coordinates follows. */
export function photoRect(vp: Viewport, photo: Size, stage: Size): PhotoRect {
  const scale = scaleOf(vp, photo, stage);
  const width = photo.width * scale;
  const height = photo.height * scale;
  return {
    left: stage.width / 2 - vp.cx * width,
    top: stage.height / 2 - vp.cy * height,
    width,
    height,
  };
}

/** How the panes of a compare follow each other. */
export type CompareMode = 'synced' | 'subject';

/**
 * The viewport a pane takes when another pane moved to `source`: the same viewport in synced mode,
 * none in subject mode (each pane keeps its own subject at true size).
 */
export function followed(source: Viewport, mode: CompareMode): Viewport | null {
  return mode === 'synced' ? source : null;
}

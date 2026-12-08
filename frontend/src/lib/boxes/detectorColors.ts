/**
 * The colour a photo's detector is drawn in, on its chip and on its boxes, so a chip can be
 * matched to its boxes. The colour is presentational only: which detectors a photo has, their
 * order and their names are the served `detectors`; a detector takes the colour of its place in
 * that list. Class strings are written out whole so the stylesheet generator finds them.
 */
import type { DetectorView, ImageBox } from '$lib/types_images';
import { detectorOf } from './detectorVisibility';

export interface DetectorColor {
  /** The ring around a box, outside its tone border. */
  ring: string;
  /** The edge of a box's label tag. */
  tag: string;
  /** A solid dot: a chip, an object row. */
  dot: string;
}

export const DETECTOR_COLORS: readonly DetectorColor[] = [
  { ring: 'outline-detector-1', tag: 'border-detector-1', dot: 'bg-detector-1' },
  { ring: 'outline-detector-2', tag: 'border-detector-2', dot: 'bg-detector-2' },
  { ring: 'outline-detector-3', tag: 'border-detector-3', dot: 'bg-detector-3' },
  { ring: 'outline-detector-4', tag: 'border-detector-4', dot: 'bg-detector-4' },
  { ring: 'outline-detector-5', tag: 'border-detector-5', dot: 'bg-detector-5' },
  { ring: 'outline-detector-6', tag: 'border-detector-6', dot: 'bg-detector-6' },
];

/** The colour of the served detector `id`; none for a photo with fewer than two detectors (there
 *  is nothing to tell apart) or an id the photo does not list. */
export function detectorColorById(
  detectors: DetectorView[],
  id: string | null,
): DetectorColor | null {
  if (detectors.length < 2 || id === null) return null;
  const i = detectors.findIndex((d) => d.id === id);
  return i === -1 ? null : DETECTOR_COLORS[i % DETECTOR_COLORS.length];
}

/** The colour of the detector that found `box`; none for a box with no stored origin. */
export function detectorColorOf(
  box: ImageBox,
  detectors: DetectorView[],
): DetectorColor | null {
  return detectorColorById(detectors, detectorOf(box, detectors)?.id ?? null);
}

/**
 * Which boxes a photo's overlay draws when the person has switched detectors off. A box names its
 * detector by name and version; the served `detectors` list gives that pair its one text `id`,
 * which is what the store keeps. Nothing here builds or splits an id.
 */
import type { DetectorView, ImageBox } from '$lib/types_images';

/** The served detector a box belongs to, or `null` for a box with no stored origin. */
export function detectorOf(
  box: ImageBox,
  detectors: DetectorView[],
): DetectorView | null {
  if (box.detector === null) return null;
  return (
    detectors.find(
      (d) => d.name === box.detector && d.version === box.detector_version,
    ) ?? null
  );
}

/** The boxes whose detector is not switched off; a box with no detector is never hidden. */
export function visibleBoxes(
  boxes: ImageBox[],
  detectors: DetectorView[],
  hiddenIds: ReadonlySet<string>,
): ImageBox[] {
  if (hiddenIds.size === 0) return boxes;
  return boxes.filter((b) => {
    const d = detectorOf(b, detectors);
    return d === null || !hiddenIds.has(d.id);
  });
}

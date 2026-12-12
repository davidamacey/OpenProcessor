/**
 * The pose skeleton of an item, drawn from the key points the server stores
 * (`[x, y, visibility]` triples, image-normalised like the mask outline). The 17-point COCO
 * layout is the one the pose models answer; the server serves the points, not the edges, so
 * the edge list is this read-only drawing constant. Any other point count draws its joints
 * only, never guessed edges.
 */
import type { OverlayShape } from '$lib/configTest/overlayShapes';

export const COCO_KEYPOINTS = 17;

/** A joint with a visibility below this is not drawn, nor the edges that touch it. */
const VISIBLE = 0.5;

/** COCO person skeleton, as pairs of joint indexes (nose, eyes, ears, shoulders, ... ankles). */
export const COCO_EDGES: readonly (readonly [number, number])[] = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

type Joint = [number, number];

/** The skeleton of one box's key points as one overlay shape; none without points. */
export function skeletonShapes(keypoints: number[][] | null | undefined): OverlayShape[] {
  if (!keypoints || keypoints.length === 0) return [];
  const seen = keypoints.map((k): Joint | null =>
    k.length >= 3 && k[2]! >= VISIBLE ? [k[0]!, k[1]!] : null,
  );
  const bones: [number, number, number, number][] = [];
  if (keypoints.length === COCO_KEYPOINTS) {
    for (const [a, b] of COCO_EDGES) {
      const p = seen[a];
      const q = seen[b];
      if (p && q) bones.push([p[0], p[1], q[0], q[1]]);
    }
  }
  return [
    {
      key: 'pose',
      kind: 'skeleton',
      dimmed: false,
      label: 'pose',
      title: 'pose',
      joints: seen.filter((j): j is Joint => j !== null),
      bones,
    },
  ];
}

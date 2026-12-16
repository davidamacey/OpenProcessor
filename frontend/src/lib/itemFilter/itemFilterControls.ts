/**
 * The shared item filter's controls, as specs `ServedFilterField` draws.
 * A route that serves its own `filter_specs` entry for a param (label,
 * options, bounds, help text) overrides the local one; the local specs are
 * the fallback for routes that serve none (`/clusters`, `/export`) and carry
 * only what the contract fixes: the enum value lists (`types_itemFilter`).
 */
import { humanizeId } from '$lib/humanizeId';
import type { ReviewFilterSpec } from '$lib/api_review';
import { EMBEDDING_STATES, ITEM_ORIGINS, REVIEW_STATUSES } from '$lib/types_itemFilter';

const opts = (values: readonly string[]) =>
  values.map((value) => ({ value, label: humanizeId(value) }));

const base = {
  options: [] as ReviewFilterSpec['options'],
  min: null,
  max: null,
  description: '',
  default: null,
  allows_unset: true,
};

const ITEM_FILTER_CONTROLS: ReviewFilterSpec[] = [
  { ...base, param: 'class_name', kind: 'class_names', label: 'Class' },
  { ...base, param: 'exclude_class_name', kind: 'class_names', label: 'Not class' },
  {
    ...base,
    param: 'conf_min',
    kind: 'number',
    label: 'Confidence from',
    min: 0,
    max: 1,
  },
  { ...base, param: 'conf_max', kind: 'number', label: 'to', min: 0, max: 1 },
  {
    ...base,
    param: 'min_area',
    kind: 'number',
    label: 'Area from',
    min: 0,
    max: 1,
    description: 'Fraction of the image the item covers.',
  },
  { ...base, param: 'max_area', kind: 'number', label: 'to', min: 0, max: 1 },
  {
    ...base,
    param: 'max_rank',
    kind: 'integer',
    label: 'Largest N per image',
    min: 1,
  },
  {
    ...base,
    param: 'origin',
    kind: 'multi_enum',
    label: 'Origin',
    options: opts(ITEM_ORIGINS),
  },
  {
    ...base,
    param: 'embedding_state',
    kind: 'multi_enum',
    label: 'Embedding',
    options: opts(EMBEDDING_STATES),
  },
  {
    ...base,
    param: 'review_status',
    kind: 'multi_enum',
    label: 'Review status',
    options: opts(REVIEW_STATUSES),
  },
  { ...base, param: 'taken_from', kind: 'date', label: 'Taken from' },
  { ...base, param: 'taken_to', kind: 'date', label: 'to' },
];

const CROPS_ONLY_CONTROLS: ReviewFilterSpec[] = [
  { ...base, param: 'open_vocab_set', kind: 'text', label: 'Open-vocabulary set' },
  { ...base, param: 'source_prompt', kind: 'text', label: 'Prompt' },
  {
    ...base,
    param: 'has_pose',
    kind: 'bool',
    label: 'Pose',
    description: 'Items with key points: the pose model found or joined them.',
  },
];

/** The params of the shared item filter (both lists above). */
export const ITEM_FILTER_PARAMS: ReadonlySet<string> = new Set(
  [...ITEM_FILTER_CONTROLS, ...CROPS_ONLY_CONTROLS].map((c) => c.param),
);

/**
 * Params the state carries whose spec only the server serves (box quality, and the faces
 * inside a box of a project that stores them): drawn when the route serves them, never
 * from a local fallback, so a project without them shows no control.
 */
const SERVED_ONLY_PARAMS: readonly string[] = [
  'min_box_sharpness',
  'max_box_exposure',
  'face_eyes',
  'face_smiling',
  'min_face_sharpness',
];

/** The controls to draw: each local spec replaced by the served one when the
 *  route serves an entry for that param, then the served-only ones the route serves. */
export function resolveControls(
  served: readonly ReviewFilterSpec[],
  showCropsOnly: boolean,
): ReviewFilterSpec[] {
  const byParam = new Map(served.map((s) => [s.param, s]));
  const local = showCropsOnly
    ? [...ITEM_FILTER_CONTROLS, ...CROPS_ONLY_CONTROLS]
    : ITEM_FILTER_CONTROLS;
  const servedOnly = SERVED_ONLY_PARAMS.flatMap((p) => byParam.get(p) ?? []);
  return [...local.map((c) => byParam.get(c.param) ?? c), ...servedOnly];
}

/**
 * The two lists of the training-set section ("In the training set", "Left out by you") as a list
 * query and as the selection an act sends: built here once, so the list a person sees and the
 * objects an act touches are the same objects. The ids are the served detector ids, passed
 * through untouched.
 */
import type { CropFilter } from '$lib/types';
import type { ItemSelection } from '$lib/types_itemFilter';

/** The served reason id of an object a person removed from the training set. */
export const LEFT_OUT_REASON = 'left_out_of_training';

export type TrainingSetMode = 'in' | 'out';

export function trainingSetFilter(
  mode: TrainingSetMode,
  detectorIds: string[],
): { query: CropFilter; selection: ItemSelection } {
  const scoped = detectorIds.length > 0;
  if (mode === 'in') {
    return {
      query: { in_training_set: true, ...(scoped ? { detector_id: detectorIds } : {}) },
      selection: {
        filter: { in_training_set: true, ...(scoped ? { detectors: detectorIds } : {}) },
      },
    };
  }
  return {
    query: {
      excluded_reason: [LEFT_OUT_REASON],
      include_excluded: true,
      ...(scoped ? { detector_id: detectorIds } : {}),
    },
    selection: {
      filter: {
        excluded_reason: [LEFT_OUT_REASON],
        ...(scoped ? { detectors: detectorIds } : {}),
      },
      include_excluded: true,
    },
  };
}

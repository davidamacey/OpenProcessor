/**
 * Wording and field gating for the VLM scope panel (#119). The scope ids
 * are the contract enum; the sentences are the plan's semantics
 * (`docs-site/docs/guides/vlm-selection.mdx`, "Scope and budget"). Which knob a scope
 * reads is the plan's definition of that scope, not a client decision.
 */
import type { RegionVerifyMode, VlmScope } from '$lib/types_labelConfirmation';

export const VLM_SCOPE_COPY: Record<VlmScope, { label: string; blurb: string }> = {
  all: {
    label: 'Everything',
    blurb:
      'The VLM labels every unlabeled, embedded crop that no human has validated, in the background.',
  },
  uncertain: {
    label: 'Uncertain only',
    blurb:
      'Only crops whose detector confidence is below the limit, or was not recorded. Crops the detector was confident about are skipped.',
  },
  representatives: {
    label: 'Cluster representatives',
    blurb:
      'Only the closest members of each cluster, plus crops with no cluster. Far fewer calls: each cluster is asked about only that many crops, and a labeled crop moves to its class cluster without the next ones being picked in its place.',
  },
  off: {
    label: 'Off',
    blurb:
      'The worker and auto-label runs write no VLM classes. This is the default: switching a VLM on labels nothing by itself. Assist runs and explicit requests for one crop or one cluster still work.',
  },
};

export type VlmKnob = 'conf_max' | 'per_cluster' | 'sample_frac' | 'max_crops_per_day';

/** The knobs a scope reads; `off` reads none. */
export function knobsFor(scope: VlmScope): VlmKnob[] {
  if (scope === 'off') return [];
  const common: VlmKnob[] = ['sample_frac', 'max_crops_per_day'];
  if (scope === 'uncertain') return ['conf_max', ...common];
  if (scope === 'representatives') return ['per_cluster', ...common];
  return common;
}

export const VLM_POLICY_EFFECT =
  "Takes effect on the VLM worker's next poll (within about 30 seconds) and on the next auto-label run. Stored labels are untouched. A VLM label is a suggestion until a human validates it, whatever the scope.";

/** How the region worker verifies the boxes the segmenter proposes. */
export const REGION_VERIFY_COPY: Record<
  RegionVerifyMode,
  { label: string; blurb: string }
> = {
  vlm: {
    label: 'Verify with the VLM',
    blurb:
      "The region worker asks the project's VLM to judge each proposed box. With no VLM active, boxes are accepted without a check.",
  },
  none: {
    label: 'Accept without a VLM',
    blurb:
      'Proposed boxes are accepted as they are, even when a VLM is active. A run can still choose otherwise for its own items.',
  },
};

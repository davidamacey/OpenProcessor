import type { BoxTone } from '$lib/types';

const TONE_CLASS: Record<BoxTone, string> = {
  validated: 'border-success',
  machine: 'border-warn',
  unlabeled: 'border-fg-3',
  holdout: 'border-holdout',
  rejected: 'border-danger',
};

const DETECTOR_CLASS = 'border-tone-detector';

/** The border colour of a served box tone: the one tone-to-class map. A box that is only the
 *  detector's proposal (served `label_kind: detector`, not yet decided) takes the detector tone. */
export function boxToneClass(tone: BoxTone, labelKind?: string): string {
  if (labelKind === 'detector' && (tone === 'unlabeled' || tone === 'machine'))
    return DETECTOR_CLASS;
  return TONE_CLASS[tone];
}

const TONE_LABEL: Record<BoxTone, string> = {
  validated: 'Checked by a person',
  machine: 'Labelled by the machine, not checked yet',
  unlabeled: 'No label yet',
  holdout: 'Kept back for testing',
  rejected: 'Rejected',
};

/** The plain words for a served box tone: what the colour of its square means. */
export function boxToneLabel(tone: BoxTone): string {
  return TONE_LABEL[tone];
}

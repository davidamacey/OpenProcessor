/**
 * The words of the exclusion screens for the closed sets the wire names: the three levels, the
 * seven kinds of subject, the three kinds of evidence and the two sweep results. The wire
 * carries the codes only (`ExclusionLevel` and the others in `library_curate.py`); a test pins
 * these lists to the generated contract so a code that appears or goes fails there. Every
 * count, rule name and sentence about a rule is served, never written here.
 */
import type { IconName } from '$components/ui/iconRegistry';

export const LEVELS = [
  {
    value: 'show_less',
    label: 'Show less',
    tone: 'info',
    help: 'Photos stay everywhere. They are chosen less often as the cover or key photo of a memory.',
  },
  {
    value: 'block',
    label: 'Block',
    tone: 'warn',
    help: 'Photos stay in your views, but never appear in memories, featured photos, slideshows or renders, and are left out of Send to project.',
  },
  {
    value: 'hide',
    label: 'Hide',
    tone: 'danger',
    help: 'Photos are removed from every view, from memories, and from Send to project. Your files are never touched.',
  },
] as const;
export type Level = (typeof LEVELS)[number]['value'];

export const SUBJECT_KINDS = [
  { value: 'person', label: 'Person', icon: 'person', help: 'Photos of one person.' },
  {
    value: 'class',
    label: 'Object',
    icon: 'scan',
    help: 'Photos where one kind of object was found.',
  },
  {
    value: 'text',
    label: 'Text',
    icon: 'type',
    help: 'Photos where this text was read in the picture.',
  },
  {
    value: 'date_range',
    label: 'Dates',
    icon: 'capture-time',
    help: 'Photos taken between two dates.',
  },
  {
    value: 'annual_date',
    label: 'Every year',
    icon: 'recent',
    help: 'Photos taken on a date or holiday of any year.',
  },
  {
    value: 'place',
    label: 'Place',
    icon: 'location',
    help: 'Photos taken in a country.',
  },
  { value: 'album', label: 'Album', icon: 'album', help: 'Photos in one album.' },
] as const satisfies readonly {
  value: string;
  label: string;
  icon: IconName;
  help: string;
}[];
export type SubjectKind = (typeof SUBJECT_KINDS)[number]['value'];

export const EVIDENCE_LABELS: Record<string, string> = {
  face: 'A face matches',
  context: 'A face nearly matches, close in time to a confirmed one',
  body: 'The body matches a confirmed one nearby',
};

export const SWEEP_STATE_LABELS: Record<string, string> = {
  done: 'Finished',
  failed: 'Failed',
};

/** The words of a level, or the code itself for one this build does not know. */
export function levelLabel(level: string): string {
  return LEVELS.find((l) => l.value === level)?.label ?? level;
}

/** The tone of a level's chip (the words carry the meaning; the tone only helps the eye). */
export function levelTone(level: string): 'info' | 'warn' | 'danger' | 'neutral' {
  return LEVELS.find((l) => l.value === level)?.tone ?? 'neutral';
}

export function kindLabel(kind: string): string {
  return SUBJECT_KINDS.find((k) => k.value === kind)?.label ?? kind;
}

/** The exact page of the rule form that prefills a subject (the "Exclude…" menu entries). */
export function newRulePath(
  kind: 'person' | 'class',
  subject: string,
): `/library/exclusions?${string}` {
  const params = new URLSearchParams({ new: kind, [kind]: subject });
  return `/library/exclusions?${params.toString()}`;
}

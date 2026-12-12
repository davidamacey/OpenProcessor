/**
 * What the reused processing components need of a served row, preset or effect. The photo and
 * the video views serve these with the same fields over different stage names, so the
 * components take the shape, not one family's type.
 */
export interface StageRowShape {
  stage: string;
  label: string;
  description: string;
  available: boolean;
  unavailable_reason: string | null;
  needs: string[];
  /** Stages of which at least one must be on; empty when the stage has no such need. */
  needs_any: string[];
  needed_by: string[];
  note: string | null;
  /** Video rows only: set when the task is on and no video engine runs the whole set, so videos wait. */
  engine_note?: string | null;
}

export interface PresetShape {
  name: string;
  label: string;
  description: string;
  /** The preset's stage set, stage name to on; null for `custom`. */
  stages: object | null;
  available: boolean;
  unavailable_reason: string | null;
}

export interface EffectShape {
  feature: string;
  label: string;
  available: boolean;
  sentence: string | null;
}

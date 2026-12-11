/**
 * What an ingest dialog sends to skip stages: the contract's `StageOverride`, one `bool | None` per stage, and sends only
 * the stages to skip, each `false`. An explicit `true` is never sent (the server answers
 * 422 `stage_not_in_choice` for a stage the project's choice has off). The field is `stages`
 * on every ingest request: a JSON string in the multipart upload, a JSON object elsewhere.
 */
import type { ProcessingStages } from '$contracts/ts/curationWire';

export type StageName = keyof ProcessingStages;

/** The override as sent: only the skipped stages, each `false`. */
export type StageSkips = Partial<Record<StageName, false>>;

/** A generated request type with its `stages` field carrying only the skipped stages. */
export type WithSkips<T extends { stages: unknown }> = Omit<T, 'stages'> & {
  stages?: StageSkips | null;
};

/** The override for the stages ticked in a dialog, or `undefined` (the field is left out) when none. */
export function skipsOf(skipped: readonly StageName[]): StageSkips | undefined {
  if (skipped.length === 0) return undefined;
  return Object.fromEntries(skipped.map((s) => [s, false as const])) as StageSkips;
}

/** The stages an override skips, in a stable order (for a form that edits a stored override). */
export function skippedFrom(stages: StageSkips | null | undefined): StageName[] {
  return (Object.entries(stages ?? {}) as [StageName, false | null][])
    .filter(([, v]) => v === false)
    .map(([k]) => k);
}

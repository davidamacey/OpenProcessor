/**
 * The editable rows of the culling profile: every threshold and every weight the server
 * served, with the schema's own description as the help line. The wire names a value by key
 * only, so the label is the key written as words; the server judges the values on Save.
 */
import { schemaFields } from '$lib/presets/presetSchemaFields';
import type { CullingProfile } from '$contracts/ts/libraryWire';

export type ProfileGroup = 'thresholds' | 'weights';

export interface ProfileRow {
  group: ProfileGroup;
  key: string;
  label: string;
  /** The schema's sentence for the field; empty when it has none. */
  help: string;
  /** "at least 0", "at most 1" ... as the schema states them. */
  limits: string[];
  kind: 'number' | 'switch';
}

/** `blur_max` as "Blur max". */
export function labelOf(key: string): string {
  const words = key.replace(/_/g, ' ').trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function profileRows(profile: CullingProfile): ProfileRow[] {
  const fields = new Map(
    schemaFields({
      kind: 'culling_profile',
      axes: [],
      json_schema: profile.json_schema,
    }).map((f) => [f.path, f]),
  );
  const rows: ProfileRow[] = [];
  for (const group of ['thresholds', 'weights'] as const) {
    for (const [key, value] of Object.entries(profile[group])) {
      const field = fields.get(`${group}.${key}`);
      rows.push({
        group,
        key,
        label: labelOf(key),
        help: field?.description ?? '',
        limits: field?.limits ?? [],
        kind: typeof value === 'boolean' ? 'switch' : 'number',
      });
    }
  }
  return rows;
}

/** True when the draft differs from the served profile. */
export function profileChanged(
  profile: CullingProfile,
  draft: Pick<CullingProfile, 'thresholds' | 'weights'>,
): boolean {
  return (
    JSON.stringify([profile.thresholds, profile.weights]) !==
    JSON.stringify([draft.thresholds, draft.weights])
  );
}

import { describe, expect, it } from 'vitest';
import type { CullingProfile } from '$contracts/ts/libraryWire';
import { labelOf, profileChanged, profileRows } from './profileFields';

const profile: CullingProfile = {
  thresholds: { blur_max: 0.3, duplicate_of_top: true },
  weights: { face_sharpness: 0.4 },
  revision: 2,
  json_schema: {
    type: 'object',
    properties: {
      thresholds: {
        type: 'object',
        properties: {
          blur_max: {
            type: 'number',
            minimum: 0,
            maximum: 1,
            description: 'Photos blurrier than this are suggested as rejects.',
          },
          duplicate_of_top: { type: 'boolean' },
        },
      },
      weights: {
        type: 'object',
        properties: { face_sharpness: { type: 'number', minimum: 0 } },
      },
    },
  },
};

describe('the culling profile rows', () => {
  it('writes a key as words', () => {
    expect(labelOf('blur_max')).toBe('Blur max');
  });

  it('has a row for every served threshold and weight, with the schema help and limits', () => {
    const rows = profileRows(profile);
    expect(rows.map((r) => `${r.group}.${r.key}:${r.kind}`)).toEqual([
      'thresholds.blur_max:number',
      'thresholds.duplicate_of_top:switch',
      'weights.face_sharpness:number',
    ]);
    expect(rows[0]!.help).toBe('Photos blurrier than this are suggested as rejects.');
    expect(rows[0]!.limits).toEqual(['at least 0', 'at most 1']);
    expect(rows[1]!.help).toBe('');
  });

  it('knows when the draft differs from what was served', () => {
    expect(profileChanged(profile, profile)).toBe(false);
    expect(
      profileChanged(profile, {
        ...profile,
        thresholds: { ...profile.thresholds, blur_max: 0.5 },
      }),
    ).toBe(true);
  });
});

/**
 * The near-duplicate interfaces are generated from the contract (`$contracts/ts/curationWire`), so
 * what is pinned here is what they cannot say: the freeze result, the item fields and the routes
 * the page calls.
 */
import { describe, expect, it } from 'vitest';
import spec from '$contracts/openapi/curation.json';
import type {
  TestHoldoutFreezePreview,
  TestHoldoutFreezeResult,
} from '$lib/types_export';

type Schema = { properties?: Record<string, unknown> };
const schemas = (spec as unknown as { components: { schemas: Record<string, Schema> } })
  .components.schemas;
const keys = <K extends string>(o: Record<K, true>) => Object.keys(o).sort();
const served = (name: string) => Object.keys(schemas[name]!.properties ?? {}).sort();

describe('near-duplicate contract', () => {
  it('the freeze result carries exactly the served keys, including moved_by_near_dup', () => {
    expect(served('TestHoldoutFreezeResponse')).toEqual(
      keys<keyof TestHoldoutFreezeResult>({
        n_frozen: true,
        n_classes_covered: true,
        test_holdout_sha: true,
        per_class_counts: true,
        selection: true,
        percent: true,
        min_per_class: true,
        moved_by_near_dup: true,
      }),
    );
  });

  it('the freeze preview carries exactly the served keys', () => {
    expect(served('TestHoldoutFreezePreview')).toEqual(
      keys<keyof TestHoldoutFreezePreview>({
        n_frozen: true,
        moved_by_near_dup: true,
        n_photos_moved: true,
        n_photos_total: true,
        percent: true,
        min_per_class: true,
      }),
    );
  });

  it('an item serves the three near_dup_* fields', () => {
    expect(served('ItemDoc')).toEqual(
      expect.arrayContaining([
        'near_dup_group_id',
        'near_dup_group_size',
        'near_dup_is_representative',
      ]),
    );
  });

  it('every route the page calls is in the contract', () => {
    const paths = Object.keys(
      (spec as unknown as { paths: Record<string, unknown> }).paths,
    );
    const base = '/curation/projects/{project}';
    for (const p of [
      'near_duplicates/status',
      'near_duplicates/runs',
      'near_duplicates/groups',
      'near_duplicates/groups/{group_id}',
      'near_duplicates/decisions',
      'near_duplicates/decisions/{decision_id}',
      'near_dup_profiles/active',
      'near_dup_profiles/{name}',
      'near_dup_profiles/{name}/activate',
    ]) {
      expect(paths, p).toContain(`${base}/${p}`);
    }
  });
});

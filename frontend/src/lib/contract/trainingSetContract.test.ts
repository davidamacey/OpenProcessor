/**
 * The training-set types vs the generated contract: `GET {P}/training_set`, `PUT
 * {P}/training_set/detectors`, the two fields `ExportStatus` gained, the request field both
 * export requests carry, and the query parameters `GET /crops` takes for the two lists.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import spec from '$contracts/openapi/curation.json';
import { exportYolo } from '$lib/api_export';
import type * as T from '$lib/types_export';
import type { ItemFilterQuery } from '$lib/types_itemFilter';

type Prop = { type?: string; anyOf?: { type?: string }[] };
type Schema = { properties?: Record<string, Prop>; required?: string[] };
const doc = spec as unknown as {
  components: { schemas: Record<string, Schema> };
  paths: Record<string, Record<string, { parameters?: { name: string }[] }>>;
};
const S = doc.components.schemas;
const props = (n: string) => Object.keys(S[n]?.properties ?? {}).sort();
const keys = <K extends string>(o: Record<K, true>) => Object.keys(o).sort();

afterEach(() => vi.unstubAllGlobals());

describe('training-set wire types', () => {
  it('TrainingSetDetector, TrainingSetResponse and the PUT bodies have the served keys', () => {
    expect(
      keys<keyof T.TrainingSetDetector>({
        id: true,
        name: true,
        version: true,
        label: true,
        in_training_set: true,
        n_objects: true,
        n_labelled: true,
        counts_capped: true,
      }),
    ).toEqual(props('TrainingSetDetector'));
    expect(keys<keyof T.TrainingSet>({ revision: true, detectors: true })).toEqual(
      props('TrainingSetResponse'),
    );
    expect(
      keys<keyof T.TrainingDetectorsUpdate>({
        excluded_detectors: true,
        expected_revision: true,
      }),
    ).toEqual(props('TrainingSetDetectorsUpdate'));
    expect(
      keys<keyof T.TrainingSetSaved>({ revision: true, excluded_detectors: true }),
    ).toEqual(props('TrainingSetSaved'));
  });

  it('ExportStatus serves the objects a new export would write', () => {
    expect(props('ExportStatusResponse')).toEqual(
      expect.arrayContaining(['n_objects', 'n_objects_capped']),
    );
    const local = { n_objects: 1, n_objects_capped: true } satisfies Pick<
      T.ExportStatus,
      'n_objects' | 'n_objects_capped'
    >;
    expect(Object.keys(local)).toHaveLength(2);
  });

  it('both export requests carry excluded_detectors, and the wrapper sends it', async () => {
    for (const n of ['ExportYoloRequest', 'ExportSingleClassRequest']) {
      expect(props(n)).toContain('excluded_detectors');
    }
    const fetchMock = vi.fn(async () => new Response('{}', { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    await exportYolo({ excluded_detectors: ['a@1'] });
    const call = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(String(call[1].body))).toEqual({ excluded_detectors: ['a@1'] });
  });
});

describe('training-set list query', () => {
  it('GET /crops declares detector_id, in_training_set, excluded_reason and include_excluded', () => {
    const path = Object.keys(doc.paths).find((p) =>
      p.endsWith('/projects/{project}/crops'),
    );
    const names = (doc.paths[path as string]!.get?.parameters ?? []).map((p) => p.name);
    const local = keys<
      keyof Pick<ItemFilterQuery, 'detector_id' | 'in_training_set' | 'excluded_reason'>
    >({
      detector_id: true,
      in_training_set: true,
      excluded_reason: true,
    });
    expect(names).toEqual(expect.arrayContaining([...local, 'include_excluded']));
  });
});

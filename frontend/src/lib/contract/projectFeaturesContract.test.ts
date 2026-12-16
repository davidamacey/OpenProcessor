/**
 * `types_project_features.ts` vs the generated OpenAPI of
 * `GET,PATCH /curation/projects/{project}/settings/features`: a served rename or a new
 * field fails here instead of rendering a blank Features screen.
 */
import { describe, expect, it } from 'vitest';
import spec from '$contracts/openapi/curation.json';
import type * as T from '$lib/types_project_features';
import { SCORES_MODES } from '$lib/types_project_features';

type Schema = {
  properties?: Record<string, { enum?: string[] }>;
  required?: string[];
};
const doc = spec as unknown as {
  components: { schemas: Record<string, Schema> };
  paths: Record<string, Record<string, unknown>>;
};
const schemas = doc.components.schemas;
const keys = <K extends string>(o: Record<K, true>) => Object.keys(o).sort();
const served = (name: string) => Object.keys(schemas[name]!.properties ?? {}).sort();

describe('project features contract', () => {
  it('serves GET and PATCH at the settings/features path', () => {
    const p = doc.paths['/curation/projects/{project}/settings/features']!;
    expect(Object.keys(p).sort()).toEqual(['get', 'patch']);
  });

  it('ProjectFeaturesAnswer has exactly the keys the type declares', () => {
    expect(served('ProjectFeaturesAnswer')).toEqual(
      keys<keyof T.ProjectFeaturesAnswer>({
        scores: true,
        semantic_search: true,
        viz_projection: true,
        select_diverse: true,
        generic_terms: true,
        non_object_terms: true,
        probe_actionable_min_confidence: true,
        revision: true,
        stored: true,
        settings: true,
        options: true,
      }),
    );
  });

  it('ProjectFeaturesPatch has exactly the keys the type declares', () => {
    expect(served('ProjectFeaturesPatch')).toEqual(
      keys<keyof T.ProjectFeaturesPatch>({
        expected_revision: true,
        scores: true,
        semantic_search: true,
        viz_projection: true,
        select_diverse: true,
        generic_terms: true,
        non_object_terms: true,
        probe_actionable_min_confidence: true,
      }),
    );
  });

  it('options carry the keys the type declares', () => {
    expect(served('ProjectFeaturesOptions')).toEqual(
      keys<keyof T.ProjectFeaturesOptions>({
        scores: true,
        probe_actionable_min_confidence: true,
        max_terms: true,
        max_term_length: true,
      }),
    );
    expect(served('FloatBounds')).toEqual(
      keys<keyof T.FloatBounds>({ minimum: true, maximum: true, default: true }),
    );
  });

  it('the scores modes are the served literal', () => {
    const p = schemas.ProjectFeaturesAnswer!.properties!.scores as unknown as {
      enum?: string[];
    };
    expect([...SCORES_MODES].sort()).toEqual([...(p.enum ?? [])].sort());
  });
});

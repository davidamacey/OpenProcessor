/**
 * `models/modelCatalog.ts` vs the core OpenAPI: each interface is compile-time exact against its
 * key map and pinned to the schema's property set, and each union to its enum.
 */
import { describe, expect, it } from 'vitest';
import spec from '$contracts/openapi/core.json';
import type * as C from '$lib/models/modelCatalog';

type Schema = { properties?: Record<string, { enum?: string[]; anyOf?: unknown[] }> };
const schemas = (spec as unknown as { components: { schemas: Record<string, Schema> } })
  .components.schemas;
const keys = <K extends string>(o: Record<K, true>) => Object.keys(o).sort();

const CASES: [string, string[]][] = [
  [
    'ModelCatalogResponse',
    keys({
      models: true,
      groups: true,
      card: true,
      more_not_listed: true,
      engine_reachable: true,
      settings_revision: true,
      upload_words: true,
      applies_words: true,
    } satisfies Record<keyof C.ModelCatalog, true>),
  ],
  [
    'CatalogModel',
    keys({
      name: true,
      display_name: true,
      kind: true,
      group: true,
      purpose: true,
      task: true,
      stages: true,
      model_set: true,
      project: true,
      in_start_list: true,
      on: true,
      can_turn_off: true,
      locked_reason: true,
      built: true,
      state: true,
      state_reason: true,
      state_words: true,
      disk_mib: true,
      vram_mib: true,
      vram_source: true,
      vram_words: true,
      last_used_at: true,
      class_names: true,
      conversion: true,
      used_by: true,
      used_by_more: true,
    } satisfies Record<keyof C.CatalogModel, true>),
  ],
  [
    'CatalogStage',
    keys({ stage: true, label: true } satisfies Record<keyof C.CatalogStage, true>),
  ],
  [
    'CatalogUser',
    keys({ kind: true, project: true, profile: true, words: true } satisfies Record<
      keyof C.CatalogUser,
      true
    >),
  ],
  [
    'CatalogConversion',
    keys({
      state: true,
      step: true,
      progress: true,
      code: true,
      words: true,
    } satisfies Record<keyof C.CatalogConversion, true>),
  ],
  [
    'CatalogGroup',
    keys({ key: true, title: true, help: true } satisfies Record<
      keyof C.CatalogGroup,
      true
    >),
  ],
  [
    'CatalogService',
    keys({ name: true, tier: true, words: true } satisfies Record<
      keyof C.CatalogService,
      true
    >),
  ],
  [
    'CatalogCard',
    keys({
      name: true,
      total_mib: true,
      engine_mib: true,
      reserve_mib: true,
      free_for_models_mib: true,
      words: true,
      services: true,
    } satisfies Record<keyof C.CatalogCard, true>),
  ],
];

describe('the model catalog types', () => {
  it.each(CASES)('%s has exactly the served properties', (name, ours) => {
    expect(ours).toEqual(Object.keys(schemas[name]!.properties!).sort());
  });

  it('names every served kind and memory source', () => {
    const kinds: Record<C.CatalogKind, true> = {
      built_in: true,
      add_on: true,
      uploaded: true,
      promoted: true,
    };
    const sources: Record<C.CatalogVramSource, true> = {
      engine_record: true,
      measured: true,
      unknown: true,
    };
    const props = schemas.CatalogModel!.properties!;
    expect(Object.keys(kinds).sort()).toEqual([...props.kind!.enum!].sort());
    expect(Object.keys(sources).sort()).toEqual([...props.vram_source!.enum!].sort());
  });
});

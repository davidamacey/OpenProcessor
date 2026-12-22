/** A served `GET /models/catalog` answer for the Models screen tests. */
import type { CatalogModel, ModelCatalog } from '$lib/models/modelCatalog';

export function catalogModel(over: Partial<CatalogModel> = {}): CatalogModel {
  return {
    name: 'scrfd',
    display_name: 'Face finder',
    kind: 'built_in',
    group: 'library',
    purpose: 'Finds faces.',
    task: null,
    stages: [{ stage: 'faces', label: 'Faces' }],
    model_set: 'library_ingest',
    project: null,
    in_start_list: true,
    on: true,
    can_turn_off: true,
    locked_reason: null,
    built: true,
    state: 'READY',
    state_reason: null,
    state_words: 'Loaded',
    disk_mib: 17,
    vram_mib: 1024,
    vram_source: 'engine_record',
    vram_words: 'about 1.0 GB',
    last_used_at: null,
    class_names: [],
    conversion: null,
    used_by: [],
    used_by_more: 0,
    ...over,
  };
}

export const PLATE = catalogModel({
  name: 'plate_detector',
  display_name: 'Plate finder',
  kind: 'add_on',
  group: 'add_ons',
  purpose: 'Finds number plates.',
  task: 'detect',
  on: false,
  state: 'UNAVAILABLE',
  state_words: 'Not loaded',
  vram_mib: null,
  vram_source: 'unknown',
  vram_words: 'not measured yet',
});

export const UPLOADED = catalogModel({
  name: 'widgets_v1',
  display_name: 'widgets_v1',
  kind: 'uploaded',
  group: 'yours',
  purpose: 'Finds widgets on a belt.',
  task: 'detect',
  stages: [{ stage: 'detect', label: 'Objects' }],
  model_set: 'detectors',
  class_names: ['widget', 'gadget'],
  used_by: [
    {
      kind: 'ingest_profile',
      project: 'demo',
      profile: 'belt',
      words: 'Ingest profile belt of the project demo',
    },
  ],
  used_by_more: 2,
});

export function servedCatalog(over: Partial<ModelCatalog> = {}): ModelCatalog {
  return {
    models: [
      catalogModel(),
      catalogModel({
        name: 'yolo26_small_trt',
        display_name: 'Object finder',
        task: 'detect',
        can_turn_off: false,
        locked_reason: 'It is the item detector of this deployment.',
      }),
      PLATE,
      UPLOADED,
    ],
    groups: [
      {
        key: 'library',
        title: 'Loaded together for the library',
        help: 'On every photo.',
      },
      { key: 'on_demand', title: 'Loaded when needed', help: 'For the work that asks.' },
      { key: 'add_ons', title: 'Add-ons', help: 'Extra models.' },
      { key: 'yours', title: 'Your detectors', help: 'Detectors you added.' },
    ],
    card: {
      name: 'Example GPU',
      total_mib: 12288,
      engine_mib: 4096,
      reserve_mib: 1024,
      free_for_models_mib: 7168,
      words: 'Free for models before what other services on the card hold.',
      services: [
        { name: 'vlm', tier: 'vlm', words: 'The local VLM also holds memory here.' },
      ],
    },
    more_not_listed: false,
    engine_reachable: true,
    settings_revision: 7,
    upload_words: 'Only YOLO object detectors can be uploaded.',
    applies_words: 'A change applies to jobs that start after it.',
    ...over,
  };
}

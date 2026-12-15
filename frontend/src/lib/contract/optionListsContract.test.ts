/**
 * The option lists the screens keep (`as const` arrays) against the enums the API serves, so a
 * served change fails here instead of leaving a screen with a stale list. A list that is only a
 * part of the served enum is checked as a named subset, with the reason.
 */
import { describe, expect, it } from 'vitest';
import curation from '$contracts/openapi/curation.json';
import libraryModels from '$contracts/openapi/library_models.json';
import { COMBINE_MAPPING_ACTIONS } from '$lib/combine/combineWizardController.svelte';
import { PLACE_LEVELS } from '$lib/library/placesTrail';
import { ZOOMS } from '$lib/library/timelineZoom';
import { WEEK_STARTS } from '$lib/components/library/prints/printWords';
import { PROMOTE_PHASES } from '$lib/promoteJobController.svelte';
import { AUTO_LABEL_STATUSES } from '$lib/api_autoLabel';
import { ASSIST_ACTIONS, ASSIST_STATUSES } from '$lib/types_assist';
import { NEAR_DUP_FILTERS } from '$lib/types_images';
import { REGION_VERIFY_MODES } from '$lib/types_labelConfirmation';
import { AUDIT_OUTCOMES, TEXT_MATCHES } from '$lib/types_itemFilter';
import { TABLE_ROWS } from '$lib/workspace/workspaceUrl';

type Node = {
  enum?: string[];
  items?: Node;
  anyOf?: Node[];
  properties?: Record<string, Node>;
};
type Spec = { components: { schemas: Record<string, Node> } };

/** The served enum of `Schema.property`, looking through `Optional` (`anyOf`) and list `items`. */
function served(spec: unknown, schema: string, property: string): string[] {
  let node: Node | undefined = (spec as Spec).components.schemas[schema]?.properties?.[
    property
  ];
  for (let hop = 0; hop < 4 && node && !node.enum; hop++) {
    node = node.items ?? node.anyOf?.find((n) => n.enum || n.items);
  }
  if (!node?.enum) throw new Error(`no served enum at ${schema}.${property}`);
  return node.enum;
}

const near = (spec: unknown): string[] => {
  const params = (
    spec as {
      paths: Record<string, { get: { parameters: { name: string; schema: Node }[] } }>;
    }
  ).paths['/curation/projects/{project}/images']!.get.parameters;
  const schema = params.find((p) => p.name === 'near_dup')!.schema;
  return schema.anyOf!.find((n) => n.enum)!.enum!;
};

describe('option lists equal the served enums', () => {
  const equal: [string, readonly string[], string[]][] = [
    ['ASSIST_ACTIONS', ASSIST_ACTIONS, served(curation, 'AssistRunRequest', 'actions')],
    ['ASSIST_STATUSES', ASSIST_STATUSES, served(curation, 'AssistRunState', 'status')],
    [
      'AUDIT_OUTCOMES',
      AUDIT_OUTCOMES,
      served(libraryModels, 'ItemFilter', 'audit_outcome'),
    ],
    [
      'AUTO_LABEL_STATUSES',
      AUTO_LABEL_STATUSES,
      served(curation, 'AutoLabelActionResponse', 'status'),
    ],
    [
      'COMBINE_MAPPING_ACTIONS',
      COMBINE_MAPPING_ACTIONS,
      served(curation, 'ClassMappingEntry', 'action'),
    ],
    ['NEAR_DUP_FILTERS', NEAR_DUP_FILTERS, near(curation)],
    [
      'REGION_VERIFY_MODES',
      REGION_VERIFY_MODES,
      served(curation, 'SegmentSpec', 'verify'),
    ],
    ['TABLE_ROWS', TABLE_ROWS, served(curation, 'TableColumns', 'rows')],
    [
      'TEXT_MATCHES',
      TEXT_MATCHES,
      served(libraryModels, 'ItemFilter', 'region_text_match'),
    ],
    ['WEEK_STARTS', WEEK_STARTS, served(libraryModels, 'CalendarOptions', 'week_starts')],
    ['ZOOMS', ZOOMS, served(libraryModels, 'TimelineBuckets', 'granularity')],
  ];
  it.each(equal)(
    '%s is the served enum, in the served order',
    (_name, list, enumValues) => {
      expect([...list]).toEqual(enumValues);
    },
  );

  it('PROMOTE_PHASES is the running part of PromoteJobStatus.status', () => {
    const all = served(curation, 'PromoteJobStatus', 'status');
    // `done` and `failed` end the job, so the list of active phases leaves them out.
    expect([...PROMOTE_PHASES]).toEqual(
      all.filter((s) => s !== 'done' && s !== 'failed'),
    );
  });

  it('PLACE_LEVELS is the served levels without the single point', () => {
    const all = served(libraryModels, 'Places', 'level');
    // `point` is one place, not a level of the trail the screen walks down.
    expect([...PLACE_LEVELS]).toEqual(all.filter((s) => s !== 'point'));
  });
});

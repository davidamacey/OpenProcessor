/**
 * One ingest profile's editor state: the shared `ConfigEditor` (draft, served live
 * validation, Save with `expected_revision`, revisions and restore, the
 * `config.changed axis=ingest_profile` wake-up) bound to the `/ingest_profiles` routes, plus
 *
 * - the served list of models an entry can name (the config vocabulary's detectors);
 * - the cost sentence and `main_change_sentence` of the draft, as the last validation served
 *   them (the saved document's own until the first edit);
 * - the draft's list edits: add, remove, move and set an entry's output. Entries are built
 *   from the served schema rows' defaults; nothing here knows a field's value.
 */
import { apiErrorText } from '$lib/api_errors';
import {
  activateIngestProfile,
  getActiveIngestProfile,
  getIngestProfile,
  getIngestProfileRevision,
  getIngestProfileRevisions,
  getIngestProfileSchema,
  rollbackIngestProfile,
  saveIngestProfile,
  validateIngestProfile,
} from '$lib/api_detector';
import { getConfigVocabulary } from '$lib/api_profiles';
import { ConfigActive } from '$lib/config/configActive.svelte';
import { ConfigEditor } from '$lib/config/configEditor.svelte';
import { isConfigAxisEvent } from '$lib/config/validationIssues';
import { subscribeConfigEvents, type CurationEvent } from '$lib/sse';
import type {
  IngestDetectorOutput,
  IngestDetectorSpec,
  IngestProfileActivateResponse,
  IngestProfileBody,
  IngestProfileCost,
  IngestProfileDoc,
  IngestProfileFieldSchema,
  IngestProfileSchema,
} from '$lib/types_detector';
import type { Choice } from '$lib/types_profiles';

const INGEST_AXIS = 'ingest_profile';

/** The served document with the one field the shared components read and this route does not
 *  serve (who saved it). */
export type IngestProfileDocView = IngestProfileDoc & { updated_by: string | null };

export interface IngestProfileEditorDeps {
  getIngestProfile: typeof getIngestProfile;
  getIngestProfileSchema: typeof getIngestProfileSchema;
  getIngestProfileRevisions: typeof getIngestProfileRevisions;
  getIngestProfileRevision: typeof getIngestProfileRevision;
  saveIngestProfile: typeof saveIngestProfile;
  validateIngestProfile: typeof validateIngestProfile;
  getConfigVocabulary: typeof getConfigVocabulary;
  getActiveIngestProfile: typeof getActiveIngestProfile;
  activateIngestProfile: typeof activateIngestProfile;
  rollbackIngestProfile: typeof rollbackIngestProfile;
  subscribe: (
    onEvent: (e: CurationEvent) => void,
    onResync?: () => void,
  ) => { close(): void };
}

function asView(doc: IngestProfileDoc): IngestProfileDocView {
  return { ...doc, updated_by: null };
}

export class IngestProfileEditor extends ConfigEditor<
  IngestProfileBody,
  IngestProfileDocView,
  IngestProfileSchema,
  ConfigActive<IngestProfileActivateResponse>
> {
  /** The models an entry can name, as served. */
  modelChoices = $state<Choice[]>([]);
  vocabularyError = $state<string | null>(null);
  /** The cost the last validation of the draft served; null until the first edit. */
  liveCost = $state<IngestProfileCost | null>(null);

  #deps: Partial<IngestProfileEditorDeps>;

  constructor(name: string, deps: Partial<IngestProfileEditorDeps> = {}) {
    const costSink: { set: ((cost: IngestProfileCost) => void) | null } = { set: null };
    super(
      name,
      {
        getSchema: () => (deps.getIngestProfileSchema ?? getIngestProfileSchema)(),
        getDoc: async (n) => asView(await (deps.getIngestProfile ?? getIngestProfile)(n)),
        getRevisions: (n) =>
          (deps.getIngestProfileRevisions ?? getIngestProfileRevisions)(n),
        getRevision: async (n, r) =>
          asView(await (deps.getIngestProfileRevision ?? getIngestProfileRevision)(n, r)),
        update: async (n, body) =>
          asView(await (deps.saveIngestProfile ?? saveIngestProfile)(n, body)),
        validate: async (body, signal) => {
          const served = await (deps.validateIngestProfile ?? validateIngestProfile)(
            body,
            false,
            signal,
          );
          if (!signal.aborted) {
            costSink.set?.({
              model_calls_per_photo: served.model_calls_per_photo,
              cost_sentence: served.cost_sentence,
              main_change_sentence: served.main_change_sentence,
            });
          }
          return served;
        },
        subscribe: deps.subscribe ?? subscribeConfigEvents,
        isEvent: (e) => isConfigAxisEvent(e, INGEST_AXIS),
      },
      new ConfigActive<IngestProfileActivateResponse>({
        getActive: () => (deps.getActiveIngestProfile ?? getActiveIngestProfile)(),
        activate: (n, body) =>
          (deps.activateIngestProfile ?? activateIngestProfile)(n, body),
        rollback: (body) => (deps.rollbackIngestProfile ?? rollbackIngestProfile)(body),
      }),
    );
    this.#deps = deps;
    costSink.set = (cost) => {
      this.liveCost = cost;
    };
  }

  protected override adopt(doc: IngestProfileDocView): void {
    super.adopt(doc);
    this.liveCost = null;
  }

  protected override async loadExtras(): Promise<void> {
    try {
      const vocabulary = await (this.#deps.getConfigVocabulary ?? getConfigVocabulary)(
        false,
      );
      this.modelChoices = vocabulary.detectors.map((d) => d.choice);
      this.vocabularyError = null;
    } catch (e) {
      if ((e as Error)?.name === 'AbortError') return;
      this.vocabularyError = apiErrorText(e);
    }
  }

  /** What the page shows as the cost: the draft's last validation, else the shown document's. */
  get cost(): IngestProfileCost | null {
    return this.viewing ?? this.liveCost ?? this.doc;
  }

  get detectors(): IngestDetectorSpec[] {
    return this.viewing ? this.viewing.body.detectors : (this.draftBody.detectors ?? []);
  }

  /** The served schema row of a field in a scope. */
  row(scope: 'main' | 'later', field: string): IngestProfileFieldSchema | null {
    return (
      this.schema?.fields.find((f) => f.scope === scope && f.field === field) ?? null
    );
  }

  /** An entry for a model, every other field at the served `later` default. */
  #newEntry(model: string): IngestDetectorSpec {
    const entry: Record<string, unknown> = {};
    for (const row of this.schema?.fields ?? []) {
      if (row.scope === 'later') entry[row.field] = row.default ?? null;
    }
    return { ...entry, model } as IngestDetectorSpec;
  }

  /** The first entry serves what the `main` output row's default says. */
  #withMainOutput(list: IngestDetectorSpec[]): IngestDetectorSpec[] {
    const main = this.row('main', 'output')?.default;
    if (list.length === 0 || typeof main !== 'string') return list;
    const first = list[0]!;
    if (first.output === main) return list;
    return [{ ...first, output: main as IngestDetectorOutput }, ...list.slice(1)];
  }

  #setList(list: IngestDetectorSpec[]): void {
    this.setField('detectors', this.#withMainOutput(list));
  }

  /** Whether another entry fits under the served cap. */
  get canAdd(): boolean {
    const cap = this.schema?.max_detectors;
    return this.editable && cap != null && this.detectors.length < cap;
  }

  addDetector(model: string): void {
    if (!this.canAdd || model === '') return;
    this.#setList([...this.detectors, this.#newEntry(model)]);
  }

  removeDetector(index: number): void {
    if (!this.editable) return;
    this.#setList(this.detectors.filter((_, i) => i !== index));
  }

  moveDetector(index: number, to: number): void {
    const list = [...this.detectors];
    if (!this.editable || to < 0 || to >= list.length || index === to) return;
    const [moved] = list.splice(index, 1);
    list.splice(to, 0, moved!);
    this.#setList(list);
  }

  setOutput(index: number, output: IngestDetectorOutput): void {
    if (!this.editable || index === 0) return;
    this.#setList(this.detectors.map((d, i) => (i === index ? { ...d, output } : d)));
  }
}

export function createIngestProfileEditor(
  name: string,
  deps: Partial<IngestProfileEditorDeps> = {},
): IngestProfileEditor {
  return new IngestProfileEditor(name, deps);
}

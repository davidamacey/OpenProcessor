/**
 * One ingest profile's editor: schema, doc, active profile and model list load together; the
 * debounced validate posts `{name: null, body}` and its served cost replaces the saved one;
 * list edits build entries from the served schema rows; Save sends the list with
 * `expected_revision`; a 409 conflict is the shared one; the `ingest_profile` wake-up.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { VALIDATE_DEBOUNCE_MS } from '$lib/config/configEditor.svelte';
import type { CurationEvent } from '$lib/sse';
import type {
  IngestDetectorSpec,
  IngestProfileDoc,
  IngestProfileSchema,
} from '$lib/types_detector';
import {
  createIngestProfileEditor,
  type IngestProfileEditorDeps,
} from './ingestProfileEditorController.svelte';

const CLEAN = { ok: true, errors: [], warnings: [], force_allowed: false };

function spec(model: string, output: 'fused' | 'raw' = 'fused'): IngestDetectorSpec {
  return {
    model,
    version: '1',
    input_size: null,
    labels_path: '',
    confidence_floor: null,
    batch_limit: null,
    output,
  };
}

function row(scope: 'main' | 'later', field: string, over: object = {}) {
  return {
    scope,
    field,
    label: field,
    type: 'string' as const,
    default: null,
    min: null,
    max: null,
    help: '',
    choices: [],
    ...over,
  };
}

const SCHEMA: IngestProfileSchema = {
  max_detectors: 3,
  fields: [
    ...(['main', 'later'] as const).flatMap((scope) => [
      row(scope, 'model'),
      row(scope, 'version', { default: '1' }),
      row(scope, 'output', { default: 'fused', choices: ['fused', 'raw'] }),
      row(scope, 'labels_path', { default: '' }),
      row(scope, 'input_size', { type: 'int' }),
      row(scope, 'confidence_floor', { type: 'float' }),
      row(scope, 'batch_limit', { type: 'int' }),
    ]),
  ],
};

function doc(over: Partial<IngestProfileDoc> = {}): IngestProfileDoc {
  return {
    name: 'street',
    source: 'stored',
    read_only: false,
    revision: 3,
    etag: 'e3',
    description: '',
    body: { detectors: [spec('yolo11_small_trt')] },
    created_at: null,
    updated_at: null,
    cloned_from: null,
    active: false,
    active_revision: null,
    validation: CLEAN,
    model_calls_per_photo: 1,
    cost_sentence: 'One detector, one model call.',
    main_change_sentence: null,
    ...over,
  };
}

function refusal(status: number, detail: Record<string, unknown>): ApiError {
  return new ApiError(status, '/x', { detail });
}

afterEach(() => vi.useRealTimers());

function setup(over: Partial<IngestProfileEditorDeps> = {}) {
  let emit: (e: CurationEvent) => void = () => {};
  const base = {
    getIngestProfileSchema: vi.fn().mockResolvedValue(SCHEMA),
    getIngestProfile: vi.fn().mockResolvedValue(doc()),
    getIngestProfileRevisions: vi
      .fn()
      .mockResolvedValue({ name: 'street', revisions: [] }),
    getIngestProfileRevision: vi.fn(),
    saveIngestProfile: vi
      .fn()
      .mockImplementation(async (_n: string, b: { body: IngestProfileDoc['body'] }) =>
        doc({ revision: 4, body: b.body }),
      ),
    validateIngestProfile: vi
      .fn()
      .mockImplementation(async (r: { body: { detectors: unknown[] } }) => ({
        ...CLEAN,
        model_calls_per_photo: r.body.detectors.length,
        cost_sentence: `${r.body.detectors.length} model calls.`,
        main_change_sentence: null,
      })),
    getConfigVocabulary: vi.fn().mockResolvedValue({
      detectors: [
        { name: 'a', choice: { id: 'face_scrfd', label: 'face_scrfd' } },
        { name: 'b', choice: { id: 'widget_det', label: 'widget_det' } },
      ],
    }),
    getActiveIngestProfile: vi.fn().mockResolvedValue({
      axis: 'ingest_profile',
      active: { name: 'street', revision: 3 },
    }),
    activateIngestProfile: vi.fn(),
    rollbackIngestProfile: vi.fn(),
    subscribe: vi.fn((cb: (e: CurationEvent) => void) => {
      emit = cb;
      return { close: vi.fn() };
    }),
  };
  const deps = { ...base, ...over } as typeof base;
  const ed = createIngestProfileEditor('street', deps);
  return { ed, deps, emit: (e: CurationEvent) => emit(e) };
}

describe('IngestProfileEditor', () => {
  it('loads the schema, doc, active profile and the served model list', async () => {
    const { ed, deps } = setup();
    await ed.load();
    expect(deps.getIngestProfile).toHaveBeenCalledWith('street');
    expect(ed.schema?.max_detectors).toBe(3);
    expect(ed.modelChoices.map((c) => c.id)).toEqual(['face_scrfd', 'widget_det']);
    expect(ed.active.active?.active).toEqual({ name: 'street', revision: 3 });
    expect(ed.cost?.cost_sentence).toBe('One detector, one model call.');
  });

  it('a failed model list is shown, not fatal', async () => {
    const { ed } = setup({
      getConfigVocabulary: vi
        .fn()
        .mockRejectedValue(refusal(503, { error: 'x', message: 'Down.' })),
    });
    await ed.load();
    expect(ed.doc).not.toBeNull();
    expect(ed.vocabularyError).toBe('Down.');
  });

  it('adding an entry builds it from the served later defaults and validates once per burst', async () => {
    vi.useFakeTimers();
    const { ed, deps } = setup();
    await ed.load();
    ed.addDetector('face_scrfd');
    ed.addDetector('widget_det');
    expect(ed.detectors.map((d) => d.model)).toEqual([
      'yolo11_small_trt',
      'face_scrfd',
      'widget_det',
    ]);
    expect(ed.detectors[1]).toEqual(spec('face_scrfd'));
    await vi.advanceTimersByTimeAsync(VALIDATE_DEBOUNCE_MS);
    expect(deps.validateIngestProfile).toHaveBeenCalledTimes(1);
    const [req, forActivation] = deps.validateIngestProfile.mock.calls[0]!;
    expect(req.name).toBeNull();
    expect(req.body.detectors).toHaveLength(3);
    expect(forActivation).toBe(false);
    expect(ed.cost?.cost_sentence).toBe('3 model calls.');
  });

  it('refuses an add past the served cap', async () => {
    const { ed } = setup();
    await ed.load();
    ed.addDetector('face_scrfd');
    ed.addDetector('widget_det');
    expect(ed.canAdd).toBe(false);
    ed.addDetector('another');
    expect(ed.detectors).toHaveLength(3);
  });

  it('moving a later entry first gives it the served main output', async () => {
    const { ed } = setup();
    await ed.load();
    ed.addDetector('face_scrfd');
    ed.setOutput(1, 'raw');
    expect(ed.detectors[1]!.output).toBe('raw');
    ed.moveDetector(1, 0);
    expect(ed.detectors.map((d) => d.model)).toEqual(['face_scrfd', 'yolo11_small_trt']);
    expect(ed.detectors[0]!.output).toBe('fused');
  });

  it('the first entry takes no output choice', async () => {
    const { ed } = setup();
    await ed.load();
    ed.setOutput(0, 'raw');
    expect(ed.detectors[0]!.output).toBe('fused');
    expect(ed.dirty).toBe(false);
  });

  it('removes an entry', async () => {
    const { ed } = setup();
    await ed.load();
    ed.addDetector('face_scrfd');
    ed.removeDetector(0);
    expect(ed.detectors.map((d) => d.model)).toEqual(['face_scrfd']);
  });

  it('save sends the list with expected_revision, then adopts the new revision', async () => {
    const { ed, deps } = setup();
    await ed.load();
    ed.addDetector('face_scrfd');
    expect(await ed.save()).toBe(true);
    expect(deps.saveIngestProfile).toHaveBeenCalledWith('street', {
      expected_revision: 3,
      description: null,
      body: { detectors: [spec('yolo11_small_trt'), spec('face_scrfd')] },
    });
    expect(ed.doc?.revision).toBe(4);
    expect(ed.dirty).toBe(false);
  });

  it('a 409 keeps the draft and offers the shared conflict choices', async () => {
    const { ed } = setup({
      saveIngestProfile: vi.fn().mockRejectedValue(
        refusal(409, {
          error: 'revision_conflict',
          message: 'Changed by someone else.',
          current_revision: 5,
        }),
      ),
    });
    await ed.load();
    ed.addDetector('face_scrfd');
    expect(await ed.save()).toBe(false);
    expect(ed.conflict).toEqual({
      message: 'Changed by someone else.',
      currentRevision: 5,
    });
    expect(ed.detectors).toHaveLength(2);
    ed.keepMine();
    expect(ed.expectedRevision).toBe(5);
  });

  it('a config.changed event on the ingest_profile axis re-reads a clean draft', async () => {
    const getIngestProfile = vi
      .fn()
      .mockResolvedValueOnce(doc())
      .mockResolvedValue(doc({ revision: 6 }));
    const { ed, emit } = setup({ getIngestProfile });
    ed.start();
    await vi.waitFor(() => expect(ed.doc?.revision).toBe(3));
    emit({
      type: 'config.changed',
      axis: 'ingest_profile',
      name: 'street',
    } as CurationEvent);
    await vi.waitFor(() => expect(ed.doc?.revision).toBe(6));
    ed.stop();
  });
});

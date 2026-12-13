import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { ALL_STAGES, processingView, servedView } from '$lib/test/fixtures/processing';
import { ProcessingEditor, type ProcessingDeps } from './processingController.svelte';

const ALL_ON = ALL_STAGES;

const view = processingView;

function refusal(sentence: string): ApiError {
  return new ApiError(
    422,
    'http://x/processing/preview',
    {
      detail: {
        error: 'processing_invalid',
        message: sentence,
        reason: 'r',
        stage: 'ocr',
      },
    },
    sentence,
  );
}

function deps(over: Partial<ProcessingDeps> = {}): ProcessingDeps {
  return {
    get: vi.fn(async () => view()),
    put: vi.fn(async () => view({ revision: 4 })),
    preview: vi.fn(async () => view()),
    debounceMs: 0,
    ...over,
  };
}

describe('ProcessingEditor', () => {
  it('shows the served effects as they are, whatever the stages say', async () => {
    // Every stage is on, yet the server says text search is lost: the screen shows the server.
    const served = view({
      effects: [
        {
          feature: 'text_search',
          label: 'Text in photos',
          available: false,
          sentence: 'Served: text is not read.',
          needs: ['ocr'],
        },
      ],
    });
    const ed = new ProcessingEditor(deps({ get: vi.fn(async () => served) }));
    await ed.load();
    expect(ed.shown?.effects[0]?.sentence).toBe('Served: text is not read.');
    expect(ed.warnings.map((e) => e.sentence)).toEqual(['Served: text is not read.']);
  });

  it('previews a toggle with the proposal and shows the served answer', async () => {
    const proposed = view({ stages: { ...ALL_ON, ocr: false, faces: false } });
    const d = deps({ preview: vi.fn(async () => proposed) });
    const ed = new ProcessingEditor(d);
    await ed.load();
    await ed.toggle('ocr', false);
    expect(d.preview).toHaveBeenCalledWith(
      { preset: null, stages: { ...ALL_ON, ocr: false } },
      expect.anything(),
    );
    // The server also turned faces off; the screen shows what it served.
    expect(ed.shown?.stages.faces).toBe(false);
    expect(ed.dirty).toBe(true);
  });

  it('previews a preset pick and sends only the preset name', async () => {
    const d = deps();
    const ed = new ProcessingEditor(d);
    await ed.load();
    await ed.pickPreset('photo_library');
    expect(d.preview).toHaveBeenCalledWith(
      { preset: 'photo_library', stages: null },
      expect.anything(),
    );
  });

  it('disables Save on a refusal and shows the served sentence', async () => {
    const d = deps({
      preview: vi.fn(async () => {
        throw refusal('Faces need whole-photo vectors.');
      }),
    });
    const ed = new ProcessingEditor(d);
    await ed.load();
    await ed.toggle('embed_frame', false);
    expect(ed.refusal).toBe('Faces need whole-photo vectors.');
    expect(ed.canSave).toBe(false);
  });

  it('saves the draft against the revision read, and adopts the answer', async () => {
    const d = deps();
    const ed = new ProcessingEditor(d);
    await ed.load();
    await ed.pickPreset('full');
    await ed.toggle('ocr', false);
    expect(ed.canSave).toBe(true);
    expect(await ed.save()).toBe(true);
    expect(d.put).toHaveBeenCalledWith({
      preset: null,
      stages: { ...ALL_ON, ocr: false },
      expected_revision: 3,
    });
    expect(ed.view?.revision).toBe(4);
    expect(ed.dirty).toBe(false);
  });

  it('keeps the served backfill steps after a save and drops them on the next change', async () => {
    const saved = servedView('library_saved_with_backfill');
    const ed = new ProcessingEditor(deps({ put: vi.fn(async () => saved) }));
    await ed.load();
    expect(ed.backfill).toEqual([]);
    await ed.toggle('ocr', false);
    await ed.save();
    expect(ed.backfill.map((s) => s.stage)).toEqual([
      'detect',
      'faces',
      'expressions',
      'near_duplicates',
      'clustering',
    ]);
    await ed.toggle('ocr', true);
    expect(ed.backfill).toEqual([]);
  });

  it('reports a 409 as a conflict and keeps the draft', async () => {
    const conflict = new ApiError(
      409,
      'http://x/processing',
      { detail: { error: 'revision_conflict', message: 'Changed elsewhere.' } },
      'Changed elsewhere.',
    );
    const ed = new ProcessingEditor(
      deps({
        put: vi.fn(async () => {
          throw conflict;
        }),
      }),
    );
    await ed.load();
    await ed.toggle('ocr', false);
    expect(await ed.save()).toBe(false);
    expect(ed.conflict).toBe(true);
    expect(ed.saveError).toBe('Changed elsewhere.');
    expect(ed.dirty).toBe(true);
  });

  it('shows the served sentence when the stored choice cannot be read', async () => {
    const ed = new ProcessingEditor(
      deps({
        get: vi.fn(async () => {
          throw new ApiError(
            409,
            'http://x/processing',
            { detail: { error: 'processing_invalid', message: 'Stored set is broken.' } },
            'Stored set is broken.',
          );
        }),
      }),
    );
    await ed.load();
    expect(ed.loadError).toBe('Stored set is broken.');
  });
});

import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import type { ActivateResponse, ValidationReport } from '$lib/types_config';
import type { IngestProfileList } from '$lib/types_detector';
import {
  IngestProfilePicker,
  type IngestProfilePickerDeps,
} from './ingestProfilePickerController.svelte';

const LIST: IngestProfileList = {
  profiles: [
    {
      name: 'yolo-primary',
      source: 'stored',
      read_only: false,
      revision: 3,
      etag: 'a',
      models: ['yolo11_small_trt'],
      models_heading: 'Detector',
      active: true,
      active_revision: 3,
    },
    {
      name: 'yolo-large',
      source: 'stored',
      read_only: false,
      revision: 2,
      etag: 'b',
      models: ['yolo11_large_trt'],
      models_heading: 'Detector',
      active: false,
    },
  ],
  active: { name: 'yolo-primary', revision: 3 },
  config_revision: 9,
};

const OK_REPORT: ValidationReport = {
  ok: true,
  errors: [],
  warnings: [],
  force_allowed: false,
};

function activated(name: string, revision: number): ActivateResponse {
  return {
    axis: 'ingest_profile',
    active: { name, revision },
    source: 'stored',
    activated_at: null,
    previous: { name: 'yolo-primary', revision: 3 },
    config_revision: 10,
    stale: false,
    applied: [],
    validation: OK_REPORT,
  };
}

function refusal(code: string, message: string, forceAllowed: boolean): ApiError {
  const report: ValidationReport = {
    ok: false,
    errors: [
      {
        code,
        id: code,
        severity: 'error',
        field: 'detectors[0].model',
        message,
        detail: {},
        bypassable: forceAllowed,
      },
    ],
    warnings: [],
    force_allowed: forceAllowed,
  };
  return new ApiError(
    422,
    '/x',
    { detail: { error: 'validation_failed', message: `refused: ${message}`, report } },
    undefined,
  );
}

function setup(over: Partial<IngestProfilePickerDeps> = {}) {
  const deps: IngestProfilePickerDeps = {
    list: vi.fn(async () => structuredClone(LIST)),
    activate: vi.fn(async (name: string) => activated(name, 2)),
    onactivated: vi.fn(async () => {}),
    ...over,
  };
  return { picker: new IngestProfilePicker(deps), deps };
}

describe('IngestProfilePicker', () => {
  it('loads the served list', async () => {
    const { picker } = setup();
    await picker.load();
    expect(picker.list?.profiles.map((p) => p.name)).toEqual([
      'yolo-primary',
      'yolo-large',
    ]);
    expect(picker.loadError).toBeNull();
  });

  it('shows a failed list read as its error, with no list', async () => {
    const { picker } = setup({
      list: vi.fn(async () => {
        throw new ApiError(404, '/x', { detail: 'Not Found' });
      }),
    });
    await picker.load();
    expect(picker.list).toBeNull();
    expect(picker.loadError).toContain('Not Found');
  });

  it('activates the pinned revision with expected_active, re-reads the list and notifies', async () => {
    const { picker, deps } = setup();
    await picker.load();
    const ok = await picker.activate('yolo-large');
    expect(ok).toBe(true);
    expect(deps.activate).toHaveBeenCalledWith('yolo-large', {
      revision: 2,
      expected_active: { name: 'yolo-primary', revision: 3 },
      force: false,
    });
    expect(deps.list).toHaveBeenCalledTimes(2);
    expect(deps.onactivated).toHaveBeenCalledTimes(1);
    expect(picker.refusal).toBeNull();
    expect(picker.lastValidation).toEqual(OK_REPORT);
  });

  it.each([
    [
      'detector_model_not_ready',
      'model yolo11_large_trt is not ready in the frame engine',
    ],
    ['detector_model_unusable', 'model yolo11_large_trt has an unusable output shape'],
    ['frame_engine_unreachable', 'The frame engine is not reachable'],
  ])('renders the served %s refusal verbatim and does not notify', async (code, msg) => {
    const { picker, deps } = setup({
      activate: vi.fn(async () => {
        throw refusal(code, msg, false);
      }),
    });
    await picker.load();
    const ok = await picker.activate('yolo-large');
    expect(ok).toBe(false);
    expect(picker.refusal?.name).toBe('yolo-large');
    expect(picker.refusal?.message).toBe(`refused: ${msg}`);
    expect(picker.refusal?.report?.errors[0].code).toBe(code);
    expect(picker.refusal?.report?.errors[0].message).toBe(msg);
    expect(deps.onactivated).not.toHaveBeenCalled();
    expect(deps.list).toHaveBeenCalledTimes(1);
  });

  it('sends force only when the retry is asked for', async () => {
    const activate = vi
      .fn()
      .mockRejectedValueOnce(refusal('detector_model_not_ready', 'not ready', true))
      .mockResolvedValueOnce(activated('yolo-large', 2));
    const { picker } = setup({ activate });
    await picker.load();
    await picker.activate('yolo-large');
    expect(picker.refusal?.report?.force_allowed).toBe(true);
    expect(activate.mock.calls[0][1].force).toBe(false);
    await picker.activate('yolo-large', true);
    expect(activate.mock.calls[1][1].force).toBe(true);
    expect(picker.refusal).toBeNull();
  });

  it('shows a non-validation refusal as its served text and re-reads on active_conflict', async () => {
    const { picker, deps } = setup({
      activate: vi.fn(async () => {
        throw new ApiError(409, '/x', {
          detail: { error: 'active_conflict', message: 'the active profile changed' },
        });
      }),
    });
    await picker.load();
    await picker.activate('yolo-large');
    expect(picker.refusal?.message).toContain('the active profile changed');
    expect(picker.refusal?.report).toBeNull();
    expect(deps.list).toHaveBeenCalledTimes(2);
  });

  it('refuses a second activation while one is in flight', async () => {
    let release: (v: ActivateResponse) => void = () => {};
    const activate = vi.fn(() => new Promise<ActivateResponse>((r) => (release = r)));
    const { picker } = setup({ activate });
    await picker.load();
    const first = picker.activate('yolo-large');
    expect(picker.activating).toBe('yolo-large');
    expect(await picker.activate('yolo-primary')).toBe(false);
    release(activated('yolo-large', 2));
    await first;
    expect(activate).toHaveBeenCalledTimes(1);
    expect(picker.activating).toBeNull();
  });

  it('reports a failing follow-up as a follow-up failure, not a refused activation', async () => {
    const { picker, deps } = setup({
      onactivated: vi.fn(async () => {
        throw new Error('card read failed');
      }),
    });
    await picker.load();
    const ok = await picker.activate('yolo-large');
    expect(ok).toBe(true);
    expect(deps.activate).toHaveBeenCalledTimes(1);
    expect(picker.refusal).toBeNull();
    expect(picker.followUpError).toContain('card read failed');
    expect(picker.activatedName).toBe('yolo-large');
  });

  it('reports a failing list re-read after an activation as a list error, not a refusal', async () => {
    const list = vi
      .fn()
      .mockResolvedValueOnce(structuredClone(LIST))
      .mockRejectedValueOnce(new ApiError(500, '/x', { detail: 'list down' }));
    const { picker } = setup({ list });
    await picker.load();
    const ok = await picker.activate('yolo-large');
    expect(ok).toBe(true);
    expect(picker.refusal).toBeNull();
    expect(picker.loadError).toContain('list down');
  });

  it('lets the newest load win when an older one resolves last', async () => {
    const resolvers: Array<(l: IngestProfileList) => void> = [];
    const list = vi.fn(() => new Promise<IngestProfileList>((r) => resolvers.push(r)));
    const { picker } = setup({ list });
    const first = picker.load();
    const second = picker.load();
    const fresh = structuredClone(LIST);
    fresh.active = { name: 'yolo-large', revision: 2 };
    resolvers[1](fresh);
    await second;
    resolvers[0](structuredClone(LIST));
    await first;
    expect(picker.list?.active?.name).toBe('yolo-large');
  });

  it.each([
    [404, { detail: 'Profile yolo-large not found' }],
    [409, { detail: { error: 'revision_conflict', message: 'the revision moved' } }],
  ])(
    're-reads the list on a %s refusal and shows the served message',
    async (status, body) => {
      const { picker, deps } = setup({
        activate: vi.fn(async () => {
          throw new ApiError(status, '/x', body);
        }),
      });
      await picker.load();
      await picker.activate('yolo-large');
      expect(deps.list).toHaveBeenCalledTimes(2);
      expect(picker.refusal?.message).toMatch(/not found|revision moved/);
    },
  );

  it('does not re-read the list on a 422 refusal', async () => {
    const { picker, deps } = setup({
      activate: vi.fn(async () => {
        throw refusal('detector_model_not_ready', 'not ready', false);
      }),
    });
    await picker.load();
    await picker.activate('yolo-large');
    expect(deps.list).toHaveBeenCalledTimes(1);
  });

  it('keeps the previous list when a re-read is aborted', async () => {
    const abort = Object.assign(new Error('aborted'), { name: 'AbortError' });
    const list = vi
      .fn()
      .mockResolvedValueOnce(structuredClone(LIST))
      .mockRejectedValueOnce(abort);
    const { picker } = setup({ list });
    await picker.load();
    await picker.load();
    expect(picker.list?.profiles).toHaveLength(2);
    expect(picker.loadError).toBeNull();
  });

  it('reaches a defined state when the only load is aborted', async () => {
    const abort = Object.assign(new Error('aborted'), { name: 'AbortError' });
    const { picker } = setup({ list: vi.fn().mockRejectedValue(abort) });
    await picker.load();
    expect(picker.list).toBeNull();
    expect(picker.loadError).not.toBeNull();
  });
});

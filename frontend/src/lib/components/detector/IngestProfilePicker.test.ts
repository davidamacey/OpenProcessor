import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import IngestProfilePicker from './IngestProfilePicker.svelte';
import { createIngestProfile } from '$lib/api_detector';
import { getConfigVocabulary } from '$lib/api_profiles';
import { goto } from '$app/navigation';
import { IngestProfilePicker as Ctl } from '$lib/detector/ingestProfilePickerController.svelte';
import { ApiError } from '$lib/api_errors';
import type { IngestProfileList } from '$lib/types_detector';

vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$lib/api_detector', async (orig) => ({
  ...(await orig<typeof import('$lib/api_detector')>()),
  createIngestProfile: vi.fn(),
}));
vi.mock('$lib/api_profiles', async (orig) => ({
  ...(await orig<typeof import('$lib/api_profiles')>()),
  getConfigVocabulary: vi.fn(),
}));

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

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
    },
    {
      name: 'yolo-large',
      source: 'stored',
      read_only: false,
      revision: 2,
      etag: 'b',
      models: ['yolo11_large_trt', 'face_scrfd'],
      models_heading: 'Detectors',
      active: false,
    },
  ],
  active: { name: 'yolo-primary', revision: 3 },
  config_revision: 9,
};

async function render(ctl: Ctl, detector?: string): Promise<HTMLDivElement> {
  await ctl.load();
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(IngestProfilePicker, { target, props: { ctl, detector } });
  flushSync();
  return target;
}

const tick = () => new Promise((r) => setTimeout(r, 0));

function refusal(force: boolean): ApiError {
  return new ApiError(422, '/x', {
    detail: {
      error: 'validation_failed',
      message: 'cannot activate',
      report: {
        ok: false,
        force_allowed: force,
        warnings: [],
        errors: [
          {
            code: 'detector_model_not_ready',
            id: 'detector_model_not_ready',
            severity: 'error',
            field: 'detectors[0].model',
            message: 'yolo11_large_trt is not loaded in the frame engine',
            detail: {},
            bypassable: force,
          },
        ],
      },
    },
  });
}

describe('IngestProfilePicker', () => {
  it('lists profiles, marks the active one and offers Activate on the others only', async () => {
    const ctl = new Ctl({
      list: async () => LIST,
      activate: vi.fn(),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    const rows = el.querySelectorAll('[data-testid="ingest-profile-row"]');
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain('yolo-primary');
    expect(rows[0].textContent).toContain('yolo11_small_trt');
    expect(rows[0].textContent).toContain('Active');
    expect(rows[0].querySelector('[data-testid="ingest-profile-activate"]')).toBeNull();
    expect(rows[1].textContent).toContain('yolo11_large_trt');
    expect(rows[1].textContent).toContain('face_scrfd');
    expect(
      rows[1].querySelector('[data-testid="ingest-profile-activate"]'),
    ).not.toBeNull();
  });

  it('shows a profile the server marked invalid with its reason and no Activate', async () => {
    const reason = 'detectors[0].output: the detector output field was retired';
    const ctl = new Ctl({
      list: async () => ({
        ...LIST,
        profiles: [
          ...LIST.profiles,
          {
            ...LIST.profiles[1],
            name: 'old-raw',
            valid: false,
            invalid_reason: reason,
          },
        ],
      }),
      activate: vi.fn(),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    const rows = el.querySelectorAll('[data-testid="ingest-profile-row"]');
    expect(rows).toHaveLength(3);
    expect(
      rows[2].querySelector('[data-testid="ingest-profile-invalid"]')?.textContent,
    ).toContain(reason);
    expect(rows[2].querySelector('[data-testid="ingest-profile-activate"]')).toBeNull();
    expect(rows[1].querySelector('[data-testid="ingest-profile-invalid"]')).toBeNull();
  });

  it('is absent with a served empty list (nothing to choose)', async () => {
    const ctl = new Ctl({
      list: async () => ({ ...LIST, profiles: [] }),
      activate: vi.fn(),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    expect(el.querySelector('[data-testid="ingest-profile-row"]')).toBeNull();
    expect(el.textContent).toContain('No ingest profiles');
  });

  it('shows every model of a profile, in order', async () => {
    const ctl = new Ctl({
      list: async () => ({
        ...LIST,
        profiles: [
          {
            ...LIST.profiles[0],
            models: ['yolo11_small_trt', 'face_scrfd', 'car_type'],
            models_heading: 'Served heading',
          },
        ],
      }),
      activate: vi.fn(),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    const models = [
      ...el.querySelectorAll('[data-testid="ingest-profile-models"] code'),
    ].map((c) => c.textContent);
    expect(models).toEqual(['yolo11_small_trt', 'face_scrfd', 'car_type']);
    expect(
      el.querySelector('[data-testid="ingest-profile-models"]')?.textContent,
    ).toContain('Served heading');
  });

  it('shows the list read error', async () => {
    const ctl = new Ctl({
      list: async () => {
        throw new ApiError(404, '/x', { detail: 'Not Found' });
      },
      activate: vi.fn(),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    expect(
      el.querySelector('[data-testid="ingest-profiles-error"]')?.textContent,
    ).toContain('Not Found');
  });

  it('renders a refusal with the served issue message and no override when not allowed', async () => {
    const ctl = new Ctl({
      list: async () => LIST,
      activate: vi.fn(async () => {
        throw refusal(false);
      }),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    (
      el.querySelector('[data-testid="ingest-profile-activate"]') as HTMLButtonElement
    ).click();
    await tick();
    flushSync();
    const box = el.querySelector('[data-testid="ingest-profile-refusal"]');
    expect(box?.textContent).toContain('cannot activate');
    expect(box?.textContent).toContain(
      'yolo11_large_trt is not loaded in the frame engine',
    );
    expect(box?.textContent).toContain('detector_model_not_ready');
    expect(el.querySelector('[data-testid="ingest-profile-force"]')).toBeNull();
  });

  it('offers Activate anyway only when the served report allows it, and sends force', async () => {
    const activate = vi
      .fn()
      .mockRejectedValueOnce(refusal(true))
      .mockResolvedValueOnce({
        axis: 'ingest_profile',
        active: { name: 'yolo-large', revision: 2 },
        source: 'stored',
        activated_at: null,
        previous: null,
        config_revision: 10,
        stale: false,
        applied: [],
        validation: { ok: true, errors: [], warnings: [], force_allowed: false },
      });
    const ctl = new Ctl({
      list: async () => LIST,
      activate,
      onactivated: async () => {},
    });
    const el = await render(ctl);
    (
      el.querySelector('[data-testid="ingest-profile-activate"]') as HTMLButtonElement
    ).click();
    await tick();
    flushSync();
    const force = el.querySelector(
      '[data-testid="ingest-profile-force"]',
    ) as HTMLButtonElement;
    expect(force).not.toBeNull();
    force.click();
    await tick();
    flushSync();
    expect(activate.mock.calls[1][1].force).toBe(true);
    expect(el.querySelector('[data-testid="ingest-profile-refusal"]')).toBeNull();
  });

  it('names every Activate button after its profile', async () => {
    const ctl = new Ctl({
      list: async () => LIST,
      activate: vi.fn(),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    const btn = el.querySelector('[data-testid="ingest-profile-activate"]');
    expect(btn?.getAttribute('aria-label')).toBe('Activate yolo-large');
  });

  it('announces a refusal as an alert and moves focus to it', async () => {
    const ctl = new Ctl({
      list: async () => LIST,
      activate: vi.fn(async () => {
        throw refusal(false);
      }),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    (
      el.querySelector('[data-testid="ingest-profile-activate"]') as HTMLButtonElement
    ).click();
    await tick();
    flushSync();
    await tick();
    const box = el.querySelector('[data-testid="ingest-profile-refusal"]') as HTMLElement;
    expect(box.getAttribute('role')).toBe('alert');
    expect(box.getAttribute('tabindex')).toBe('-1');
    expect(document.activeElement).toBe(box);
  });

  it('keeps the button focusable and busy state on the list while activating', async () => {
    let release: (v: unknown) => void = () => {};
    const ctl = new Ctl({
      list: async () => LIST,
      activate: vi.fn(() => new Promise((r) => (release = r))) as never,
      onactivated: async () => {},
    });
    const el = await render(ctl);
    const btn = el.querySelector(
      '[data-testid="ingest-profile-activate"]',
    ) as HTMLButtonElement;
    btn.focus();
    btn.click();
    flushSync();
    expect(btn.disabled).toBe(false);
    expect(btn.getAttribute('aria-disabled')).toBe('true');
    expect(document.activeElement).toBe(btn);
    expect(
      el.querySelector('[data-testid="ingest-profile-list"]')?.getAttribute('aria-busy'),
    ).toBe('true');
    btn.click();
    flushSync();
    release({ validation: { ok: true, errors: [], warnings: [], force_allowed: false } });
    await tick();
  });

  it('moves focus to the newly active row after an activation', async () => {
    let active = 'yolo-primary';
    const ctl = new Ctl({
      list: async () => ({
        ...LIST,
        profiles: LIST.profiles.map((p) => ({ ...p, active: p.name === active })),
      }),
      activate: vi.fn(async () => {
        active = 'yolo-large';
        return {
          validation: { ok: true, errors: [], warnings: [], force_allowed: false },
        } as never;
      }),
      onactivated: async () => {},
    });
    const el = await render(ctl);
    const btn = el.querySelector(
      '[data-testid="ingest-profile-activate"]',
    ) as HTMLButtonElement;
    btn.focus();
    btn.click();
    await tick();
    flushSync();
    await tick();
    const row = el.querySelector(
      '[data-testid="ingest-profile-row"][data-name="yolo-large"]',
    );
    expect(row?.getAttribute('data-active')).toBe('true');
    expect(document.activeElement).toBe(row);
  });

  it('does not drop focus to the body when Activate anyway removes its own button', async () => {
    const ctl = new Ctl({
      list: async () => LIST,
      activate: vi
        .fn()
        .mockRejectedValueOnce(refusal(true))
        .mockImplementationOnce(() => new Promise(() => {})) as never,
      onactivated: async () => {},
    });
    const el = await render(ctl);
    (
      el.querySelector('[data-testid="ingest-profile-activate"]') as HTMLButtonElement
    ).click();
    await tick();
    flushSync();
    await tick();
    const force = el.querySelector(
      '[data-testid="ingest-profile-force"]',
    ) as HTMLButtonElement;
    force.focus();
    force.click();
    flushSync();
    await tick();
    expect(document.activeElement).not.toBe(document.body);
    expect(target.contains(document.activeElement)).toBe(true);
  });

  it('puts success warnings in a persistent status region', async () => {
    const ctl = new Ctl({
      list: async () => LIST,
      activate: vi.fn(async () => ({
        validation: {
          ok: true,
          errors: [],
          force_allowed: false,
          warnings: [
            {
              code: 'w',
              id: 'w',
              severity: 'warning',
              field: 'detectors[0].model',
              message: 'slow model',
              detail: {},
              bypassable: false,
            },
          ],
        },
      })) as never,
      onactivated: async () => {},
    });
    const el = await render(ctl);
    const region = el.querySelector('[data-testid="ingest-profile-status"]');
    expect(region?.getAttribute('role')).toBe('status');
    expect(region?.textContent).not.toContain('slow model');
    (
      el.querySelector('[data-testid="ingest-profile-activate"]') as HTMLButtonElement
    ).click();
    await tick();
    flushSync();
    expect(
      el.querySelector('[data-testid="ingest-profile-status"]')?.textContent,
    ).toContain('slow model');
  });

  it('shows a follow-up failure as an alert, not a refusal', async () => {
    const ctl = new Ctl({
      list: async () => LIST,
      activate: vi.fn(async () => ({
        validation: { ok: true, errors: [], warnings: [], force_allowed: false },
      })) as never,
      onactivated: async () => {
        throw new Error('card read failed');
      },
    });
    const el = await render(ctl);
    (
      el.querySelector('[data-testid="ingest-profile-activate"]') as HTMLButtonElement
    ).click();
    await tick();
    flushSync();
    expect(el.querySelector('[data-testid="ingest-profile-refusal"]')).toBeNull();
    const err = el.querySelector('[data-testid="ingest-profile-followup-error"]');
    expect(err?.getAttribute('role')).toBe('alert');
    expect(err?.textContent).toContain('was activated');
  });
});

describe('IngestProfilePicker editor links', () => {
  const ctl = () =>
    new Ctl({ list: async () => LIST, activate: vi.fn(), onactivated: async () => {} });

  it('links every stored row to its editor', async () => {
    const el = await render(ctl());
    const links = [
      ...el.querySelectorAll<HTMLAnchorElement>('[data-testid="ingest-profile-edit"]'),
    ];
    expect(links.map((a) => a.getAttribute('href'))).toEqual([
      '/p/default/settings/ingest-profiles/yolo-primary',
      '/p/default/settings/ingest-profiles/yolo-large',
    ]);
    expect(links[1]!.getAttribute('aria-label')).toBe('Edit yolo-large');
  });

  async function openDialog(el: HTMLElement): Promise<void> {
    vi.mocked(getConfigVocabulary).mockResolvedValue({
      detectors: [{ choice: { id: 'face_scrfd', label: 'face_scrfd' } }],
    } as never);
    (el.querySelector('[data-testid="ingest-profile-new"]') as HTMLButtonElement).click();
    await tick();
    flushSync();
  }

  const field = <T extends HTMLElement>(id: string) =>
    document.querySelector<T>(`[data-testid="${id}"]`)!;

  it('New profile creates with a name and a main detector, then opens the editor', async () => {
    vi.mocked(createIngestProfile).mockResolvedValue({ name: 'my-set' } as never);
    const el = await render(ctl());
    await openDialog(el);
    const confirm = () =>
      [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) =>
        b.textContent!.includes('Create profile'),
      )!;
    expect(confirm().disabled).toBe(true);
    const name = field<HTMLInputElement>('new-profile-name');
    name.value = 'my-set';
    name.dispatchEvent(new Event('input', { bubbles: true }));
    const model = field<HTMLSelectElement>('new-profile-model');
    expect([...model.options].map((o) => o.value)).toEqual(['', 'face_scrfd']);
    model.value = 'face_scrfd';
    model.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(confirm().disabled).toBe(false);
    confirm().click();
    await tick();
    flushSync();
    expect(createIngestProfile).toHaveBeenCalledWith({
      name: 'my-set',
      description: '',
      body: { detectors: [{ model: 'face_scrfd' }] },
    });
    expect(goto).toHaveBeenCalledWith('/p/default/settings/ingest-profiles/my-set');
  });

  it('shows the served refusal of a create and stays open', async () => {
    vi.mocked(createIngestProfile).mockRejectedValue(
      new ApiError(409, '/x', {
        detail: { error: 'name_conflict', message: "'my-set' is already taken" },
      }),
    );
    const el = await render(ctl());
    await openDialog(el);
    const name = field<HTMLInputElement>('new-profile-name');
    name.value = 'my-set';
    name.dispatchEvent(new Event('input', { bubbles: true }));
    const model = field<HTMLSelectElement>('new-profile-model');
    model.value = 'face_scrfd';
    model.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    [...document.querySelectorAll<HTMLButtonElement>('button')]
      .find((b) => b.textContent!.includes('Create profile'))!
      .click();
    await tick();
    flushSync();
    expect(field('new-profile-error').textContent).toContain('already taken');
  });
});

describe('IngestProfilePicker with a detector to add', () => {
  const ctl = () =>
    new Ctl({ list: async () => LIST, activate: vi.fn(), onactivated: async () => {} });

  it('says what to do and carries the detector to the editor', async () => {
    const el = await render(ctl(), 'widgets v1');
    expect(
      el.querySelector('[data-testid="ingest-profile-detector-hint"]')!.textContent,
    ).toContain('widgets v1');
    const link = el.querySelector('[data-testid="ingest-profile-edit"]')!;
    expect(link.getAttribute('href')).toBe(
      '/p/default/settings/ingest-profiles/yolo-primary?detector=widgets%20v1',
    );
  });

  it('a new profile opens its editor with the detector too', async () => {
    vi.mocked(createIngestProfile).mockResolvedValue({ name: 'my-set' } as never);
    vi.mocked(getConfigVocabulary).mockResolvedValue({
      detectors: [{ choice: { id: 'face_scrfd', label: 'face_scrfd' } }],
    } as never);
    const el = await render(ctl(), 'widgets_v1');
    (el.querySelector('[data-testid="ingest-profile-new"]') as HTMLButtonElement).click();
    await tick();
    flushSync();
    const name = document.querySelector<HTMLInputElement>(
      '[data-testid="new-profile-name"]',
    )!;
    name.value = 'my-set';
    name.dispatchEvent(new Event('input', { bubbles: true }));
    const model = document.querySelector<HTMLSelectElement>(
      '[data-testid="new-profile-model"]',
    )!;
    expect(model.value).toBe('');
    model.value = 'face_scrfd';
    model.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    [...document.querySelectorAll<HTMLButtonElement>('button')]
      .find((b) => b.textContent!.includes('Create profile'))!
      .click();
    await tick();
    flushSync();
    expect(goto).toHaveBeenCalledWith(
      '/p/default/settings/ingest-profiles/my-set?detector=widgets_v1',
    );
  });
});

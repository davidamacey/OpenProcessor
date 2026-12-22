/**
 * `/settings/ingest-policy` mounted against stubbed routes: the served
 * policy and detector labels load; an edit schedules one preview of the
 * draft; nothing is saved until the confirm; a 409 offers Reload / Keep my
 * edits; a served `unknown_names` list is shown as a warning.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import IngestPolicyPage from './+page.svelte';
import { servedIngestConfig } from '$lib/test/fixtures/ingestConfig';
import { visit } from '$lib/test/pageState.svelte';
import { goto } from '$app/navigation';

vi.mock('$app/state', () => import('$lib/test/pageState.svelte'));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

const POLICY = {
  detect: { class_resolution: 'proposal', classes: null, exclude_classes: [] },
  embedding: { mode: 'all', classes: [] },
  revision: 4,
};
const PREVIEW = {
  total_items: 100,
  scanned: 80,
  truncated: true,
  would_embed: 40,
  would_not_embed: 60,
  embedded_because_labeled: 7,
  estimated_vector_mb: 1.5,
  by_class: [
    {
      name: 'blue widget',
      display_name: 'Blue widget',
      would_embed: 40,
      would_not_embed: 60,
    },
  ],
};

let requests: { method: string; url: string; body: unknown }[];
let putResponse: () => Response;
let previewGate: Promise<void> | null;
let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);

let profiles: Record<string, unknown>[];

beforeEach(() => {
  profiles = [];
  visit('/p/default/settings/ingest-policy');
  vi.mocked(goto).mockReset();
  requests = [];
  previewGate = null;
  putResponse = () => json({ ...POLICY, revision: 5, unknown_names: [] });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const u = String(url);
      const method = init.method ?? 'GET';
      requests.push({
        method,
        url: u,
        body: init.body ? JSON.parse(String(init.body)) : undefined,
      });
      if (u.endsWith('/ingest/policy/preview')) {
        if (previewGate) await previewGate;
        return json(PREVIEW);
      }
      if (u.endsWith('/ingest/policy') && method === 'PUT') return putResponse();
      if (u.endsWith('/ingest/policy')) return json(POLICY);
      if (u.endsWith('/ingest_profiles')) {
        return json({
          profiles,
          active: { name: 'yolo-primary', revision: 3 },
          config_revision: 9,
        });
      }
      if (u.endsWith('/ingest_profiles/active')) {
        return json({
          axis: 'ingest_profile',
          active: { name: 'yolo-primary', revision: 3 },
          source: 'stored',
          activated_at: null,
          previous: null,
          config_revision: 9,
          stale: false,
          applied: [],
        });
      }
      if (u.endsWith('/ingest/config')) {
        return json(
          servedIngestConfig({
            detector: {
              model: 'm',
              display_name: 'm',
              version: '1',
              input_size: 640,
              assigns_class: false,
              confidence_floor_applies: false,
              n_labels: 1,
              labels: [{ class_id: 0, name: 'widget', slug: 'widget' }],
            },
          }),
        );
      }
      return json({}, 404);
    }),
  );
  target = document.createElement('div');
  document.body.appendChild(target);
});

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target.remove();
  vi.unstubAllGlobals();
});

async function mountPage() {
  instance = mount(IngestPolicyPage, { target });
  await vi.waitFor(() => {
    flushSync();
    expect(q('ingest-policy-form')).not.toBeNull();
  });
}

async function chooseMode(mode: string) {
  const sel = q('policy-mode') as HTMLSelectElement;
  sel.value = mode;
  sel.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
}

const puts = () => requests.filter((r) => r.method === 'PUT');

describe('ingest policy page', () => {
  it('loads the served policy and previews it once', async () => {
    await mountPage();
    expect(q('active-ingest-profile-name')?.textContent).toContain('yolo-primary');
    expect(q('active-ingest-profile-name')?.textContent).toContain('revision 3');
    expect(document.querySelector('[data-testid="policy-detector-section"]')).toBeNull();
    expect((q('policy-mode') as HTMLSelectElement).value).toBe('all');
    await vi.waitFor(() => {
      flushSync();
      expect(q('policy-preview-summary')?.textContent).toContain(
        '40 of 100 stored detections would be embedded, about 1.5 MB',
      );
    });
    expect(q('policy-preview-truncated')?.textContent).toContain(
      'Estimated from 80 detections',
    );
    expect(q('policy-preview-labeled')?.textContent).toContain(
      '7 embed only because a human or validated label always embeds',
    );
    expect(q('policy-preview')?.textContent).toContain('Blue widget');
    expect(target.textContent).toContain('already stored');
    expect(requests.filter((r) => r.url.endsWith('/ingest/policy/preview'))).toHaveLength(
      1,
    );
  });

  it('marks the shown preview stale while a newer one is computed', async () => {
    await mountPage();
    await vi.waitFor(() => {
      flushSync();
      expect(q('policy-preview-summary')).not.toBeNull();
    });
    expect(q('policy-preview-stale')).toBeNull();
    let release!: () => void;
    previewGate = new Promise<void>((r) => (release = r));
    await chooseMode('none');
    flushSync();
    expect(q('policy-preview-stale')).not.toBeNull();
    previewGate = null;
    release();
    await vi.waitFor(() => {
      flushSync();
      expect(q('policy-preview-stale')).toBeNull();
    });
  });

  it('saves only after the confirm, with expected_revision', async () => {
    await mountPage();
    await chooseMode('selected');
    q('policy-save')!.click();
    flushSync();
    expect(puts()).toHaveLength(0);
    const confirm = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Save policy' && b !== q('policy-save'),
    )!;
    confirm.click();
    await vi.waitFor(() => expect(puts()).toHaveLength(1));
    expect(puts()[0]!.body).toMatchObject({
      embedding: { mode: 'selected' },
      expected_revision: 4,
    });
  });

  it('shows a served unknown_names warning after a save', async () => {
    putResponse = () => json({ ...POLICY, revision: 5, unknown_names: ['gizmo'] });
    await mountPage();
    await chooseMode('selected');
    q('policy-save')!.click();
    flushSync();
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Save policy' && b !== q('policy-save'))!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('policy-unknown-names')?.textContent).toContain('gizmo');
    });
  });

  it('offers Reload and Keep my edits on a 409', async () => {
    putResponse = () =>
      json(
        { detail: { error: 'revision_conflict', message: 'Policy is at revision 6.' } },
        409,
      );
    await mountPage();
    await chooseMode('selected');
    q('policy-save')!.click();
    flushSync();
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Save policy' && b !== q('policy-save'))!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('policy-conflict')).not.toBeNull();
    });
    expect(q('policy-conflict')!.textContent).toContain('Policy is at revision 6.');
    expect(q('policy-reload')).not.toBeNull();
    expect(q('policy-keep')).not.toBeNull();
  });

  it('shows the served 422 reasons verbatim', async () => {
    putResponse = () =>
      json(
        {
          detail: {
            error: 'detector_not_servable',
            message: 'Not servable.',
            reasons: ['no labels file'],
          },
        },
        422,
      );
    await mountPage();
    await chooseMode('selected');
    q('policy-save')!.click();
    flushSync();
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Save policy' && b !== q('policy-save'))!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('policy-save-error')?.textContent).toContain('no labels file');
    });
  });
  it('renders the backend-shaped 422 (short message, distinct reasons) as one line each', async () => {
    const problem = "'det_v2' is not loaded and ready on the frame engine";
    putResponse = () =>
      json(
        {
          detail: {
            error: 'detector_not_servable',
            message: 'This detector cannot be served.',
            reasons: [problem, 'input size must be 640'],
          },
        },
        422,
      );
    await mountPage();
    await chooseMode('selected');
    q('policy-save')!.click();
    flushSync();
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Save policy' && b !== q('policy-save'))!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('policy-save-error')).not.toBeNull();
    });
    const lines = [...q('policy-save-error')!.querySelectorAll('p')].map((p) =>
      p.textContent?.trim(),
    );
    expect(lines).toEqual([
      'This detector cannot be served.',
      problem,
      'input size must be 640',
    ]);
  });
});

describe('ingest policy page opened with a detector to add', () => {
  const profile = (over: Record<string, unknown> = {}) => ({
    name: 'yolo-primary',
    source: 'stored',
    read_only: false,
    revision: 3,
    etag: 'a',
    models: ['yolo'],
    models_heading: 'Detector',
    active: true,
    ...over,
  });

  it('goes on to the editor of the active profile with the detector', async () => {
    profiles = [profile()];
    visit('/p/default/settings/ingest-policy?detector=widgets_v1');
    await mountPage();
    await vi.waitFor(() =>
      expect(goto).toHaveBeenCalledWith(
        '/p/default/settings/ingest-profiles/yolo-primary?detector=widgets_v1',
        { replaceState: true },
      ),
    );
  });

  it('stays, with the hint, when the active profile cannot be edited', async () => {
    profiles = [profile({ read_only: true })];
    visit('/p/default/settings/ingest-policy?detector=widgets_v1');
    await mountPage();
    await vi.waitFor(() => {
      flushSync();
      expect(q('ingest-profile-detector-hint')).not.toBeNull();
    });
    expect(goto).not.toHaveBeenCalled();
  });

  it('without a detector nothing moves', async () => {
    profiles = [profile()];
    await mountPage();
    await vi.waitFor(() => {
      flushSync();
      expect(q('ingest-profile-list')).not.toBeNull();
    });
    expect(goto).not.toHaveBeenCalled();
    expect(q('ingest-profile-detector-hint')).toBeNull();
  });
});

/**
 * `/settings/processing` mounted against stubbed routes: the served view renders (presets, rows,
 * effects, linked, always); a toggle asks the server to preview and shows the served answer; a
 * refusal shows its sentence and turns Save off; a save goes only after the confirm.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import ProcessingPage from './+page.svelte';
import {
  ALL_STAGES,
  effect,
  processingView,
  servedView,
} from '$lib/test/fixtures/processing';
import { videoView } from '$lib/test/fixtures/processingVideo';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/projectPaths', async (orig) => ({
  ...(await orig<typeof import('$lib/projectPaths')>()),
  projectHref: (p: string) => `/p/demo${p}`,
}));

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

let requests: { method: string; url: string; body: unknown }[];
let previewAnswer: () => Response;
let putAnswer: () => Response;
let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);

beforeEach(() => {
  requests = [];
  previewAnswer = () => json(processingView());
  putAnswer = () => json(processingView({ revision: 4 }));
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
      if (u.endsWith('/processing/video/preview')) return json(videoView());
      if (u.endsWith('/processing/video')) return json(videoView());
      if (u.endsWith('/processing/preview')) return previewAnswer();
      if (u.endsWith('/processing') && method === 'PUT') return putAnswer();
      if (u.endsWith('/reprocess'))
        return json({
          dry_run: false,
          scopes: [],
          job: { job_id: 'j1', status: 'queued' },
        });
      if (u.endsWith('/jobs/j1'))
        return json({
          id: 'j1',
          kind: 'reprocess',
          status: 'completed',
          error_message: null,
        });
      if (u.endsWith('/processing')) return json(processingView());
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
  instance = mount(ProcessingPage, { target });
  await vi.waitFor(() => {
    flushSync();
    expect(q('processing-picker')).not.toBeNull();
  });
}

async function untick(stage: string) {
  q(`stage-switch-${stage}`)!.click();
  await vi.waitFor(() => {
    flushSync();
    expect(requests.some((r) => r.url.endsWith('/preview'))).toBe(true);
  });
}

describe('processing page', () => {
  it('renders the served presets, always-runs and linked rows', async () => {
    await mountPage();
    expect(q('preset-card-full')).not.toBeNull();
    expect(q('preset-card-custom')).toBeNull();
    expect(q('processing-always-decode')!.textContent).toContain('Decoding');
    expect(q('processing-linked-plate_text')!.textContent).toContain(
      'in its own section',
    );
    expect(q('processing-linked-video')).not.toBeNull();
  });

  it('shows the served warning from a preview, not one worked out here', async () => {
    previewAnswer = () =>
      json(
        processingView({
          stages: { ...ALL_STAGES, ocr: false },
          effects: [effect({ available: false, sentence: 'Served: text is lost.' })],
        }),
      );
    await mountPage();
    await untick('ocr');
    await vi.waitFor(() => {
      flushSync();
      expect(q('processing-effect-text_search')!.textContent).toContain(
        'Served: text is lost.',
      );
    });
    expect(requests.find((r) => r.url.endsWith('/preview'))!.body).toEqual({
      preset: null,
      stages: { ...ALL_STAGES, ocr: false },
    });
  });

  it('turns Save off on a refusal and shows the served sentence', async () => {
    previewAnswer = () =>
      json(
        {
          detail: {
            error: 'processing_invalid',
            message: 'Faces need whole-photo vectors.',
            reason: 'needs',
            stage: 'faces',
          },
        },
        422,
      );
    await mountPage();
    await untick('embed_frame');
    await vi.waitFor(() => {
      flushSync();
      expect(q('processing-refusal')!.textContent).toContain(
        'Faces need whole-photo vectors.',
      );
    });
    const save = document.querySelector<HTMLButtonElement>(
      '[data-testid="save-bar"] .btn-primary',
    )!;
    expect(save.getAttribute('aria-disabled')).toBe('true');
  });

  it('saves only after the confirm, against the revision read', async () => {
    await mountPage();
    await untick('ocr');
    await vi.waitFor(() => {
      flushSync();
      expect(
        document
          .querySelector<HTMLButtonElement>('[data-testid="save-bar"] .btn-primary')!
          .getAttribute('aria-disabled'),
      ).not.toBe('true');
    });
    document
      .querySelector<HTMLButtonElement>('[data-testid="save-bar"] .btn-primary')!
      .click();
    flushSync();
    expect(requests.filter((r) => r.method === 'PUT')).toHaveLength(0);
    const confirm = [
      ...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button'),
    ].find((b) => b.textContent?.trim() === 'Save')!;
    confirm.click();
    await vi.waitFor(() => {
      expect(requests.filter((r) => r.method === 'PUT')).toHaveLength(1);
    });
    expect(requests.find((r) => r.method === 'PUT')!.body).toMatchObject({
      expected_revision: 3,
      preset: null,
    });
  });

  it('after a save that turned stages on, shows the served steps and runs one as served', async () => {
    const saved = servedView('library_saved_with_backfill');
    putAnswer = () => json(saved);
    await mountPage();
    await untick('ocr');
    await vi.waitFor(() => {
      flushSync();
      expect(
        document
          .querySelector<HTMLButtonElement>('[data-testid="save-bar"] .btn-primary')!
          .getAttribute('aria-disabled'),
      ).not.toBe('true');
    });
    document
      .querySelector<HTMLButtonElement>('[data-testid="save-bar"] .btn-primary')!
      .click();
    flushSync();
    [...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button')]
      .find((b) => b.textContent?.trim() === 'Save')!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('backfill-step-detect')).not.toBeNull();
    });
    expect(q('backfill-step-detect')!.textContent).toContain(saved.backfill[0]!.sentence);
    q('backfill-run-detect')!.click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('backfill-status-detect')!.textContent).toContain('completed');
    });
    expect(requests.find((r) => r.url.endsWith('/reprocess'))!.body).toEqual(
      saved.backfill[0]!.suggested_reprocess,
    );
  });

  it('shows the video section of a library, read from its own route', async () => {
    await mountPage();
    await vi.waitFor(() => {
      flushSync();
      expect(q('video-processing-custom')).not.toBeNull();
    });
    expect(q('preset-card-find_in_videos')).not.toBeNull();
    expect(requests.some((r) => r.url.endsWith('/processing/video'))).toBe(true);
  });

  it('leaves the video section out of a workspace', async () => {
    const ws = servedView('workspace_detect_cluster_label');
    const original = globalThis.fetch;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        requests.push({
          method: init?.method ?? 'GET',
          url: String(url),
          body: undefined,
        });
        return json(ws);
      }),
    );
    await mountPage();
    flushSync();
    expect(q('video-processing')).toBeNull();
    expect(requests.some((r) => r.url.includes('/processing/video'))).toBe(false);
    vi.stubGlobal('fetch', original);
  });
});

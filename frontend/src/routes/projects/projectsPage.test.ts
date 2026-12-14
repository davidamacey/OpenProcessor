/**
 * `/projects` mounted against a stubbed `fetch`: every row action is
 * gated on served flags only, and each dialog renders the server's own refusal — including
 * `revision_conflict` → reload → resubmit with the fresh revision, and
 * the delete dry run's `blocking` reasons.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
const pageState = vi.hoisted(() => ({
  page: { url: new URL('http://x/projects'), data: {} as Record<string, unknown> },
}));
vi.mock('$app/state', () => pageState);

import Page from './+page.svelte';
import { API_PREFIX } from '$lib/api';
import { aboutStore } from '$stores/about.svelte';
import { projectPauseStore } from '$stores/projectPause.svelte';
import { projectsStore } from '$stores/projects.svelte';
import { toastStore } from '$stores/toast.svelte';
import {
  TEST_LIMITS,
  testProject,
  testProjectsResponse,
} from '$lib/test/fixtures/projects';
import type { ProjectSummary } from '$lib/types_projects';
import type { AboutInfo } from '$contracts/ts/libraryWire';

const DEFAULT = testProject({
  slug: 'default',
  prefix: API_PREFIX,
  is_default: true,
  deletable: false,
  display_name: 'Default',
});
const ALPHA = testProject({ slug: 'alpha', display_name: 'Alpha', revision: 4 });
const OLD = testProject({ slug: 'old', status: 'archived', writable: false });
const WIP = testProject({
  slug: 'wip',
  status: 'building',
  writable: false,
  selectable: false,
});

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

const ABOUT: AboutInfo = {
  product: 'OpenProcessor',
  release_version: '0.7.0',
  commit: '0123456',
  build_date: '2026-12-05T10:00:00Z',
  api_version: 'v1',
  license_id: 'AGPL-3.0-or-later',
  license_name: 'GNU Affero General Public License v3.0 or later',
  copyright: 'Copyright (c) OpenProcessor Contributors',
  source_url: 'https://example.test/source',
  docs_url: 'https://example.test/docs',
  license_path: '/curation/about/license',
  notices_path: '/curation/about/notices',
  features: [],
};

type Handler = (url: string, init: RequestInit) => Response | undefined;
let listed: ProjectSummary[];
let handler: Handler = () => undefined;
let writes: { method: string; url: string; body: unknown }[] = [];
/** The served per-project pause flag, carried on the `GET /projects` rows. */
let paused: Record<string, boolean> = {};
/** What `GET /projects/combine/<sentinel>` answers (the P4 gate probe). */
let combineProbes = 0;
/** Served `limits.cloneable_axes` override (null = the fixture's own). */
let cloneAxes: string[] | null = null;

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;

function q<T extends Element = HTMLElement>(testId: string): T | null {
  const row = /^project-(?:edit|clone|pause|resume|archive|unarchive|delete)-(.+)$/.exec(
    testId,
  );
  if (row) {
    // The row actions live in the More menu: open it first (a no-op when it has no actions).
    const trigger = document.querySelector<HTMLElement>(
      `[data-testid="project-more-${row[1]}"] button`,
    );
    if (trigger && trigger.getAttribute('aria-expanded') !== 'true') {
      trigger.click();
      flushSync();
    }
  }
  return document.querySelector<T>(`[data-testid="${testId}"]`);
}

async function render(): Promise<void> {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(Page, { target });
  flushSync();
  await vi.waitFor(() => expect(q('project-row-default')).not.toBeNull());
}

function click(testId: string): void {
  q<HTMLElement>(testId)!.click();
  flushSync();
}

function type(testId: string, value: string): void {
  const el = q<HTMLInputElement>(testId)!;
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

function submit(testId: string): void {
  q<HTMLButtonElement>(testId)!.closest('form')!.requestSubmit();
  flushSync();
}

class FakeEventSource {
  static all: FakeEventSource[] = [];
  listeners = new Map<string, ((ev: MessageEvent) => void)[]>();
  onopen: (() => void) | null = null;
  onerror: ((e: Event) => void) | null = null;
  closed = false;
  constructor(public url: string) {
    FakeEventSource.all.push(this);
  }
  addEventListener(t: string, fn: (ev: MessageEvent) => void): void {
    this.listeners.set(t, [...(this.listeners.get(t) ?? []), fn]);
  }
  emit(t: string, data: unknown): void {
    for (const fn of this.listeners.get(t) ?? [])
      fn({ data: JSON.stringify(data) } as MessageEvent);
  }
  close(): void {
    this.closed = true;
  }
}

beforeEach(() => {
  pageState.page.url = new URL('http://x/projects');
  pageState.page.data = {};
  FakeEventSource.all = [];
  vi.stubGlobal('EventSource', FakeEventSource);
  listed = [DEFAULT, ALPHA, OLD, WIP];
  handler = () => undefined;
  writes = [];
  paused = {};
  combineProbes = 0;
  cloneAxes = null;
  projectPauseStore.reset();
  aboutStore.reset();
  toastStore.toasts = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init: RequestInit = {}) => {
      const method = init.method ?? 'GET';
      const u = String(url);
      if (method === 'GET' && /\/projects(\?|$)/.test(u)) {
        return json(
          testProjectsResponse(
            listed.map((p) => ({ ...p, paused: paused[p.slug] ?? false })),
            {
              ...(cloneAxes
                ? { limits: { ...TEST_LIMITS, cloneable_axes: cloneAxes } }
                : {}),
            },
          ),
        );
      }
      // The About dialog's read: answered here so an unrouted 500 is not retried into a later test's `writes`.
      if (method === 'GET' && /\/about$/.test(u)) return json(ABOUT);
      if (method === 'GET' && /\/projects\/combine\/[^/?]+$/.test(u)) {
        combineProbes += 1;
        return json({ detail: 'Not Found' }, 404);
      }
      writes.push({
        method,
        url: u,
        body: init.body ? JSON.parse(String(init.body)) : undefined,
      });
      return handler(u, init) ?? json({ detail: 'unrouted' }, 500);
    }),
  );
});

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target?.remove();
  vi.unstubAllGlobals();
  projectsStore.select(DEFAULT);
});

describe('row actions follow served flags only', () => {
  it('offers exactly what each served project allows', async () => {
    await render();
    // default: selectable + writable, but deletable: false.
    expect(q('project-open-default')).not.toBeNull();
    expect(q('project-archive-default')).not.toBeNull();
    expect(q('project-delete-default')).toBeNull();
    // alpha: active and deletable.
    expect(q('project-delete-alpha')).not.toBeNull();
    expect(q('project-clone-alpha')).not.toBeNull();
    // archived: selectable but not writable → Unarchive, no Archive/Copy.
    expect(q('project-unarchive-old')).not.toBeNull();
    expect(q('project-archive-old')).toBeNull();
    expect(q('project-clone-old')).toBeNull();
    // building: not selectable → nothing to open, edit or archive.
    expect(q('project-open-wip')).toBeNull();
    expect(q('project-edit-wip')).toBeNull();
    expect(q('project-unarchive-wip')).toBeNull();
    expect(q('project-status-wip')!.textContent).toBe('Building');
    expect(q('project-open-alpha')!.getAttribute('href')).toBe('/p/alpha/dashboard');
  });

  it('a building project shows a disabled "Building…" instead of Open, and an active one shows Open', async () => {
    listed = [
      DEFAULT,
      testProject({
        slug: 'wip',
        status: 'building',
        selectable: false,
        writable: false,
      }),
    ];
    await render();
    const building = q<HTMLButtonElement>('project-building-wip')!;
    expect(building.textContent).toContain('Building');
    expect(building.disabled).toBe(true);
    expect(q('project-open-wip')).toBeNull();
    expect(q('project-open-default')).not.toBeNull();
  });

  it('explains the Images, Items and Validated columns', async () => {
    await render();
    const heads = [...document.querySelectorAll('[data-testid="projects-table"] th')];
    const help = (name: string) =>
      heads.find((h) => h.textContent?.trim() === name)?.getAttribute('title');
    expect(help('Images')).toBeTruthy();
    expect(help('Items')).toBeTruthy();
    expect(help('Validated')).toContain('confirmed');
  });

  it('the row actions are one More menu, closed until opened', async () => {
    listed = [DEFAULT, testProject({ slug: 'alpha' })];
    await render();
    expect(document.querySelector('[data-testid="project-edit-alpha"]')).toBeNull();
    document
      .querySelector<HTMLElement>('[data-testid="project-more-alpha"] button')!
      .click();
    flushSync();
    expect(document.querySelector('[data-testid="project-edit-alpha"]')).not.toBeNull();
    expect(document.querySelector('[data-testid="project-delete-alpha"]')).not.toBeNull();
  });

  it('names each row act for its project, and labels the search box in words', async () => {
    listed = [DEFAULT, testProject({ slug: 'alpha', display_name: 'Alpha cars' })];
    await render();
    expect(q('project-open-alpha')!.getAttribute('aria-label')).toBe('Open Alpha cars');
    expect(
      document
        .querySelector('[data-testid="project-more-alpha"] button')!
        .getAttribute('aria-label'),
    ).toBe('More actions for Alpha cars');
    const search = q<HTMLInputElement>('projects-search')!;
    expect(search.closest('label')!.textContent).toContain('Find a project');
    expect(search.hasAttribute('aria-label')).toBe(false);
  });

  it('Archive / Unarchive read the served archivable / unarchivable, not status', async () => {
    // Flags that contradict what status/writable would suggest: the served
    // flags win, so no client-side inference can survive this test.
    listed = [
      DEFAULT,
      testProject({ slug: 'pinned', status: 'active', archivable: false }),
      testProject({
        slug: 'frozen',
        status: 'archived',
        writable: false,
        unarchivable: false,
      }),
      testProject({
        slug: 'odd',
        status: 'building',
        writable: false,
        selectable: false,
        unarchivable: true,
      }),
    ];
    await render();
    expect(q('project-archive-pinned')).toBeNull();
    expect(q('project-clone-pinned')).not.toBeNull();
    expect(q('project-unarchive-frozen')).toBeNull();
    expect(q('project-unarchive-odd')).not.toBeNull();
  });
});

describe('account menu', () => {
  it('is in the header for a signed-in person, so a member can reach the account', async () => {
    pageState.page.data = {
      session: { user: { display_name: 'Ben', role: 'user', role_label: 'Member' } },
    };
    await render();
    const trigger = q<HTMLButtonElement>('account-menu')!;
    expect(trigger.closest('header')).not.toBeNull();
    expect(trigger.getAttribute('aria-label')).toBe('Account: Ben');
    trigger.click();
    flushSync();
    expect(q('account-menu-account')!.getAttribute('href')).toBe('/account');
    q('account-menu-about')!.click();
    flushSync();
    expect(q('about-library')).not.toBeNull();
  });

  it('is absent without a session', async () => {
    pageState.page.data = {};
    await render();
    expect(q('account-menu')).toBeNull();
  });
});

describe('back link', () => {
  it('is the page header back link to the project that was open, not a link in the top bar', async () => {
    await render();
    const back = q<HTMLAnchorElement>('page-back')!;
    expect(back.textContent!.trim()).toBe('Default');
    expect(back.getAttribute('href')).toContain('/p/default/dashboard');
    expect(q('projects-back')).toBeNull();
  });
});

describe('create', () => {
  it('opens the create dialog on the kind a /projects?create=<kind> link asks for', async () => {
    pageState.page.url = new URL('http://x/projects?create=library');
    await render();
    await vi.waitFor(() => expect(q('create-project-dialog')).not.toBeNull());
    const checked = q('create-project-kind')!.querySelector(
      '[role="radio"][aria-checked="true"]',
    );
    expect(checked!.textContent!.trim()).toBe('Photo library');
  });

  it('puts focus on New project when the link-opened dialog closes', async () => {
    // Arriving by the space switch's link, the opener was on the screen left behind, so focus
    // would fall to the body; this page has no top bar to hand it back to.
    pageState.page.url = new URL('http://x/projects?create=workspace');
    await render();
    await vi.waitFor(() => expect(q('create-project-dialog')).not.toBeNull());
    q('create-project-dialog')!.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }),
    );
    await vi.waitFor(() => expect(q('create-project-dialog')).toBeNull());
    await vi.waitFor(() => expect(document.activeElement).toBe(q('projects-create')));
  });

  it('stays closed without the link, and a workspace link opens on a workspace', async () => {
    await render();
    expect(q('create-project-dialog')).toBeNull();
    unmount(instance!);
    instance = null;
    target.remove();
    pageState.page.url = new URL('http://x/projects?create=workspace');
    await render();
    await vi.waitFor(() => expect(q('create-project-dialog')).not.toBeNull());
    const checked = q('create-project-kind')!.querySelector(
      '[role="radio"][aria-checked="true"]',
    );
    expect(checked!.textContent!.trim()).toBe('Labeling workspace');
  });

  it('renders a served refusal verbatim in the dialog', async () => {
    handler = () =>
      json(
        {
          detail: {
            error: 'slug_taken',
            message: "a project named 'alpha' already exists",
          },
        },
        409,
      );
    await render();
    click('projects-create');
    type('create-project-slug', 'alpha');
    type('create-project-name', 'Alpha again');
    submit('create-project-submit');
    await vi.waitFor(() =>
      expect(q('create-project-error')?.textContent).toBe(
        "a project named 'alpha' already exists",
      ),
    );
    expect(writes[0]).toMatchObject({
      method: 'POST',
      body: { slug: 'alpha', display_name: 'Alpha again', description: '' },
    });
  });

  it('flags a served reserved slug before submit, without blocking it', async () => {
    await render();
    click('projects-create');
    type('create-project-slug', 'projects');
    expect(q('create-project-slug-hint')!.textContent).toContain('reserved');
  });

  it('creates and toasts the served 201 warnings', async () => {
    handler = () =>
      json(
        {
          project: testProject({ slug: 'beta', display_name: 'Beta' }),
          warnings: [{ code: 'label_conflicts', message: 'served: labels differ' }],
        },
        201,
      );
    await render();
    click('projects-create');
    type('create-project-slug', 'beta');
    type('create-project-name', 'Beta');
    submit('create-project-submit');
    await vi.waitFor(() => expect(q('create-project-dialog')).toBeNull());
    expect(toastStore.toasts.map((t) => t.text)).toContain('served: labels differ');
  });
});

describe('edit', () => {
  it('a revision_conflict offers a reload, after which the save carries the fresh revision', async () => {
    let conflictOnce = true;
    handler = (_url, init) => {
      if (init.method !== 'PATCH') return undefined;
      if (conflictOnce) {
        conflictOnce = false;
        listed = [DEFAULT, { ...ALPHA, revision: 9 }, OLD, WIP];
        return json(
          {
            detail: {
              error: 'revision_conflict',
              message: 'expected revision 4, current is 9',
            },
          },
          409,
        );
      }
      return json({ project: { ...ALPHA, revision: 10, display_name: 'Renamed' } });
    };
    await render();
    click('project-edit-alpha');
    type('edit-project-name', 'Renamed');
    submit('edit-project-submit');
    await vi.waitFor(() =>
      expect(q('edit-project-error')?.textContent).toContain(
        'expected revision 4, current is 9',
      ),
    );
    expect(q<HTMLButtonElement>('edit-project-submit')!.disabled).toBe(true);
    click('edit-project-reload');
    await vi.waitFor(() => expect(q('edit-project-reload')).toBeNull());
    // The operator's edit survives the reload.
    expect(q<HTMLInputElement>('edit-project-name')!.value).toBe('Renamed');
    submit('edit-project-submit');
    await vi.waitFor(() => expect(q('edit-project-dialog')).toBeNull());
    expect(writes.map((w) => w.body)).toEqual([
      { display_name: 'Renamed', expected_revision: 4 },
      { display_name: 'Renamed', expected_revision: 9 },
    ]);
  });
});

describe('delete', () => {
  it('shows the served blocking reasons and no confirm field while anything blocks', async () => {
    handler = (url) =>
      url.includes('dry_run=true')
        ? json({
            dirs: [],
            promoted_models: [],
            mlflow_experiment: 'alpha',
            running_jobs: [{ id: 'j1' }],
            referenced_by: [],
            blocking: ['project_busy'],
            blocking_detail: [
              { code: 'project_busy', message: '1 job(s) still running' },
            ],
          })
        : undefined;
    await render();
    click('project-delete-alpha');
    await vi.waitFor(() =>
      expect(q('delete-project-blocking')?.textContent).toContain(
        '1 job(s) still running',
      ),
    );
    expect(q('delete-project-confirm')).toBeNull();
    expect(q<HTMLButtonElement>('delete-project-submit')!.disabled).toBe(true);
    expect(q('delete-project-report')!.textContent).toContain('experiment');
  });

  it('sends the typed slug as confirm and renders a served refusal verbatim', async () => {
    handler = (url) => {
      if (url.includes('dry_run=true')) {
        return json({
          dirs: [],
          promoted_models: [],
          mlflow_experiment: 'alpha',
          running_jobs: [],
          referenced_by: [],
          blocking: [],
          blocking_detail: [],
        });
      }
      return json(
        {
          detail: {
            error: 'project_protected',
            message: 'This project can be archived but not deleted.',
          },
        },
        409,
      );
    };
    await render();
    click('project-delete-alpha');
    await vi.waitFor(() => expect(q('delete-project-confirm')).not.toBeNull());
    type('delete-project-confirm', 'alpha');
    submit('delete-project-submit');
    await vi.waitFor(() =>
      expect(q('delete-project-error')?.textContent).toBe(
        'This project can be archived but not deleted.',
      ),
    );
    expect(writes.map((w) => [w.method, w.url])).toEqual([
      ['DELETE', `${API_PREFIX}/projects/alpha?dry_run=true`],
      ['DELETE', `${API_PREFIX}/projects/alpha?confirm=alpha`],
    ]);
  });
});

describe('pipeline pause', () => {
  it('shows the served per-row flag with no per-row pause reads', async () => {
    paused = { alpha: true };
    await render();
    await vi.waitFor(() => expect(q('project-paused-alpha')).not.toBeNull());
    expect(q('project-paused-default')).toBeNull();
    // Writable rows offer the opposite of the served flag; the archived
    // row shows no control.
    expect(q('project-resume-alpha')).not.toBeNull();
    expect(q('project-pause-alpha')).toBeNull();
    expect(q('project-pause-default')).not.toBeNull();
    expect(q('project-pause-old')).toBeNull();
    expect(q('project-resume-old')).toBeNull();
    expect(writes).toEqual([]);
  });

  it("pause is confirm-gated, POSTs the row's served prefix, and shows the chip", async () => {
    handler = (u) =>
      u === `${ALPHA.prefix}/pause`
        ? ((paused.alpha = true),
          json({ project: 'alpha', paused: true, paused_by: ['project'], reason: null }))
        : undefined;
    await render();
    await vi.waitFor(() => expect(q('project-pause-alpha')).not.toBeNull());
    click('project-pause-alpha');
    expect(q('pause-project-dialog')).not.toBeNull();
    expect(writes).toEqual([]);
    click('pause-project-confirm');
    await vi.waitFor(() => expect(q('project-paused-alpha')).not.toBeNull());
    expect(writes).toEqual([
      { method: 'POST', url: `${ALPHA.prefix}/pause`, body: undefined },
    ]);
    expect(q('pause-project-dialog')).toBeNull();
    expect(q('project-resume-alpha')).not.toBeNull();
  });

  it('resume POSTs /resume and clears the chip from the served answer', async () => {
    paused = { alpha: true };
    handler = (u) =>
      u === `${ALPHA.prefix}/resume`
        ? ((paused.alpha = false),
          json({ project: 'alpha', paused: false, paused_by: [], reason: null }))
        : undefined;
    await render();
    await vi.waitFor(() => expect(q('project-resume-alpha')).not.toBeNull());
    click('project-resume-alpha');
    click('pause-project-confirm');
    await vi.waitFor(() => expect(q('project-paused-alpha')).toBeNull());
    expect(writes).toEqual([
      { method: 'POST', url: `${ALPHA.prefix}/resume`, body: undefined },
    ]);
  });

  it('a served refusal renders verbatim and the flag is unchanged', async () => {
    handler = () =>
      json(
        {
          detail: { error: 'project_read_only', message: 'served: project is read-only' },
        },
        409,
      );
    await render();
    await vi.waitFor(() => expect(q('project-pause-alpha')).not.toBeNull());
    click('project-pause-alpha');
    click('pause-project-confirm');
    await vi.waitFor(() =>
      expect(q('pause-project-error')?.textContent?.trim()).toBe(
        'served: project is read-only',
      ),
    );
    expect(q('project-paused-alpha')).toBeNull();
  });
});

describe('combine entry points (P4)', () => {
  it('offers Combine projects without probing a combine job id', async () => {
    await render();
    await vi.waitFor(() => expect(q('projects-combine')).not.toBeNull());
    expect(q('projects-combine')!.getAttribute('href')).toBe('/projects/combine');
    expect(combineProbes).toBe(0);
  });

  it('links a project made by a combine to its job and labels its delete "Undo combine"', async () => {
    listed = [
      DEFAULT,
      testProject({
        slug: 'merged',
        display_name: 'Merged',
        origin: {
          kind: 'combine',
          job_id: 'cmb_20261001T120000_1a2b3c4d',
          sources: ['alpha'],
        },
      }),
      testProject({ slug: 'beta', origin: { kind: 'import', job_id: 'imp_1' } }),
      ALPHA,
    ];
    handler = (url) =>
      url.includes('dry_run=true')
        ? json({
            dirs: [],
            promoted_models: [],
            mlflow_experiment: null,
            running_jobs: [],
            referenced_by: [],
            blocking: [],
            blocking_detail: [],
          })
        : undefined;
    await render();
    expect(q('project-combine-job-merged')!.getAttribute('href')).toBe(
      '/projects/combine/cmb_20261001T120000_1a2b3c4d',
    );
    expect(q('project-combine-job-beta')).toBeNull();
    expect(q('project-combine-job-alpha')).toBeNull();
    expect(q('project-delete-merged')!.textContent?.trim()).toBe('Undo combine');
    expect(q('project-delete-beta')!.textContent?.trim()).toBe('Delete');
    expect(q('project-delete-alpha')!.textContent?.trim()).toBe('Delete');

    click('project-delete-merged');
    await vi.waitFor(() => expect(q('delete-project-title')).not.toBeNull());
    expect(q('delete-project-title')!.textContent).toContain('Undo combine');
    expect(q('delete-project-dialog')!.getAttribute('aria-label')).toBe('Undo combine');
    // The guarded flow is unchanged: a served dry run, then the typed slug.
    await vi.waitFor(() => expect(q('delete-project-confirm')).not.toBeNull());
  });

  it('a project with a combine origin but no job id gets no link', async () => {
    listed = [DEFAULT, testProject({ slug: 'orphan', origin: { kind: 'combine' } })];
    await render();
    expect(q('project-combine-job-orphan')).toBeNull();
    expect(q('project-delete-orphan')!.textContent?.trim()).toBe('Delete');
  });
});

describe('copy settings with the served vlm_activation axis (W9)', () => {
  it('offers the served axis and renders a 422 vlm_external_not_acknowledged verbatim', async () => {
    cloneAxes = ['settings_defaults', 'vlm_activation'];
    handler = (url, init) =>
      init.method === 'POST' && url.endsWith('/projects/alpha/clone_settings')
        ? json(
            {
              detail: {
                error: 'vlm_external_not_acknowledged',
                message:
                  "served: 'cloud_vlm' sends crops outside this deployment; acknowledge it first",
                endpoint: 'cloud_vlm',
                activate_via: '/vlm/endpoints/cloud_vlm/activate',
              },
            },
            422,
          )
        : undefined;
    await render();
    click('project-clone-alpha');
    expect(q('clone-settings-axis-vlm_activation')).not.toBeNull();
    const from = q<HTMLSelectElement>('clone-settings-from')!;
    from.value = 'default';
    from.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    submit('clone-settings-submit');
    await vi.waitFor(() =>
      expect(q('clone-settings-error')?.textContent).toBe(
        "served: 'cloud_vlm' sends crops outside this deployment; acknowledge it first",
      ),
    );
    expect(writes[0]!.body).toEqual({
      from: 'default',
      axes: ['settings_defaults', 'vlm_activation'],
      expected_revision: 4,
    });
  });
});

describe('a transient row re-reads on the global project events', () => {
  it('a served project.deleted event drops the deleting row', async () => {
    listed = [
      DEFAULT,
      testProject({ slug: 'alpha', status: 'deleting', deletable: false }),
    ];
    await render();
    expect(q('project-status-alpha')).not.toBeNull();
    expect(q('project-delete-alpha')).toBeNull();
    listed = [DEFAULT];
    FakeEventSource.all.at(-1)!.emit('project.deleted', {
      type: 'project.deleted',
      topic: 'project',
      project: null,
      target: 'alpha',
    });
    await vi.waitFor(() => expect(q('project-row-alpha')).toBeNull());
  });

  it('closes the event stream on unmount', async () => {
    await render();
    const es = FakeEventSource.all.at(-1)!;
    unmount(instance!);
    instance = null;
    expect(es.closed).toBe(true);
  });
});

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const calls = vi.hoisted(() => [] as Record<string, unknown>[]);
const pages = vi.hoisted(() => ({ next: [] as unknown[] }));
vi.mock('$lib/api_projects', () => ({
  getProjects: vi.fn(async (_s: unknown, _a: boolean, f: Record<string, unknown>) => {
    calls.push(f);
    return pages.next.shift();
  }),
}));

import { PICKER_PAGE, ProjectPickerController } from './projectPickerController.svelte';
import { testProject, testProjectsResponse } from '$lib/test/fixtures/projects';

const names = (c: ProjectPickerController) => c.projects.map((p) => p.slug);

describe('ProjectPickerController', () => {
  beforeEach(() => {
    calls.length = 0;
    sessionStorage.clear();
  });
  afterEach(() => vi.useRealTimers());

  it('sends selectable and shows the served total', async () => {
    pages.next = [
      testProjectsResponse([testProject({ slug: 'aa' }), testProject({ slug: 'bb' })], {
        total: 60,
        next_cursor: 'c1',
      }),
    ];
    const c = new ProjectPickerController();
    c.open();
    await vi.waitFor(() => expect(c.loading).toBe(false));
    expect(calls[0]).toMatchObject({ selectable: true, limit: PICKER_PAGE });
    expect(c.total).toBe(60);
    expect(c.hasMore).toBe(true);
  });

  it('appends the next page with the served cursor', async () => {
    pages.next = [
      testProjectsResponse([testProject({ slug: 'aa' })], {
        total: 2,
        next_cursor: 'c1',
      }),
      testProjectsResponse([testProject({ slug: 'bb' })], {
        total: 2,
        next_cursor: null,
      }),
    ];
    const c = new ProjectPickerController();
    c.open();
    await vi.waitFor(() => expect(c.loading).toBe(false));
    await c.more();
    expect(calls[1]).toMatchObject({ cursor: 'c1' });
    expect(names(c)).toEqual(['aa', 'bb']);
    expect(c.hasMore).toBe(false);
  });

  it('names the served kind of a loaded row, and none for an unloaded slug', async () => {
    pages.next = [
      testProjectsResponse([
        testProject({ slug: 'aa' }),
        testProject({ slug: 'll', kind: 'library' }),
      ]),
    ];
    const c = new ProjectPickerController();
    c.open();
    await vi.waitFor(() => expect(c.loading).toBe(false));
    expect(c.kindOfSlug('ll')).toBe('library');
    expect(c.kindOfSlug('aa')).toBe('workspace');
    expect(c.kindOfSlug('zz')).toBeNull();
  });

  it('remembers recent projects for the session only', () => {
    const c = new ProjectPickerController();
    c.remember(testProject({ slug: 'aa', display_name: 'A' }));
    c.remember(testProject({ slug: 'bb', display_name: 'B' }));
    c.remember(testProject({ slug: 'aa', display_name: 'A' }));
    expect(new ProjectPickerController().recents.map((r) => r.slug)).toEqual([
      'aa',
      'bb',
    ]);
  });

  it('lists libraries first, in served order within each kind, across pages', async () => {
    const lib = (slug: string) => testProject({ slug, kind: 'library' });
    pages.next = [
      testProjectsResponse(
        [testProject({ slug: 'aa' }), lib('l1'), testProject({ slug: 'bb' })],
        {
          total: 5,
          next_cursor: 'c1',
        },
      ),
      testProjectsResponse([lib('l2'), testProject({ slug: 'cc' })], {
        total: 5,
        next_cursor: null,
      }),
    ];
    const c = new ProjectPickerController();
    c.open();
    await vi.waitFor(() => expect(c.loading).toBe(false));
    expect(names(c)).toEqual(['l1', 'aa', 'bb']);
    await c.more();
    expect(names(c)).toEqual(['l1', 'l2', 'aa', 'bb', 'cc']);
    expect(c.highlighted?.slug).toBe('l1');
  });

  it('opened on one kind it shows and highlights only that kind, until show all', async () => {
    const lib = (slug: string) => testProject({ slug, kind: 'library' });
    pages.next = [
      testProjectsResponse([testProject({ slug: 'aa' }), lib('l1'), lib('l2')], {
        total: 3,
        next_cursor: null,
      }),
    ];
    const c = new ProjectPickerController();
    c.open('workspace');
    await vi.waitFor(() => expect(c.loading).toBe(false));
    expect(c.shown.map((p) => p.slug)).toEqual(['aa']);
    expect(c.highlighted?.slug).toBe('aa');
    c.move(5);
    expect(c.highlighted?.slug).toBe('aa');
    c.showAll();
    expect(c.shown.map((p) => p.slug)).toEqual(['l1', 'l2', 'aa']);
    expect(c.highlighted?.slug).toBe('l1');
  });
});

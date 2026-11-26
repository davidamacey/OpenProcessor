import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
  getProjects: vi.fn(),
  getProject: vi.fn(),
}));
vi.mock('$lib/api_projects', () => ({
  getProjects: (...a: unknown[]) => api.getProjects(...a),
  getProject: (...a: unknown[]) => api.getProject(...a),
}));

import {
  createKindOf,
  createProjectHref,
  planSpaceSwitch,
  switchTargetHref,
} from './spaceSwitch';
import { rememberLastUsed } from './lastUsedProject';
import { projectsStore } from '$stores/projects.svelte';
import { testProject, testProjectsResponse } from '$lib/test/fixtures/projects';

const lib = (slug: string) => testProject({ slug, kind: 'library' });
const ws = (slug: string) => testProject({ slug });

function serve(
  rows: ReturnType<typeof testProject>[],
  next_cursor: string | null = null,
) {
  projectsStore.list = rows;
  api.getProjects.mockResolvedValue(
    testProjectsResponse(rows, { total: rows.length, next_cursor }),
  );
}

describe('planSpaceSwitch', () => {
  beforeEach(() => {
    sessionStorage.clear();
    projectsStore.reset();
    api.getProjects.mockReset();
    api.getProject.mockReset();
    api.getProject.mockRejectedValue(new Error('not found'));
  });

  it('goes to the project of that kind used last in this session', async () => {
    serve([lib('a'), lib('b'), ws('x')]);
    rememberLastUsed(lib('b'));
    expect(await planSpaceSwitch('library')).toEqual({ to: 'project', slug: 'b' });
    expect(api.getProjects).not.toHaveBeenCalled();
  });

  it('ignores a last-used project that is gone, then decides from the list', async () => {
    serve([lib('a')]);
    rememberLastUsed(lib('gone'));
    expect(await planSpaceSwitch('library')).toEqual({ to: 'project', slug: 'a' });
  });

  it('ignores a last-used slug that is now a project of the other kind', async () => {
    serve([ws('a'), lib('p'), lib('q')]);
    rememberLastUsed(lib('a'));
    expect(await planSpaceSwitch('library')).toEqual({ to: 'picker' });
  });

  it('goes straight to the only project of that kind', async () => {
    serve([lib('a'), ws('x'), ws('y')]);
    expect(await planSpaceSwitch('library')).toEqual({ to: 'project', slug: 'a' });
  });

  it('opens the picker when there are several and none was used', async () => {
    serve([ws('x'), ws('y'), lib('a')]);
    expect(await planSpaceSwitch('workspace')).toEqual({ to: 'picker' });
  });

  it('sends the person to create one when none exists', async () => {
    serve([lib('a')]);
    expect(await planSpaceSwitch('workspace')).toEqual({ to: 'create' });
  });

  it('does not claim "none" or "only one" from a page that is not the whole list', async () => {
    serve([lib('a')], 'more');
    expect(await planSpaceSwitch('library')).toEqual({ to: 'picker' });
    serve([lib('a')], 'more');
    expect(await planSpaceSwitch('workspace')).toEqual({ to: 'picker' });
  });

  it('opens the picker, which shows the served error, when the list cannot be read', async () => {
    api.getProjects.mockRejectedValue(new Error('down'));
    expect(await planSpaceSwitch('library')).toEqual({ to: 'picker' });
  });
});

describe('the create link', () => {
  it('round-trips the kind through the projects page query', () => {
    for (const kind of ['library', 'workspace'] as const) {
      const url = new URL(createProjectHref(kind), 'http://x');
      expect(url.pathname).toBe('/projects');
      expect(createKindOf(url.searchParams)).toBe(kind);
    }
  });

  it('ignores a kind it does not know', () => {
    expect(createKindOf(new URLSearchParams('create=banana'))).toBeNull();
    expect(createKindOf(new URLSearchParams(''))).toBeNull();
  });
});

describe('switchTargetHref', () => {
  const at = (path: string) => new URL(`http://x${path}`);

  it("goes to the other kind's home when the kind changes", () => {
    expect(
      switchTargetHref(
        at('/p/gate-photos/library'),
        'library',
        'workspace',
        'gate-train',
      ),
    ).toBe('/p/gate-train/dashboard');
    expect(
      switchTargetHref(at('/p/cars/dashboard'), 'workspace', 'library', 'photos'),
    ).toBe('/p/photos/library');
  });

  it('keeps the section when the kind is the same', () => {
    expect(
      switchTargetHref(at('/p/a/library?view=x&focus=1'), 'library', 'library', 'b'),
    ).toBe('/p/b/library?view=x');
    expect(switchTargetHref(at('/p/a/workspace'), 'workspace', 'workspace', 'b')).toBe(
      '/p/b/workspace',
    );
  });

  it('keeps the section when the current kind is unknown', () => {
    expect(switchTargetHref(at('/p/a/workspace'), null, 'library', 'b')).toBe(
      '/p/b/workspace',
    );
  });
});

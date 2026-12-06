/**
 * The top bar's space switch: a "Library | Workspace" radio group (APG radio group) that moves
 * to the project of the other kind used last in this session, the only one of that kind, the
 * project switcher on that kind, or the create flow when there is none.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

const goto = vi.hoisted(() => vi.fn());
vi.mock('$app/navigation', () => ({ goto: (...a: unknown[]) => goto(...a) }));

const api = vi.hoisted(() => ({ getProjects: vi.fn(), getProject: vi.fn() }));
vi.mock('$lib/api_projects', () => ({
  getProjects: (...a: unknown[]) => api.getProjects(...a),
  getProject: (...a: unknown[]) => api.getProject(...a),
}));

import SpaceSwitch from './SpaceSwitch.svelte';
import { rememberLastUsed } from '$lib/projects/lastUsedProject';
import { mountUi } from '$lib/test/mountUi';
import { testProject, testProjectsResponse } from '$lib/test/fixtures/projects';
import { projectPickerRequest } from '$stores/projectPickerRequest.svelte';
import { projectsStore } from '$stores/projects.svelte';
import { capabilitiesStore } from '$stores/capabilities.svelte';
import { testCapabilities } from '$lib/test/fixtures/capabilities';

const lib = (slug: string) => testProject({ slug, kind: 'library' });
const ws = (slug: string) => testProject({ slug });

function serve(rows: ReturnType<typeof testProject>[], current: ReturnType<typeof ws>) {
  projectsStore.list = rows;
  projectsStore.select(current);
  api.getProjects.mockResolvedValue(testProjectsResponse(rows, { total: rows.length }));
}

const radio = (el: HTMLElement, name: string) =>
  [...el.querySelectorAll<HTMLElement>('[role="radio"]')].find(
    (r) => r.textContent!.trim() === name,
  )!;
const settled = async () => {
  await vi.waitFor(() =>
    expect(goto.mock.calls.length + (projectPickerRequest.kind ? 1 : 0)).toBeGreaterThan(
      0,
    ),
  );
};

describe('SpaceSwitch', () => {
  beforeEach(() => {
    sessionStorage.clear();
    projectsStore.reset();
    projectPickerRequest.clear();
    goto.mockReset();
    api.getProjects.mockReset();
    api.getProject.mockReset();
    api.getProject.mockRejectedValue(new Error('not found'));
  });

  it('is a labeled radio group of Library and Workspace with the current kind checked', () => {
    serve([ws('cars'), lib('photos')], ws('cars'));
    const el = mountUi(SpaceSwitch);
    const group = el.querySelector('[role="radiogroup"]')!;
    expect(
      group.getAttribute('aria-label') ?? group.getAttribute('aria-labelledby'),
    ).toBeTruthy();
    expect(
      [...el.querySelectorAll('[role="radio"]')].map((r) => r.textContent!.trim()),
    ).toEqual(['Library', 'Workspace']);
    expect(radio(el, 'Workspace').getAttribute('aria-checked')).toBe('true');
    expect(radio(el, 'Library').getAttribute('aria-checked')).toBe('false');
    // roving tabindex: only the checked radio is a tab stop
    expect(radio(el, 'Workspace').tabIndex).toBe(0);
    expect(radio(el, 'Library').tabIndex).toBe(-1);
    expect(radio(el, 'Library').getAttribute('title')).toBeTruthy();
  });

  it('shows the Workspace option off, with the served sentence, when workspaces are off', () => {
    capabilitiesStore.doc = testCapabilities();
    serve([lib('photos')], lib('photos'));
    const el = mountUi(SpaceSwitch);
    const workspace = radio(el, 'Workspace') as HTMLButtonElement;
    expect(workspace.disabled).toBe(true);
    expect(workspace.getAttribute('title')).toBe(
      'This install has the photo library only.',
    );
    expect((radio(el, 'Library') as HTMLButtonElement).disabled).toBe(false);
    capabilitiesStore.reset();
  });

  it('goes from a workspace to the library used last in this session', async () => {
    serve([ws('cars'), lib('a'), lib('b')], ws('cars'));
    rememberLastUsed(lib('b'));
    const el = mountUi(SpaceSwitch);
    radio(el, 'Library').click();
    await settled();
    expect(goto).toHaveBeenCalledWith('/p/b/library');
  });

  it('goes from a library to the workspace used last in this session', async () => {
    serve([lib('a'), ws('x'), ws('y')], lib('a'));
    rememberLastUsed(ws('y'));
    const el = mountUi(SpaceSwitch);
    expect(radio(el, 'Library').getAttribute('aria-checked')).toBe('true');
    radio(el, 'Workspace').click();
    await settled();
    expect(goto).toHaveBeenCalledWith('/p/y/dashboard');
  });

  it('goes straight to the only project of that kind', async () => {
    serve([ws('cars'), lib('only')], ws('cars'));
    const el = mountUi(SpaceSwitch);
    radio(el, 'Library').click();
    await settled();
    expect(goto).toHaveBeenCalledWith('/p/only/library');
  });

  it('opens the project switcher on that kind when there are several', async () => {
    serve([ws('cars'), lib('a'), lib('b')], ws('cars'));
    const el = mountUi(SpaceSwitch);
    radio(el, 'Library').click();
    await settled();
    expect(goto).not.toHaveBeenCalled();
    expect(projectPickerRequest.kind).toBe('library');
  });

  it('routes to the create flow of that kind when none exists', async () => {
    serve([ws('cars')], ws('cars'));
    const el = mountUi(SpaceSwitch);
    radio(el, 'Library').click();
    await settled();
    expect(goto).toHaveBeenCalledWith('/projects?create=library');
  });

  it('does nothing when the current kind is chosen again', async () => {
    serve([ws('cars'), lib('a')], ws('cars'));
    const el = mountUi(SpaceSwitch);
    radio(el, 'Workspace').click();
    flushSync();
    await Promise.resolve();
    expect(goto).not.toHaveBeenCalled();
    expect(api.getProjects).not.toHaveBeenCalled();
    expect(projectPickerRequest.kind).toBeNull();
  });

  it('works from the keyboard: arrows, Home and End move to the other radio', async () => {
    serve([ws('cars'), lib('only')], ws('cars'));
    const el = mountUi(SpaceSwitch);
    const group = el.querySelector('[role="radiogroup"]')!;
    group.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }),
    );
    await settled();
    expect(goto).toHaveBeenCalledWith('/p/only/library');
    goto.mockReset();
    group.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home', bubbles: true }));
    await settled();
    expect(goto).toHaveBeenCalledWith('/p/only/library');
  });

  it('calls onnavigate once it has decided, so a drawer can close', async () => {
    serve([ws('cars'), lib('only')], ws('cars'));
    const onnavigate = vi.fn();
    const el = mountUi(SpaceSwitch, { onnavigate });
    radio(el, 'Library').click();
    await settled();
    expect(onnavigate).toHaveBeenCalledOnce();
  });
});

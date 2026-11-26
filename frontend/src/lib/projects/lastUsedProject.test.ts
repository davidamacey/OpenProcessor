import { beforeEach, describe, expect, it, vi } from 'vitest';
import { lastUsedSlug, rememberLastUsed } from './lastUsedProject';
import { projectsStore } from '$stores/projects.svelte';
import { testProject } from '$lib/test/fixtures/projects';

describe('lastUsedProject', () => {
  beforeEach(() => {
    sessionStorage.clear();
    projectsStore.reset();
  });

  it('keeps the last project opened of each kind, apart', () => {
    rememberLastUsed(testProject({ slug: 'photos', kind: 'library' }));
    rememberLastUsed(testProject({ slug: 'cars' }));
    rememberLastUsed(testProject({ slug: 'trucks' }));
    expect(lastUsedSlug('library')).toBe('photos');
    expect(lastUsedSlug('workspace')).toBe('trucks');
  });

  it('is empty before anything was opened', () => {
    expect(lastUsedSlug('library')).toBeNull();
  });

  it('lives in the tab only (sessionStorage), never localStorage', () => {
    rememberLastUsed(testProject({ slug: 'photos', kind: 'library' }));
    expect(localStorage.length).toBe(0);
    expect(sessionStorage.length).toBe(1);
  });

  it('is recorded whenever a project is opened', () => {
    projectsStore.select(testProject({ slug: 'photos', kind: 'library' }));
    projectsStore.select(testProject({ slug: 'cars' }));
    expect(lastUsedSlug('library')).toBe('photos');
    expect(lastUsedSlug('workspace')).toBe('cars');
  });

  it('survives storage that refuses', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('quota');
    });
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('denied');
    });
    expect(() => rememberLastUsed(testProject({ slug: 'a' }))).not.toThrow();
    expect(lastUsedSlug('workspace')).toBeNull();
    vi.restoreAllMocks();
  });
});

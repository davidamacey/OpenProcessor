import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import ShowObjectsLink from '$components/library/viewer/ShowObjectsLink.svelte';
import { projectsStore } from '$stores/projects.svelte';
import { testProject } from '$lib/test/fixtures/projects';

describe('ShowObjectsLink', () => {
  it('links to the same project workspace, detections of that photo', () => {
    projectsStore.select(testProject({ slug: 'holiday' }));
    const el = mountUi(ShowObjectsLink, { imageId: 'p1' });
    const a = el.querySelector<HTMLAnchorElement>('[data-testid=show-objects]')!;
    expect(a.textContent).toContain('Show objects');
    const url = new URL(a.getAttribute('href')!, 'http://x');
    expect(url.pathname).toBe('/p/holiday/workspace');
    expect(url.searchParams.get('view')).toBe('detections');
    expect(url.searchParams.get('scope')).toBe('image:p1');
  });
});

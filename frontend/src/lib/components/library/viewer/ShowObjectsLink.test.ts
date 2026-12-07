import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import ShowObjectsLink, {
  showsObjects,
} from '$components/library/viewer/ShowObjectsLink.svelte';
import type { PhotoDetail } from '$contracts/ts/libraryWire';
import { SLOTS } from '$lib/library/slots';
import { projectsStore } from '$stores/projects.svelte';
import { testProject } from '$lib/test/fixtures/projects';

const detail = (over: Record<string, unknown> = {}) =>
  ({
    image_id: 'p1',
    media_kind: 'photo',
    objects: [{ class_name: 'beach', display_name: 'Beach', count: 2 }],
    ...over,
  }) as unknown as PhotoDetail;

const link = (el: HTMLElement) =>
  el.querySelector<HTMLAnchorElement>('[data-testid=show-objects]');

describe('ShowObjectsLink', () => {
  it('links to the same project workspace, detections of that photo', () => {
    projectsStore.select(testProject({ slug: 'holiday' }));
    const el = mountUi(ShowObjectsLink, { photo: detail() });
    const a = link(el)!;
    expect(a.textContent).toContain('Show objects');
    const url = new URL(a.getAttribute('href')!, 'http://x');
    expect(url.pathname).toBe('/p/holiday/workspace');
    expect(url.searchParams.get('view')).toBe('detections');
    expect(url.searchParams.get('scope')).toBe('image:p1');
  });

  it('names the item a photo or a video in its title', () => {
    projectsStore.select(testProject({ slug: 'holiday' }));
    expect(link(mountUi(ShowObjectsLink, { photo: detail() }))!.title).toBe(
      'Open the objects found in this photo in the workspace',
    );
    expect(
      link(mountUi(ShowObjectsLink, { photo: detail({ media_kind: 'video' }) }))!.title,
    ).toBe('Open the objects found in this video in the workspace');
  });

  it('applies only to an item with objects', () => {
    projectsStore.select(testProject({ slug: 'holiday' }));
    expect(showsObjects(detail())).toBe(true);
    expect(showsObjects(detail({ objects: [] }))).toBe(false);
  });

  it('fills the info panel actions slot', () => {
    expect(SLOTS.actions.map((a) => a.component)).toContain(ShowObjectsLink);
  });
});

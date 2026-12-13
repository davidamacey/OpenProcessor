/**
 * The info panel's "More about" section draws only when a registered action applies to the item:
 * a video with no objects gets no empty section, a photo with objects keeps its link.
 */
import { describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryMetadata', () => ({
  getMediaMetadata: vi.fn().mockResolvedValue({
    media_id: 'p1',
    read: {},
    effective: {},
    overrides: [],
    title: null,
    caption: null,
    keywords: [],
    track_id: null,
  }),
}));
import InfoPanel from '$components/library/viewer/InfoPanel.svelte';
import { mountUi } from '$lib/test/mountUi';
import { projectsStore } from '$stores/projects.svelte';
import { testProject } from '$lib/test/fixtures/projects';
const photo = {
  image_id: 'p1',
  file_name: 'IMG_1.JPG',
  file_size_bytes: 4_200_000,
  file_format: 'JPEG',
  file_url: '/curation/projects/p/images/p1/file',
  folder: 'Trips',
  source_state: 'present',
  width: 3000,
  height: 2000,
  capture: {
    exif_status: 'ok',
    taken_local: '2019-06-14T18:22:05',
    offset_minutes: 60,
    time_source: 'exif_original',
    offset_source: 'exif_offset',
    location: null,
    has_location: false,
    camera_make: null,
    camera_model: null,
    lens_model: null,
    focal_length_mm: null,
    focal_length_35mm: null,
  },
  place: null,
  objects: [],
  text: { ocr: '', available: true, failure: null, retry_scope: null },
  title: null,
  caption: null,
  keywords: [],
  albums: [],
  annotations: {},
  plate_text: { state: 'off', count: 0, to_check: 0 },
  track_id: null,
  people: [],
  files: [],
  faces: [],
  motion: null,
  hdr_kind: null,
  hdr_label: null,
  phone_hints: [],
  excluded_by: [],
  quality_facts: [],
  things: [],
};

const OBJECTS = [{ class_name: 'beach', display_name: 'Beach', count: 2 }];
const section = (el: HTMLElement) => el.querySelector('[aria-label^="More about this"]');

describe('the info panel "More about" section', () => {
  it('is not drawn for a video with no objects', () => {
    projectsStore.select(testProject({ slug: 'holiday' }));
    const panel = mountUi(InfoPanel, { photo: { ...photo, media_kind: 'video' } });
    expect(section(panel)).toBeNull();
  });

  it('keeps the show-objects link of a photo with objects', () => {
    projectsStore.select(testProject({ slug: 'holiday' }));
    const panel = mountUi(InfoPanel, { photo: { ...photo, objects: OBJECTS } });
    expect(section(panel)?.querySelector('[data-testid=show-objects]')).not.toBeNull();
  });
});

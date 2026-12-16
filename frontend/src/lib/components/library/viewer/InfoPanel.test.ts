/**
 * The info panel's mount points (`files`, `actions`, `info.panel`): empty they draw nothing;
 * with a filler each draws it, with the photo, inside the panel.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { PhotoPersonWire } from '$contracts/ts/libraryWire';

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
vi.mock('$lib/api_reprocess', () => ({ reprocessImage: vi.fn() }));
import { reprocessImage } from '$lib/api_reprocess';
import InfoPanel from '$components/library/viewer/InfoPanel.svelte';
import SlotProbe from '$components/library/SlotProbe.test.svelte';
import { SLOTS } from '$lib/library/slots';
import { mountUi } from '$lib/test/mountUi';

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
  quality_facts: [],
};

const SLOT_NAMES = ['files', 'actions', 'info.panel'] as const;
const real: Partial<Record<(typeof SLOT_NAMES)[number], unknown[]>> = {};
const slotList = (name: (typeof SLOT_NAMES)[number]) => SLOTS[name] as unknown[];

// The real fillers (`files` holds `MemberFiles`) are kept aside so a test starts from an empty
// slot and puts them back after.
beforeEach(() => {
  for (const name of SLOT_NAMES) {
    real[name] = [...slotList(name)];
    slotList(name).length = 0;
  }
});

afterEach(() => {
  for (const name of SLOT_NAMES) {
    slotList(name).splice(0, slotList(name).length, ...(real[name] ?? []));
  }
});

describe('the info panel file section', () => {
  it('shows the photo own file with its kind, size and a download of the original', () => {
    const panel = mountUi(InfoPanel, { photo });
    const section = panel.querySelector('[aria-labelledby=info-files]');
    expect(section?.textContent).toContain('JPEG · 4.2 MB');
    expect(
      section?.querySelector('[data-testid=file-download]')?.getAttribute('href'),
    ).toBe('/curation/projects/p/images/p1/file');
  });
});

describe('the info panel quality facts', () => {
  const FACTS = [
    {
      label: 'Why it is soft',
      value: 'Faces',
      text: 'The faces are soft and the background is sharp: the focus missed the faces',
    },
    { label: 'Smiles', value: '2 of 3', text: 'Smiling faces: 2 of 3' },
  ];

  it('prints each served fact as a chip and no eyes chip', () => {
    const panel = mountUi(InfoPanel, { photo: { ...photo, quality_facts: FACTS } });
    const chips = [...panel.querySelectorAll('[data-testid=info-quality] li')].map((li) =>
      li.textContent?.trim(),
    );
    expect(chips).toEqual(['Why it is soft: Faces', 'Smiles: 2 of 3']);
    expect(panel.textContent?.toLowerCase()).not.toContain('eyes');
  });

  it('draws no section when nothing is served', () => {
    const panel = mountUi(InfoPanel, { photo });
    expect(panel.querySelector('[aria-labelledby=info-quality]')).toBeNull();
  });
});

describe('the info panel motion note', () => {
  const NOTE = 'The motion clip is listed outside the file, so it was not taken out.';

  it('says the served sentence in the file section of a refused motion photo', () => {
    const panel = mountUi(InfoPanel, {
      photo: {
        ...photo,
        motion: { code: 'outside_file', note: NOTE },
      },
    });
    const note = panel.querySelector('[data-testid=info-motion-note]');
    expect(note?.textContent?.trim()).toBe(NOTE);
    expect(panel.querySelector('[aria-labelledby=info-files]')?.contains(note)).toBe(
      true,
    );
  });

  it('draws nothing when the photo has no note', () => {
    const panel = mountUi(InfoPanel, { photo });
    expect(panel.querySelector('[data-testid=info-motion-note]')).toBeNull();
  });
});

describe('the info panel place line', () => {
  it('writes the served label of a photo taken near a landmark', () => {
    const near = {
      ...photo,
      place: {
        country: { key: 'country:PT', name: 'Portugal' },
        admin1: null,
        locality: null,
        point: { key: 'point:08f2a1c9-0000-4000-8000-00000000b3e1', name: 'Belem Tower' },
        label: 'Near Belem Tower, Lisbon, Portugal',
      },
    };
    const panel = mountUi(InfoPanel, { photo: near });
    expect(panel.querySelector('[data-testid=info-place]')?.textContent?.trim()).toBe(
      'Near Belem Tower, Lisbon, Portugal',
    );
  });
});

describe('the info panel objects', () => {
  it('shows the served display name of a class, not its id', () => {
    const panel = mountUi(InfoPanel, {
      photo: {
        ...photo,
        objects: [{ class_name: 'dining_table', display_name: 'Dining table', count: 2 }],
      },
    });
    const list = panel.querySelector('[data-testid=info-objects]')!;
    expect(list.textContent).toContain('Dining table');
    expect(list.textContent).not.toContain('dining_table');
  });
});

describe('the info panel machine caption', () => {
  const served = {
    ...photo,
    machine_caption: 'a dog running on a beach',
    machine_caption_model: 'Qwen3-VL-4B',
  };

  it("shows the served caption labelled as the model's, with the model name", () => {
    const panel = mountUi(InfoPanel, { photo: served });
    const block = panel.querySelector('[data-testid=info-machine-caption]')!;
    expect(block.textContent).toContain('a dog running on a beach');
    const label = panel.querySelector('[data-testid=info-machine-caption-label]')!;
    expect(label.textContent).toContain('Written by a model');
    expect(label.textContent).toContain('Qwen3-VL-4B');
  });

  it('keeps the person caption apart from the model one', () => {
    const panel = mountUi(InfoPanel, { photo: { ...served, caption: 'Our dog' } });
    expect(panel.querySelector('[data-testid=info-caption]')?.textContent?.trim()).toBe(
      'Our dog',
    );
    expect(
      panel.querySelector('[data-testid=info-machine-caption]')?.textContent,
    ).not.toContain('Our dog');
  });

  it('draws no block when the served caption is null (none made, or the switch is off)', () => {
    const panel = mountUi(InfoPanel, {
      photo: { ...photo, machine_caption: null, machine_caption_model: null },
    });
    expect(panel.querySelector('[data-testid=info-machine-caption]')).toBeNull();
    expect(panel.querySelector('[data-testid=info-machine-caption-label]')).toBeNull();
  });
});

describe('the info panel file name', () => {
  it('keeps the folder in the tooltip, not as plain text', () => {
    const panel = mountUi(InfoPanel, { photo });
    const name = panel.querySelector('[data-testid=info-file]')!;
    expect(name.getAttribute('title')).toBe('Trips/' + photo.file_name);
    expect(
      panel.querySelector('[aria-labelledby=info-files]')?.textContent,
    ).not.toContain('Trips');
  });
});

describe('the info panel mount points', () => {
  it('are empty by default', () => {
    const panel = mountUi(InfoPanel, { photo });
    expect(panel.querySelector('[data-testid=slot-probe]')).toBeNull();
    expect(panel.querySelector('[aria-label="More about this photo"]')).toBeNull();
  });

  it('draw a filler with the photo, in the section of its slot', () => {
    SLOTS.files.push(SlotProbe);
    SLOTS.actions.push({ component: SlotProbe, applies: () => true });
    SLOTS['info.panel'].push(SlotProbe);
    const panel = mountUi(InfoPanel, { photo });
    const probes = [...panel.querySelectorAll('[data-testid=slot-probe]')];
    expect(probes).toHaveLength(3);
    expect(probes.every((p) => p.textContent === 'photo')).toBe(true);
    expect(
      panel.querySelector('[aria-labelledby=info-files] [data-testid=slot-probe]'),
    ).not.toBeNull();
    expect(
      panel.querySelector(
        '[aria-label="More about this photo"] [data-testid=slot-probe]',
      ),
    ).not.toBeNull();
  });
});

describe('the info panel people', () => {
  const withAna = (age: number | null) => ({
    ...photo,
    faces: [{ face_id: 'f1', box: [0, 0, 1, 1], person_id: 'p9', name: 'Ana' }],
    people: [{ person_id: 'p9', name: 'Ana', age_years: age } as PhotoPersonWire],
  });

  it('writes the served age beside the name', () => {
    const panel = mountUi(InfoPanel, { photo: withAna(3) });
    expect(panel.querySelector('[data-testid=info-face]')?.textContent).toContain(
      'Ana, 3',
    );
  });

  it('shows no age when none is served', () => {
    const panel = mountUi(InfoPanel, { photo: withAna(null) });
    expect(panel.querySelector('[data-testid=info-face-age]')).toBeNull();
  });

  it('says no one was recognized in a photo with no faces', () => {
    const panel = mountUi(InfoPanel, { photo });
    expect(panel.querySelector('[data-testid=info-people]')?.textContent).toContain(
      'No people were recognized',
    );
  });

  it('leaves the people of a video without faces to the list under the player', () => {
    const panel = mountUi(InfoPanel, { photo: { ...photo, media_kind: 'video' } });
    expect(panel.querySelector('[data-testid=info-people]')).toBeNull();
    expect(panel.textContent).not.toContain('No people were recognized');
  });
});

describe('a failed text read', () => {
  const failed = {
    ocr: '',
    available: false,
    failure: 'The reading engine stopped while it read this one.',
    retry_scope: 'ocr',
  };

  it('says the read failed with the served reason, not that it is not read yet', () => {
    const panel = mountUi(InfoPanel, { photo: { ...photo, text: failed } });
    const text = (panel.textContent ?? '').replace(/\s+/g, ' ');
    expect(text).toContain('The text in this photo could not be read.');
    expect(text).toContain(failed.failure);
    expect(text).not.toContain('has not been read yet');
  });

  it('offers a retry that runs the served scope on this photo and reads the photo again', async () => {
    const onchanged = vi.fn();
    vi.mocked(reprocessImage).mockResolvedValue({} as never);
    const panel = mountUi(InfoPanel, { photo: { ...photo, text: failed }, onchanged });
    panel.querySelector<HTMLButtonElement>('[data-testid=info-ocr-retry]')?.click();
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalled());
    expect(reprocessImage).toHaveBeenCalledWith('p1', {
      scopes: ['ocr'],
      dry_run: false,
    });
  });

  it('offers no retry when the server names no scope', () => {
    const panel = mountUi(InfoPanel, {
      photo: { ...photo, text: { ...failed, retry_scope: null } },
    });
    expect(panel.querySelector('[data-testid=info-ocr-retry]')).toBeNull();
  });
});

describe('the info panel words follow the media kind', () => {
  const sentences = (el: HTMLElement) => (el.textContent ?? '').replace(/\s+/g, ' ');

  it('says video, never photo, in the sentences of an opened video', () => {
    const panel = mountUi(InfoPanel, {
      photo: {
        ...photo,
        media_kind: 'video',
        text: { ocr: '', available: false, failure: null, retry_scope: null },
      },
    });
    const text = sentences(panel);
    expect(text).toContain('No objects were found in this video');
    expect(text).toContain('Text in the video');
    expect(text).toContain('The text in this video has not been read yet');
    expect(text).toContain('while videos are processed');
    expect(text).not.toMatch(/\bphotos?\b/);
  });

  it('says no text was found in this video once the text is read', () => {
    const panel = mountUi(InfoPanel, { photo: { ...photo, media_kind: 'video' } });
    expect(panel.querySelector('[data-testid=info-ocr]')?.textContent).toContain(
      'No text was found in this video',
    );
  });

  it('keeps the photo words for a photo', () => {
    const panel = mountUi(InfoPanel, { photo: { ...photo, media_kind: 'photo' } });
    const text = sentences(panel);
    expect(text).toContain('No objects were found in this photo');
    expect(text).toContain('Text in the photo');
    expect(text).toContain('No text was found in this photo');
  });
});

describe('the info panel HDR and phone hints', () => {
  it('shows the served HDR words in the file section', () => {
    const panel = mountUi(InfoPanel, {
      photo: {
        ...photo,
        hdr_kind: 'gain_map',
        hdr_label: 'HDR (gain map)',
        phone_hints: [],
      },
    });
    expect(panel.querySelector('[data-testid=info-hdr]')?.textContent?.trim()).toBe(
      'HDR (gain map)',
    );
  });

  it('shows no HDR line for a photo without HDR words', () => {
    const panel = mountUi(InfoPanel, {
      photo: { ...photo, hdr_kind: 'none', hdr_label: null, phone_hints: [] },
    });
    expect(panel.querySelector('[data-testid=info-hdr]')).toBeNull();
    expect(panel.querySelector('[data-testid=phone-hints]')).toBeNull();
  });

  it('draws the From your phone section when the photo has hints', () => {
    const panel = mountUi(InfoPanel, {
      photo: {
        ...photo,
        hdr_kind: null,
        hdr_label: null,
        phone_hints: [
          {
            kind: 'labels',
            label: 'Labels from your iPhone',
            device: 'Anna iPhone',
            model: 'm',
            at: '2026-12-01T10:00:00Z',
            payload: { labels: [{ label: 'beach', confidence: 0.9 }] },
          },
        ],
      },
    });
    expect(panel.querySelector('[data-testid=phone-hints]')).not.toBeNull();
  });
});

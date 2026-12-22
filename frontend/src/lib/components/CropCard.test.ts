/**
 * Mount-based behavior tests for CropCard (test audit
 * P1-4/2.4). Previously every "component test" in this directory was a
 * regex scan over the .svelte source text — it passed as long as a line of
 * code existed, not whether it ran correctly. These mount the real
 * component (Svelte 5 `mount`/`unmount`/`flushSync` under jsdom, enabled by
 * vite.config.ts's `resolve.conditions: ['browser']`) and assert on the
 * rendered DOM.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { reprocessVocabularyStore } from '$lib/stores/reprocessVocabulary.svelte';
import { reprocessVocabularyFixture } from '$lib/test/fixtures/regionProfiles';
import { mount, unmount, flushSync } from 'svelte';
import CropCard from './CropCard.svelte';
import { classSourcesStore } from '$stores/classSources.svelte';
import type { Crop } from '$lib/types';
import {
  installServedRegionProfile,
  resetDeploymentSlots,
} from '$lib/annotations/registeredSlots';
import { mapCropSlots } from '$lib/annotations/cropSlots';
import { WIDGET_TAG_PROFILE } from '$lib/test/fixtures/regionSlot';
import { API_PREFIX } from '$lib/api';
import { datasetsAvailability } from '$lib/datasets/datasetsAvailability.svelte';
import { formatsFixture, reprocessFixture } from '$lib/test/fixtures/datasetImport';

function baseCrop(overrides: Partial<Crop> = {}): Crop {
  return {
    id: 'c1',
    bbox_norm: { cx: 0.5, cy: 0.5, w: 0.4, h: 0.4 },
    class_id: 3,
    class_name: 'widget_a',
    class_source: null,
    label_source: 'model_x',
    label_validated: false,
    class_validated: false,
    label_confidence: null,
    cluster_id: null,
    similarity_to_centroid: null,
    cluster_subid: null,
    proposed_class_id: null,
    proposed_class_name: null,
    test_holdout: false,
    updated_at: '',
    ...overrides,
  } as Crop;
}

let target: HTMLDivElement;
let instance: unknown;

function renderCard(props: Record<string, unknown>) {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(CropCard, { target, props } as never);
  flushSync();
  return target;
}

afterEach(() => {
  if (instance) {
    unmount(instance);
    instance = undefined;
  }
  target?.remove();
  classSourcesStore.list = [];
});

describe('CropCard — source badge', () => {
  const chip = (el: HTMLElement) => el.querySelector('[data-testid="source-chip"]');

  it('shows a short role code, with the served catalog label in the tooltip (K2)', () => {
    classSourcesStore.list = [
      { id: 'model_x', label: 'Model X Detector', role: 'model' },
    ] as never;
    const el = renderCard({
      crop: baseCrop({ label_source: 'model_x', class_validated: true }),
    });

    expect(chip(el)?.textContent?.trim()).toBe('M');
    expect(chip(el)?.getAttribute('title')).toBe('Label source: Model X Detector');
  });

  it('gives the class name its own element, never truncated by the source label (K2)', () => {
    classSourcesStore.list = [
      { id: 'vlm_write', label: 'Labeled by the VLM', role: 'vlm' },
    ] as never;
    const el = renderCard({
      crop: baseCrop({ label_source: 'vlm_write', class_name: 'class_b' }),
    });
    expect(el.querySelector('[data-testid="class-name"]')?.textContent?.trim()).toBe(
      'class_b',
    );
    expect(chip(el)?.textContent).not.toContain('Labeled by');
  });

  it('follows class_validated, not label_validated, for the vlm badge suffix', () => {
    classSourcesStore.list = [{ id: 'vlm_write', label: 'VLM', role: 'vlm' }] as never;

    // class_validated=false, label_validated=true (region validated, class
    // is not) — the badge must still render the unvalidated form.
    const el = renderCard({
      crop: baseCrop({
        label_source: 'vlm_write',
        class_validated: false,
        label_validated: true,
      }),
    });
    expect(chip(el)?.getAttribute('title')).toBe(
      'Label source: VLM suggestion — not yet validated',
    );
    expect(chip(el)?.textContent?.trim()).toBe('VLM·');
  });

  it('renders the validated form when class_validated is true regardless of label_validated', () => {
    classSourcesStore.list = [{ id: 'vlm_write', label: 'VLM', role: 'vlm' }] as never;

    const el = renderCard({
      crop: baseCrop({
        label_source: 'vlm_write',
        class_validated: true,
        label_validated: false,
      }),
    });
    expect(chip(el)?.getAttribute('title')).toBe('Label source: VLM');
    expect(chip(el)?.textContent?.trim()).toBe('VLM');
  });

  it('K3: a crop with no class reads Unlabeled with no "labeled by" chip, even with a label_source', () => {
    classSourcesStore.list = [
      { id: 'vlm', label: 'Labeled by the VLM', role: 'vlm' },
    ] as never;
    const el = renderCard({
      crop: baseCrop({
        class_id: null,
        class_name: null,
        label_source: 'vlm',
        class_confidence: 0.7,
        vlm_raw_class: 'widget_g',
      } as Partial<Crop>),
    });
    expect(chip(el)).toBeNull();
    expect(el.textContent).not.toContain('Labeled by');
    expect(el.querySelector('[data-testid="class-name"]')?.textContent?.trim()).toBe(
      'Unlabeled',
    );
    expect(el.textContent).toContain('VLM said: widget_g');
    expect(el.textContent).not.toContain('70%');
  });
});

describe('CropCard — VLM suggestion chip', () => {
  it('shows the suggestion chip when the crop is unvalidated', () => {
    const el = renderCard({
      crop: baseCrop({
        class_validated: false,
        vlm_suggested_class_id: 9,
        vlm_suggested_class_name: 'hatchback',
      }),
    });
    expect(el.textContent).toContain('VLM: hatchback');
  });

  it('hides the suggestion chip once the crop is validated', () => {
    const el = renderCard({
      crop: baseCrop({
        class_validated: true,
        vlm_suggested_class_id: 9,
        vlm_suggested_class_name: 'hatchback',
      }),
    });
    expect(el.textContent).not.toContain('VLM: hatchback');
  });
});

describe('CropCard — dq-queues cutover: class_confidence / vlm_raw_class', () => {
  it('renders class_confidence as a percentage next to the class name', () => {
    const el = renderCard({
      crop: baseCrop({ class_confidence: 0.92, class_confidence_source: 'vlm' }),
    });
    expect(el.textContent).toContain('92%');
  });

  it('omits the class_confidence chip when null (e.g. a human label)', () => {
    const el = renderCard({
      crop: baseCrop({ class_confidence: null }),
    });
    expect(el.textContent).not.toMatch(/\d+%/);
  });

  it('shows "VLM said: <raw>" when vlm_raw_class differs from the applied class', () => {
    const el = renderCard({
      crop: baseCrop({ class_name: 'widget_a', vlm_raw_class: 'widget_e' }),
    });
    expect(el.textContent).toContain('VLM said: widget_e');
  });

  it('shows the VLM empty reason instead of "VLM said" when set', () => {
    const el = renderCard({
      crop: baseCrop({
        class_name: 'widget_a',
        vlm_raw_class: null,
        vlm_class_empty_reason: 'no_match',
      }),
    });
    expect(el.textContent).toContain('VLM gave no class — No match');
    expect(el.textContent).not.toContain('no_match');
    expect(el.textContent).not.toContain('VLM said');
  });
});

describe('CropCard — K4: readable VLM empty reason', () => {
  it('maps no_answer to a sentence, not the raw id', () => {
    const el = renderCard({
      crop: baseCrop({ vlm_raw_class: null, vlm_class_empty_reason: 'no_answer' }),
    });
    expect(el.textContent).toContain('VLM gave no class — No answer');
    expect(el.textContent).not.toContain('no_answer');
  });
});

describe('CropCard — region sub-box editing follows the served region profile (audit §5.4)', () => {
  const editButton = (el: HTMLElement) => el.querySelector('button[aria-label^="Edit "]');

  afterEach(() => resetDeploymentSlots());

  it('no region profile: no edit button and no region ring, even with region_* values on the item', () => {
    installServedRegionProfile(null);
    const slots = mapCropSlots({ region_bbox_norm: [0.4, 0.4, 0.6, 0.6] }, [0, 0, 1, 1]);
    const el = renderCard({ crop: baseCrop({ slots } as Partial<Crop>) });
    expect(editButton(el)).toBeNull();
    expect(el.querySelector('button[aria-label^="Edit"]')).toBeNull();
  });

  it('a served region profile: the edit button edits that region, labeled by the served singular noun (#36 item 10)', () => {
    installServedRegionProfile(WIDGET_TAG_PROFILE);
    const el = renderCard({ crop: baseCrop() });
    expect(editButton(el)?.getAttribute('aria-label')).toBe(
      `Edit ${WIDGET_TAG_PROFILE.display_name_singular.toLowerCase()}`,
    );
  });
});

describe('CropCard — W10 label lock badge', () => {
  afterEach(() => reprocessVocabularyStore.resetForProjectChange());
  const badge = (el: HTMLElement) =>
    el.querySelector('[data-testid="label-locked-badge"]');

  it('shows the lock only when the served label_locked is true', () => {
    reprocessVocabularyStore.vocabulary = reprocessVocabularyFixture();
    reprocessVocabularyStore.loaded = true;
    const locked = renderCard({ crop: baseCrop({ label_locked: true }) });
    expect(badge(locked)).not.toBeNull();
    expect(badge(locked)?.getAttribute('title')).toBe(
      'Locked. Locked when: Human label: Human label: served description; Validated: Validated: served description; Imported: Imported: served description; Test holdout: Test holdout: served description',
    );
  });

  it('gives the badge a role that takes its accessible name', () => {
    // WAI-ARIA 1.2 prohibits aria-label on a generic element (axe aria-prohibited-attr)
    const locked = renderCard({ crop: baseCrop({ label_locked: true }) });
    expect(badge(locked)?.getAttribute('role')).toBe('img');
    expect(badge(locked)?.getAttribute('aria-label')).toBe('Label locked');
  });

  it('shows no lock for false or absent', () => {
    const el = renderCard({ crop: baseCrop({ label_locked: false }) });
    expect(badge(el)).toBeNull();
    unmount(instance as never);
    instance = undefined;
    target.remove();
    const el2 = renderCard({ crop: baseCrop() });
    expect(badge(el2)).toBeNull();
  });
});

describe('CropCard — v0.4.0 embedding state badge', () => {
  const badge = (el: HTMLElement) =>
    el.querySelector('[data-testid="embedding-state-badge"]');

  it('shows the badge for a served failed state only', () => {
    const el = renderCard({
      crop: baseCrop({ embedding_states: { primary: 'failed' } }),
    });
    // The card chip is the compact form; the full wording is its tooltip.
    expect(badge(el)?.textContent).toBe('Embed failed');
    expect(badge(el)?.getAttribute('title')).toContain('No vector: encoder failed');
    unmount(instance as never);
    instance = undefined;
    target.remove();
    const embedded = renderCard({
      crop: baseCrop({ embedding_states: { primary: 'embedded' } }),
    });
    expect(badge(embedded)).toBeNull();
  });

  it('names the space of each no-vector badge and shows nothing for a space with no state', () => {
    const el = renderCard({
      crop: baseCrop({
        embedding_states: { primary: 'embedded', optional_space: 'deferred' },
      }),
    });
    const badges = el.querySelectorAll('[data-testid="embedding-state-badge"]');
    expect(badges).toHaveLength(1);
    expect(badges[0]?.getAttribute('data-space')).toBe('optional_space');
    expect(badges[0]?.getAttribute('title')).toContain('optional_space:');
  });
});

describe('CropCard — W10 image Reprocess from the expanded view', () => {
  let posts: Array<{ url: string; body: unknown }>;

  function serve(formatsStatus: number) {
    posts = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init: RequestInit = {}) => {
        const u = String(url);
        const json = (b: unknown, s = 200) =>
          new Response(JSON.stringify(b), {
            status: s,
            headers: { 'content-type': 'application/json' },
          });
        if (u === `${API_PREFIX}/datasets/formats`) {
          return formatsStatus === 200
            ? json(formatsFixture())
            : json({ detail: 'Not Found' }, formatsStatus);
        }
        if (u.endsWith('/images/img_1/reprocess')) {
          posts.push({ url: u, body: JSON.parse(String(init.body)) });
          return json(
            reprocessFixture({
              dry_run: false,
              items: [{ crop_id: 'c1' }, { crop_id: 'c2' }],
            }),
          );
        }
        return json({ detail: 'Not Found' }, 404);
      }),
    );
  }

  beforeEach(() => datasetsAvailability.reset());
  afterEach(() => {
    vi.unstubAllGlobals();
    datasetsAvailability.reset();
    document.querySelectorAll('[role="dialog"]').forEach((d) => d.remove());
  });

  const expand = (el: HTMLElement) => {
    (el.querySelector('button[aria-label="Expand"]') as HTMLButtonElement).click();
    flushSync();
  };
  const entry = () =>
    document.querySelector(
      '[data-testid="card-reprocess-image"] [data-testid="reprocess-open"]',
    ) as HTMLButtonElement | null;

  it('offers "Reprocess image…" when W10 is served and the crop has an image id', async () => {
    serve(200);
    const el = renderCard({ crop: baseCrop({ image_id: 'img_1' }) });
    expand(el);
    await datasetsAvailability.init();
    flushSync();
    expect(entry()?.textContent?.trim()).toBe('Reprocess image…');
  });

  it('is absent when the crop serves no image id', async () => {
    serve(200);
    const el = renderCard({ crop: baseCrop() });
    expand(el);
    await datasetsAvailability.init();
    flushSync();
    expect(document.querySelector('[data-testid="card-reprocess-image"]')).toBeNull();
  });

  it('is absent when the backend does not serve W10', async () => {
    serve(404);
    const el = renderCard({ crop: baseCrop({ image_id: 'img_1' }) });
    expand(el);
    await datasetsAvailability.init();
    flushSync();
    expect(entry()).toBeNull();
  });

  it('applies against the image route and hands every served item to onreprocessed', async () => {
    serve(200);
    const onreprocessed = vi.fn();
    const el = renderCard({ crop: baseCrop({ image_id: 'img_1' }), onreprocessed });
    expand(el);
    await datasetsAvailability.init();
    flushSync();
    entry()!.click();
    flushSync();
    const box = [...document.querySelectorAll('fieldset label')]
      .find((l) => l.textContent?.includes('detect'))
      ?.querySelector('input') as HTMLInputElement;
    box.checked = true;
    box.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    const apply = [...document.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Reprocess',
    ) as HTMLButtonElement;
    apply.click();
    await vi.waitFor(() => expect(onreprocessed).toHaveBeenCalled());
    expect(posts).toEqual([
      {
        url: `${API_PREFIX}/images/img_1/reprocess`,
        body: { scopes: ['detect'], dry_run: false },
      },
    ]);
    expect(onreprocessed.mock.calls[0]![0].map((c: Crop) => c.id)).toEqual(['c1', 'c2']);
  });
});

describe('CropCard expanded Source-image dialog: keyboard and focus', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify({ detail: 'Not Found' }), { status: 404 }),
      ),
    );
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    document.querySelectorAll('[role="dialog"]').forEach((d) => d.remove());
  });

  function open() {
    const el = renderCard({ crop: baseCrop() });
    const view = el.querySelector('button[aria-label="Expand"]') as HTMLButtonElement;
    view.focus();
    view.click();
    flushSync();
    return {
      view,
      dialog: () => document.querySelector('[role="dialog"]') as HTMLElement | null,
    };
  }

  it('takes focus when it opens', async () => {
    const { dialog } = open();
    await Promise.resolve();
    expect(dialog()).not.toBeNull();
    expect(dialog()!.contains(document.activeElement)).toBe(true);
  });

  it('closes on Escape without the key reaching the page behind it', () => {
    const { dialog } = open();
    const behind = vi.fn();
    window.addEventListener('keydown', behind);
    try {
      dialog()!.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }),
      );
      flushSync();
    } finally {
      window.removeEventListener('keydown', behind);
    }
    expect(dialog()).toBeNull();
    expect(behind).not.toHaveBeenCalled();
  });

  it('returns focus to the view button when it closes', () => {
    const { view, dialog } = open();
    (dialog()!.querySelector('button[aria-label="Close"]') as HTMLButtonElement).click();
    flushSync();
    expect(dialog()).toBeNull();
    expect(document.activeElement).toBe(view);
  });
});

describe('CropCard — label confirmation (#119)', () => {
  const chip = (el: HTMLElement) => el.querySelector('[data-testid="source-chip"]');
  const detector = (el: HTMLElement) =>
    el.querySelector('[data-testid="detector-class"]');

  beforeEach(() => {
    classSourcesStore.list = [
      { id: 'vlm_write', label: 'VLM', role: 'vlm', short_label: 'VLM' },
      { id: 'human_label', label: 'Human', role: 'human', short_label: 'H' },
    ] as never;
  });

  it('shows the detector class and score beside a VLM-sourced label', () => {
    const el = renderCard({
      crop: baseCrop({
        class_source: 'vlm_write',
        label_source: 'vlm_write',
        detector_class_name: 'widget_h',
        detector_confidence: 0.72,
      }),
    });
    expect(detector(el)?.textContent).toContain('widget_h 72%');
  });

  it('shows no detector class beside a human label', () => {
    const el = renderCard({
      crop: baseCrop({
        class_source: 'human_label',
        label_source: 'human_label',
        class_validated: true,
        detector_class_name: 'widget_h',
        detector_confidence: 0.72,
      }),
    });
    expect(detector(el)).toBeNull();
  });

  it('words an unvalidated VLM label as a suggestion in the chip tooltip', () => {
    const el = renderCard({
      crop: baseCrop({ class_source: 'vlm_write', label_source: 'vlm_write' }),
    });
    expect(chip(el)?.getAttribute('title')).toContain('VLM suggestion');
  });

  it('words a human label as human-confirmed', () => {
    const el = renderCard({
      crop: baseCrop({
        class_source: 'human_label',
        label_source: 'human_label',
        class_validated: true,
      }),
    });
    expect(chip(el)?.getAttribute('title')).toBe('Label source: Human-confirmed');
  });
});

describe('CropCard — served rank and clarity words', () => {
  it('shows the served rank_label and clarity_label, never the raw ratio', () => {
    const el = renderCard({
      crop: baseCrop({
        crop_rank_in_image: 1,
        rank_label: 'largest',
        blur_lap_ratio: 0.14,
        clarity_label: 'soft',
      }),
    });
    const chip = el.querySelector('[data-testid="rank-clarity-chip"]');
    expect(chip?.textContent?.replace(/\s+/g, ' ').trim()).toBe('largest · soft');
    expect(el.textContent).not.toContain('b0.14');
  });
});

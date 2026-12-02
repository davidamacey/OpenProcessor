import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { PhotoFaceDrawn, PersonCard } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_libraryViewer', () => ({ drawFace: vi.fn() }));
vi.mock('$lib/api_libraryPeople', () => ({
  getPeople: vi.fn(),
  faceSrc: (u: string) => u,
  PEOPLE_PAGE_LIMIT: 60,
}));
vi.mock('$lib/api_library', () => ({ undoLibraryOperation: vi.fn() }));
import { undoLibraryOperation } from '$lib/api_library';
import { getPeople } from '$lib/api_libraryPeople';
import { drawFace } from '$lib/api_libraryViewer';
import DrawFaceDialog from '$lib/components/library/viewer/DrawFaceDialog.svelte';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';

const card = (id: string, name: string): PersonCard => ({
  person_id: id,
  name,
  hidden: false,
  photo_count: 3,
  cover_url: null,
  pinned: false,
});

const drawn = (over: Partial<PhotoFaceDrawn> = {}): PhotoFaceDrawn => ({
  face: { face_id: 'f1', box: [0.1, 0.1, 0.3, 0.3], person_id: 'p1', name: 'Ana' },
  person: card('p1', 'Ana'),
  has_vector: true,
  sentence: 'Face added to Ana.',
  op_id: 'op-1',
  ...over,
});

afterEach(() => {
  vi.mocked(drawFace).mockReset();
  vi.mocked(getPeople).mockReset();
  vi.restoreAllMocks();
});

async function open(onsaved = vi.fn()) {
  vi.mocked(getPeople).mockResolvedValue({
    next_cursor: null,
    total: 2,
    total_capped: false,
    total_unknown: false,
    people: [card('p1', 'Ana'), card('p2', 'Bruno')],
  });
  const host = mountUi(DrawFaceDialog, {
    imageId: 'img1',
    box: [0.1, 0.1, 0.3, 0.3],
    onclose: () => {},
    onsaved,
  });
  await vi.waitFor(() =>
    expect(host.ownerDocument.querySelectorAll('[name=drawn-person]').length).toBe(2),
  );
  flushSync();
  return host.ownerDocument;
}

const press = (doc: Document, testid: string) =>
  doc.querySelector<HTMLElement>(`[data-testid=${testid}]`)!.click();

describe('DrawFaceDialog', () => {
  it('asks for the person only from the served named people, in the served order', async () => {
    const doc = await open();
    expect(
      [...doc.querySelectorAll('[name=drawn-person]')].map((r) =>
        r.closest('label')!.textContent!.trim(),
      ),
    ).toEqual([expect.stringContaining('Ana'), expect.stringContaining('Bruno')]);
    expect(getPeople).toHaveBeenCalledWith(
      expect.objectContaining({ named: true, sort: 'name', cursor: null }),
      expect.anything(),
    );
  });

  it('cannot be saved before a person or a name is given', async () => {
    const doc = await open();
    const save = doc.querySelector<HTMLElement>('[data-testid=draw-save]')!;
    expect(save.getAttribute('aria-disabled')).toBe('true');
    expect(save.getAttribute('title')).toBe('Choose a person or type a name');
    save.click();
    expect(drawFace).not.toHaveBeenCalled();
  });

  it('gives the face to the chosen person by id', async () => {
    const onsaved = vi.fn();
    const doc = await open(onsaved);
    vi.mocked(drawFace).mockResolvedValue(drawn());
    (doc.querySelectorAll('[name=drawn-person]')[1] as HTMLInputElement).click();
    flushSync();
    press(doc, 'draw-save');
    await vi.waitFor(() => expect(onsaved).toHaveBeenCalledTimes(1));
    expect(drawFace).toHaveBeenCalledWith('img1', {
      box: [0.1, 0.1, 0.3, 0.3],
      person_id: 'p2',
      name: null,
    });
  });

  it('gives the face to a new person by name', async () => {
    const doc = await open();
    vi.mocked(drawFace).mockResolvedValue(drawn());
    const field = doc.querySelector<HTMLInputElement>('[data-testid=draw-name]')!;
    field.value = '  Grandma ';
    field.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    press(doc, 'draw-save');
    await vi.waitFor(() => expect(drawFace).toHaveBeenCalledTimes(1));
    expect(drawFace).toHaveBeenCalledWith('img1', {
      box: [0.1, 0.1, 0.3, 0.3],
      person_id: null,
      name: 'Grandma',
    });
  });

  it('says the served sentence when the face has no match data, and offers Undo', async () => {
    const push = vi.spyOn(toastStore, 'push');
    const doc = await open();
    vi.mocked(drawFace).mockResolvedValue(
      drawn({ has_vector: false, sentence: 'Saved. This face has no match data.' }),
    );
    (doc.querySelectorAll('[name=drawn-person]')[0] as HTMLInputElement).click();
    flushSync();
    press(doc, 'draw-save');
    await vi.waitFor(() => expect(push).toHaveBeenCalled());
    const toast = push.mock.calls[0]![0];
    expect(toast.text).toBe('Saved. This face has no match data.');
    expect(toast.action!.label).toBe('Undo');
  });

  it('says the served sentence for an added face, and the served one for its removal', async () => {
    const push = vi.spyOn(toastStore, 'push');
    const success = vi.spyOn(toastStore, 'success');
    vi.mocked(undoLibraryOperation).mockResolvedValue({
      dry_run: false,
      n_media: 1,
      samples: [],
      op_id: 'op-1',
      job_id: null,
      sentence: 'Face removed (served).',
    });
    const doc = await open();
    vi.mocked(drawFace).mockResolvedValue(drawn({ sentence: 'Added to Ana (served).' }));
    (doc.querySelectorAll('[name=drawn-person]')[0] as HTMLInputElement).click();
    flushSync();
    press(doc, 'draw-save');
    await vi.waitFor(() => expect(push).toHaveBeenCalled());
    const toast = push.mock.calls[0]![0];
    expect(toast.text).toBe('Added to Ana (served).');
    toast.action!.run();
    await vi.waitFor(() =>
      expect(success).toHaveBeenCalledWith('Face removed (served).'),
    );
  });

  it('shows the served refusal and keeps the dialog open', async () => {
    const onsaved = vi.fn();
    const doc = await open(onsaved);
    vi.mocked(drawFace).mockRejectedValue(
      new Error('The box must lie inside the photo.'),
    );
    (doc.querySelectorAll('[name=drawn-person]')[0] as HTMLInputElement).click();
    flushSync();
    press(doc, 'draw-save');
    await vi.waitFor(() =>
      expect(doc.querySelector('[data-testid=draw-error]')).not.toBeNull(),
    );
    expect(doc.querySelector('[data-testid=draw-error]')!.textContent).toContain(
      'The box must lie inside the photo.',
    );
    expect(onsaved).not.toHaveBeenCalled();
  });
});

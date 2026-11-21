import { beforeEach, describe, expect, it, vi } from 'vitest';

const asked = vi.hoisted(() => [] as string[]);
const answers = vi.hoisted(() => ({}) as Record<string, unknown>);
vi.mock('$lib/api_library', () => ({
  getByContent: vi.fn(async (prefix: string, imageId: string) => {
    asked.push(prefix);
    const a = answers[prefix];
    if (a instanceof Error) throw a;
    return a ?? { image_id: imageId, present: false };
  }),
}));

import { libraryOfImage, showInLibraryHref, showObjectsHref } from './libraryLinks';
import { testProject } from '$lib/test/fixtures/projects';

const lib = (slug: string) => ({ ...testProject({ slug }), kind: 'library' });

beforeEach(() => {
  asked.length = 0;
  for (const k of Object.keys(answers)) delete answers[k];
});

describe('libraryOfImage', () => {
  it('asks only libraries and returns the first that holds the photo', async () => {
    answers['/curation/projects/b'] = { image_id: 'lib-img', present: true };
    const found = await libraryOfImage(
      'img1',
      [testProject({ slug: 'ws' }), lib('a'), lib('b'), lib('c')],
      new AbortController().signal,
    );
    expect(found).toEqual({ slug: 'b', imageId: 'lib-img' });
    expect(asked).toEqual(['/curation/projects/a', '/curation/projects/b']);
  });

  it('is null when no library holds it, and skips a library that cannot answer', async () => {
    answers['/curation/projects/a'] = new Error('503');
    const found = await libraryOfImage(
      'img1',
      [lib('a'), lib('b')],
      new AbortController().signal,
    );
    expect(found).toBeNull();
    expect(asked).toHaveLength(2);
  });

  it('asks no one when there is no library', async () => {
    expect(
      await libraryOfImage(
        'img1',
        [testProject({ slug: 'ws' })],
        new AbortController().signal,
      ),
    ).toBeNull();
    expect(asked).toEqual([]);
  });
});

describe('links', () => {
  it('opens the photo in the library viewer of that project', () => {
    expect(showInLibraryHref('holiday', 'p 1')).toBe('/p/holiday/library/photo/p%201');
  });

  it('opens the same project workspace on the photo, detections view, image scope', () => {
    const href = showObjectsHref('holiday', 'p1');
    expect(href.startsWith('/p/holiday/workspace?')).toBe(true);
    const q = new URLSearchParams(href.split('?')[1]);
    expect(q.get('view')).toBe('detections');
    expect(q.get('scope')).toBe('image:p1');
  });
});

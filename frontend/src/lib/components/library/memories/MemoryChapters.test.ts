import { describe, expect, it, vi } from 'vitest';
import type { Memory } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import { momentTile } from '$lib/test/fixtures/libraryWire';
import MemoryChapters from './MemoryChapters.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

describe('MemoryChapters', () => {
  it('shows each reason as a label over its value, so a narrow column keeps the value readable', () => {
    const el = mountUi(MemoryChapters, {
      memory: {
        chapters: [],
        meanings: [],
        why: [],
        about: [],
        reasons: [{ label: 'Why', value: 'Made from an event: a busy day' }],
      } as unknown as Memory,
    });
    const list = el.querySelector('[data-testid="memory-reasons"]')!;
    expect(list.className).not.toContain('grid-cols');
    const pair = list.querySelector('dt')!.parentElement!;
    expect(pair.querySelector('dt')!.textContent).toBe('Why');
    expect(pair.querySelector('dd')!.textContent).toBe('Made from an event: a busy day');
  });

  it('heads a chapter named like the memory "Photos", so the title is not printed again', () => {
    const el = mountUi(MemoryChapters, {
      memory: {
        title: 'New York City, United States, November 2023',
        chapters: [
          {
            idx: 0,
            title: 'New York City, United States, November 2023',
            caption: null,
            photos: [],
          },
          { idx: 1, title: 'Central Park', caption: null, photos: [] },
        ],
        meanings: [],
        why: [],
        about: [],
        reasons: [],
      } as unknown as Memory,
    });
    const text = el.textContent ?? '';
    expect(text).not.toContain('New York City');
    expect(text).toContain('Photos');
    expect(text).toContain('Central Park');
  });

  it("shows the frame and the time of a video's highlight and opens the video there, and a photo as before", () => {
    const moment = {
      t_s: 71,
      time_words: '1:11',
      start_s: 71,
      end_s: 79,
      why: 'highlight' as const,
      why_words: 'The best part of the video.',
      frame: {
        sheet_url: '/curation/projects/holiday/library/videos/v1/storyboard/0.jpg',
        x: 0,
        y: 0,
        w: 160,
        h: 90,
        sheet_w: 1600,
        sheet_h: 900,
      },
    };
    const el = mountUi(MemoryChapters, {
      memory: {
        title: 'Lisbon',
        chapters: [
          {
            idx: 0,
            title: 'Arrival',
            caption: null,
            photos: [
              { ...momentTile('v1', { media_kind: 'video', moment }), role: 'member' },
              { ...momentTile('p1'), role: 'member' },
            ],
          },
        ],
        meanings: [],
        why: [],
        about: [],
        reasons: [],
      } as unknown as Memory,
    });
    const [video, photo] = [
      ...el.querySelectorAll<HTMLAnchorElement>('[data-testid="chapter-photo"]'),
    ];
    expect(new URL(video!.getAttribute('href')!, 'http://x').searchParams.get('t')).toBe(
      '71',
    );
    expect(video!.querySelector('img')).toBeNull();
    expect(
      video!.querySelector('[data-testid="frame-tile"] > span')!.getAttribute('style'),
    ).toContain('/videos/v1/storyboard/0.jpg');
    expect(video!.querySelector('[data-testid="tile-moment"]')!.textContent).toContain(
      '1:11',
    );
    expect(photo!.getAttribute('href')).not.toContain('t=');
    expect(photo!.querySelector('img')!.getAttribute('src')).toContain('/t/p1');
    expect(photo!.querySelector('[data-testid="tile-moment"]')).toBeNull();
  });

  it('draws the served blur on a chapter photo, and covers one whose boxes are pending', () => {
    const photo = (id: string, over: object) => ({
      ...momentTile(id),
      role: 'member',
      redact: [],
      redact_pending: false,
      ...over,
    });
    const el = mountUi(MemoryChapters, {
      memory: {
        chapters: [
          {
            idx: 0,
            title: 'Day',
            caption: null,
            photos: [
              photo('a', {
                redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] }],
              }),
              photo('b', { redact_pending: true }),
            ],
          },
        ],
        meanings: [],
        why: [],
        about: [],
        reasons: [],
      } as unknown as Memory,
    });
    const tiles = [...el.querySelectorAll('[data-testid="chapter-photo"]')];
    expect(tiles[0]!.querySelector('[data-testid="redact-box"]')).not.toBeNull();
    expect(tiles[1]!.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
  });
});

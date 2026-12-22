import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_librarySend', () => ({ postSendToProject: vi.fn() }));
vi.mock('$lib/jobs/followJob', () => ({ followJob: vi.fn() }));
import { postSendToProject } from '$lib/api_librarySend';
import { followJob } from '$lib/jobs/followJob';
import {
  combinedStatus,
  sendParts,
  sentWords,
  sumAnswers,
} from '$lib/library/sendToProject';

const part = (n: string) => ({ image_ids: [n], filter: null, buckets: null });
const answer = (over: Record<string, unknown> = {}) => ({
  dry_run: true,
  n_photos: 2,
  n_items: 3,
  n_video_stills: 0,
  n_still_boxes: 0,
  classes: [{ class_name: 'dog', display_name: 'Dog', count: 2 }],
  n_left_out_by_rules: 0,
  n_left_out_trashed: 0,
  job_id: null,
  ...over,
});

afterEach(() => {
  vi.mocked(postSendToProject).mockReset();
  vi.mocked(followJob).mockReset();
});

describe('sumAnswers', () => {
  it('adds the dry runs of every part of a selection, class by class', () => {
    const total = sumAnswers([
      answer(),
      answer({
        n_photos: 5,
        n_items: 1,
        n_left_out_by_rules: 2,
        classes: [
          { class_name: 'dog', count: 1 },
          { class_name: 'cat', count: 4 },
        ],
      }),
    ] as never);
    expect(total.photos).toBe(7);
    expect(total.items).toBe(4);
    expect(total.left).toBe(2);
    expect(total.classes).toEqual([
      { class_name: 'dog', count: 3 },
      { class_name: 'cat', count: 4 },
    ]);
  });
});

describe('sumAnswers, photos left out of the trash', () => {
  it('adds the served trashed counts of every part, apart from the rules count', () => {
    const total = sumAnswers([
      answer({ n_left_out_trashed: 3 }),
      answer({ n_left_out_trashed: 1, n_left_out_by_rules: 2 }),
      answer(),
    ] as never);
    expect(total.trashed).toBe(4);
    expect(total.left).toBe(2);
  });
});

describe('sumAnswers, videos', () => {
  it('adds the served kept stills and their boxes of every part', () => {
    const total = sumAnswers([
      answer({ n_video_stills: 3, n_still_boxes: 7 }),
      answer({ n_video_stills: 2, n_still_boxes: 1 }),
      answer(),
    ] as never);
    expect(total.stills).toBe(5);
    expect(total.stillBoxes).toBe(8);
  });
});

describe('sentWords', () => {
  it('names photos, video stills and objects as served, leaving out what is zero or off', () => {
    expect(sentWords(3, 2, 7)).toBe('3 photos, 2 video stills and 7 objects');
    expect(sentWords(1, 1, null)).toBe('1 photo and 1 video still');
    expect(sentWords(0, 4, 9)).toBe('4 video stills and 9 objects');
    expect(sentWords(5, 0, null)).toBe('5 photos');
    expect(sentWords(2, 0, 0)).toBe('2 photos and 0 objects');
  });
});

describe('combinedStatus', () => {
  it('is running while any part runs, then queued, else the first status', () => {
    expect(combinedStatus(['queued', 'running'])).toBe('running');
    expect(combinedStatus(['completed', 'queued'])).toBe('queued');
    expect(combinedStatus(['completed', 'failed'])).toBe('completed');
    expect(combinedStatus([])).toBe('queued');
  });
});

describe('sendParts', () => {
  const job = (result: object, status = 'completed') =>
    ({ status, result, error_message: null }) as never;

  it('starts the copy of every part and adds up what the jobs copied', async () => {
    vi.mocked(postSendToProject)
      .mockResolvedValueOnce(answer({ dry_run: false, job_id: 'j1' }))
      .mockResolvedValueOnce(answer({ dry_run: false, job_id: 'j2' }));
    vi.mocked(followJob)
      .mockResolvedValueOnce(
        job({
          n_photos_copied: 2,
          n_photos_failed: 1,
          n_items_copied: 3,
          n_classes_copied: 1,
          n_left_out_by_rules: 0,
          n_video_stills_copied: 4,
          n_still_items_copied: 6,
          n_video_stills_failed: 1,
        }),
      )
      .mockResolvedValueOnce(
        job({
          n_photos_copied: 5,
          n_photos_failed: 2,
          n_items_copied: 1,
          n_classes_copied: 2,
          n_left_out_by_rules: 1,
          n_video_stills_copied: 1,
          n_still_items_copied: 3,
          n_video_stills_failed: 0,
        }),
      );
    const sent = await sendParts([part('a'), part('b')], { slug: 'cars' }, true, vi.fn());
    expect(sent).toEqual({
      ok: true,
      slug: 'cars',
      total: {
        n_photos_copied: 7,
        n_photos_failed: 3,
        n_items_copied: 4,
        n_classes_copied: 2,
        n_left_out_by_rules: 1,
        n_video_stills_copied: 5,
        n_still_items_copied: 9,
        n_video_stills_failed: 1,
      },
    });
    const bodies = vi.mocked(postSendToProject).mock.calls.map((c) => c[0]);
    expect(bodies.every((b) => b.dry_run === false && b.include_items === true)).toBe(
      true,
    );
  });

  it('a new project is made by the first request and the rest add to it', async () => {
    vi.mocked(postSendToProject).mockResolvedValue(
      answer({ dry_run: false, job_id: 'j' }),
    );
    vi.mocked(followJob).mockResolvedValue(job({}));
    const target = { new: { slug: 'street-signs', display_name: 'Street signs' } };
    const sent = await sendParts([part('a'), part('b')], target, false, vi.fn());
    expect(sent.ok && sent.slug).toBe('street-signs');
    const targets = vi.mocked(postSendToProject).mock.calls.map((c) => c[0].target);
    expect(targets).toEqual([target, { slug: 'street-signs' }]);
  });

  it('says what the first failed job says when a copy fails', async () => {
    vi.mocked(postSendToProject).mockResolvedValue(
      answer({ dry_run: false, job_id: 'j' }),
    );
    vi.mocked(followJob).mockResolvedValue({
      status: 'failed',
      result: null,
      error_message: 'The target project ran out of room.',
    } as never);
    const sent = await sendParts([part('a'), part('b')], { slug: 'cars' }, true, vi.fn());
    expect(sent).toEqual({ ok: false, message: 'The target project ran out of room.' });
    expect(followJob).toHaveBeenCalledTimes(2);
  });

  it('follows every job together and reports one combined status', async () => {
    vi.mocked(postSendToProject)
      .mockResolvedValueOnce(answer({ dry_run: false, job_id: 'j1' }))
      .mockResolvedValueOnce(answer({ dry_run: false, job_id: 'j2' }));
    vi.mocked(followJob).mockImplementation(async (id, opts) => {
      opts?.onUpdate?.({ status: id === 'j1' ? 'running' : 'queued' } as never);
      return job({});
    });
    const seen: string[] = [];
    await sendParts([part('a'), part('b')], { slug: 'cars' }, true, (s) => seen.push(s));
    expect(seen).toEqual(['running', 'running']);
    expect(vi.mocked(postSendToProject)).toHaveBeenCalledTimes(2);
  });

  it('shows the served reason when the server refuses to start', async () => {
    vi.mocked(postSendToProject).mockRejectedValue(
      new Error('That project is archived.'),
    );
    const sent = await sendParts([part('a')], { slug: 'cars' }, true, vi.fn());
    expect(sent).toEqual({ ok: false, message: 'That project is archived.' });
  });
});

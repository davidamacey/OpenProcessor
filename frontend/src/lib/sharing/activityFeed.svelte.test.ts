import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({
  getShareActivity: vi.fn(),
  postShareActivity: vi.fn(),
  deleteShareActivity: vi.fn(),
}));
import {
  deleteShareActivity,
  getShareActivity,
  postShareActivity,
} from '$lib/api_sharing';
import { ActivityFeed, describeActivity } from './activityFeed.svelte';

const item = (over: Record<string, unknown> = {}) => ({
  activity_id: 'a1',
  kind: 'comment',
  author: { kind: 'user', name: 'Sam' },
  body: 'What a day!',
  image_id: null,
  thumbnail_url: null,
  n_photos: null,
  created_at: '2026-12-01T09:30:00Z',
  can_delete: true,
  ...over,
});
const page = (items: unknown[], over: Record<string, unknown> = {}) => ({
  items,
  next_cursor: null,
  comments_enabled: true,
  ...over,
});

afterEach(() => {
  for (const f of [getShareActivity, postShareActivity, deleteShareActivity])
    vi.mocked(f).mockReset();
});

describe('ActivityFeed', () => {
  it('reads the first page, then the next one after the served cursor', async () => {
    vi.mocked(getShareActivity)
      .mockResolvedValueOnce(page([item()], { next_cursor: 'c1' }) as never)
      .mockResolvedValueOnce(page([item({ activity_id: 'a2' })]) as never);
    const feed = new ActivityFeed('s1');
    await feed.load();
    expect(feed.status).toBe('ready');
    expect(feed.hasMore).toBe(true);
    await feed.more();
    expect(getShareActivity).toHaveBeenLastCalledWith('s1', 'c1');
    expect(feed.items.map((i) => i.activity_id)).toEqual(['a1', 'a2']);
    expect(feed.hasMore).toBe(false);
  });

  it('keeps the failure of a later page for the foot of the list, and a retry reads it', async () => {
    vi.mocked(getShareActivity)
      .mockResolvedValueOnce(page([item()], { next_cursor: 'c1' }) as never)
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValueOnce(page([item({ activity_id: 'a2' })]) as never);
    const feed = new ActivityFeed('s1');
    await feed.load();
    await feed.more();
    expect(feed.moreError).toBeInstanceOf(Error);
    expect(feed.status).toBe('ready');
    expect(feed.items).toHaveLength(1);
    await feed.more();
    expect(feed.moreError).toBeNull();
    expect(feed.items.map((i) => i.activity_id)).toEqual(['a1', 'a2']);
  });

  it('keeps the failure of a read and says so', async () => {
    vi.mocked(getShareActivity).mockRejectedValue(new Error('down'));
    const feed = new ActivityFeed('s1');
    await feed.load();
    expect(feed.status).toBe('failed');
    expect(feed.error).toBeInstanceOf(Error);
  });

  it('posts a comment for the album or one photo, then reads the feed again in the served order', async () => {
    vi.mocked(getShareActivity).mockResolvedValue(page([item()]) as never);
    vi.mocked(postShareActivity).mockResolvedValue(item({ activity_id: 'a9' }) as never);
    const feed = new ActivityFeed('s1');
    await feed.load();
    await feed.comment('Nice', 'p1');
    expect(postShareActivity).toHaveBeenCalledWith('s1', {
      body: 'Nice',
      image_id: 'p1',
    });
    await feed.comment('Hello', null);
    expect(postShareActivity).toHaveBeenLastCalledWith('s1', {
      body: 'Hello',
      image_id: null,
    });
    expect(getShareActivity).toHaveBeenCalledTimes(3);
  });

  it('likes a photo once and takes the like back with the id the server gave', async () => {
    vi.mocked(getShareActivity).mockResolvedValue(page([]) as never);
    vi.mocked(postShareActivity).mockResolvedValue(
      item({ kind: 'like', activity_id: 'l1', image_id: 'p1', body: null }) as never,
    );
    vi.mocked(deleteShareActivity).mockResolvedValue(undefined);
    const feed = new ActivityFeed('s1');
    await feed.load();
    await feed.toggleLike('p1');
    expect(postShareActivity).toHaveBeenCalledWith('s1', { image_id: 'p1' });
    expect(feed.liked('p1')).toBe(true);
    await feed.toggleLike('p1');
    expect(deleteShareActivity).toHaveBeenCalledWith('s1', 'l1');
    expect(feed.liked('p1')).toBe(false);
  });

  it('deletes an item and drops it from the list', async () => {
    vi.mocked(getShareActivity).mockResolvedValue(
      page([item(), item({ activity_id: 'a2' })]) as never,
    );
    vi.mocked(deleteShareActivity).mockResolvedValue(undefined);
    const feed = new ActivityFeed('s1');
    await feed.load();
    await feed.remove('a1');
    expect(feed.items.map((i) => i.activity_id)).toEqual(['a2']);
  });

  it('lists the items and counts the likes of one photo', async () => {
    vi.mocked(getShareActivity).mockResolvedValue(
      page([
        item({ image_id: 'p1' }),
        item({ kind: 'like', activity_id: 'l1', image_id: 'p1', body: null }),
        item({ kind: 'like', activity_id: 'l2', image_id: 'p2', body: null }),
      ]) as never,
    );
    const feed = new ActivityFeed('s1');
    await feed.load();
    expect(feed.forPhoto('p1').map((i) => i.activity_id)).toEqual(['a1', 'l1']);
    expect(feed.likeCount('p1')).toBe(1);
  });
});

describe('describeActivity', () => {
  it('words a like and a batch of added photos; a comment is its own text', () => {
    expect(describeActivity(item({ kind: 'like', body: null }) as never)).toBe(
      'Sam liked this photo',
    );
    expect(
      describeActivity(item({ kind: 'photos_added', n_photos: 3, body: null }) as never),
    ).toBe('Sam added 3 photos');
    expect(
      describeActivity(item({ kind: 'photos_added', n_photos: 1, body: null }) as never),
    ).toBe('Sam added 1 photo');
    expect(describeActivity(item() as never)).toBe('What a day!');
  });
});

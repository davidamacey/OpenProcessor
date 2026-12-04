import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({
  getShareActivity: vi.fn(),
  postShareActivity: vi.fn(),
  deleteShareActivity: vi.fn(),
}));
import { getShareActivity, postShareActivity } from '$lib/api_sharing';
import { ActivityFeed } from '$lib/sharing/activityFeed.svelte';
import { activityItem } from '$lib/test/fixtures/sharingRecipient';
import { mountUi } from '$lib/test/mountUi';
import ActivityPanel from './ActivityPanel.svelte';

afterEach(() => {
  vi.mocked(getShareActivity).mockReset();
  vi.mocked(postShareActivity).mockReset();
});

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid=${id}]`);

async function open(items: ReturnType<typeof activityItem>[], over = {}, props = {}) {
  vi.mocked(getShareActivity).mockResolvedValue({
    items,
    next_cursor: null,
    comments_enabled: true,
    comments_off_sentence: null,
    comment_max_length: 2000,
    ...over,
  });
  const feed = new ActivityFeed('s1');
  await feed.load();
  mountUi(ActivityPanel, { feed, canComment: true, ...props });
  return feed;
}

describe('ActivityPanel', () => {
  it('draws a comment as text, never as markup', async () => {
    const hostile = '<img src=x onerror="window.__owned=1"><b>bold</b>';
    await open([
      activityItem({ body: hostile, author: { kind: 'guest', name: '<i>Mallory</i>' } }),
    ]);
    const item = q('activity-item')!;
    expect(item.textContent).toContain(hostile);
    expect(item.textContent).toContain('<i>Mallory</i>');
    expect(item.querySelector('img, b, i')).toBeNull();
  });

  it('offers delete only where the served flag allows it, and asks once', async () => {
    await open([
      activityItem({ activity_id: 'a1', can_delete: true }),
      activityItem({ activity_id: 'a2', can_delete: false }),
    ]);
    expect(document.querySelectorAll('[data-testid=activity-delete]').length).toBe(1);
    q('activity-delete')!.click();
    await vi.waitFor(() => expect(q('activity-delete-confirm')).not.toBeNull());
  });

  it('says comments are off and offers no field when the album turned them off', async () => {
    await open([], { comments_enabled: false });
    expect(q('comments-off')).not.toBeNull();
    expect(q('comment-text')).toBeNull();
  });

  it('offers no comment field to a person whose served flag forbids it', async () => {
    await open([], {}, { canComment: false });
    expect(q('comment-text')).toBeNull();
  });

  it('sends a comment on one photo with that photo id and keeps the text when refused', async () => {
    const feed = await open([activityItem()], {}, { imageId: 'p1' });
    vi.mocked(postShareActivity).mockRejectedValue(new Error('Comments are too long.'));
    const text = q('comment-text') as HTMLTextAreaElement;
    text.value = 'Lovely';
    text.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    (q('comment-send') as HTMLButtonElement).click();
    await vi.waitFor(() => expect(q('comment-error')).not.toBeNull());
    expect(postShareActivity).toHaveBeenCalledWith('s1', {
      body: 'Lovely',
      image_id: 'p1',
    });
    expect((q('comment-text') as HTMLTextAreaElement).value).toBe('Lovely');
    expect(feed.status).toBe('ready');
  });
});

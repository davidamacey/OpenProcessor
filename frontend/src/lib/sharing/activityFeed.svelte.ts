/**
 * The activity of one shared album (comments, likes, photos added), read from the server and
 * written back through it. One feed serves the album's panel and the viewer's panel of each
 * photo, so a photo opened costs no read. After a write the feed is read again, so the order
 * and the permissions (`can_delete`) are always the server's.
 */
import type { ShareActivityItem } from '$contracts/ts/libraryWire';
import {
  deleteShareActivity,
  getShareActivity,
  postShareActivity,
} from '$lib/api_sharing';
import { plural } from '$lib/format/plural';

/** What one line of the activity says: a comment is its own text. */
export function describeActivity(item: ShareActivityItem): string {
  const who = item.author.name;
  if (item.kind === 'like') return `${who} liked this photo`;
  if (item.kind === 'photos_added')
    return `${who} added ${plural(item.n_photos ?? 0, 'photo')}`;
  return item.body ?? '';
}

export class ActivityFeed {
  items = $state.raw<ShareActivityItem[]>([]);
  commentsEnabled = $state(true);
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  moreBusy = $state(false);
  moreError = $state<unknown>(null);
  #cursor = $state<string | null>(null);
  #likes = $state.raw<Record<string, string>>({});
  readonly shareId: string;

  constructor(shareId: string) {
    this.shareId = shareId;
  }

  get hasMore(): boolean {
    return this.#cursor !== null;
  }

  async load(): Promise<void> {
    try {
      const got = await getShareActivity(this.shareId, null);
      this.items = got.items;
      this.#cursor = got.next_cursor;
      this.commentsEnabled = got.comments_enabled;
      this.status = 'ready';
      this.error = null;
    } catch (e) {
      this.error = e;
      this.status = 'failed';
    }
  }

  /** Reads the next page and appends it; a failure is kept in `moreError` for the list's foot. */
  async more(): Promise<void> {
    if (this.#cursor === null || this.moreBusy) return;
    this.moreBusy = true;
    this.moreError = null;
    try {
      const got = await getShareActivity(this.shareId, this.#cursor);
      this.items = [...this.items, ...got.items];
      this.#cursor = got.next_cursor;
    } catch (e) {
      this.moreError = e;
    } finally {
      this.moreBusy = false;
    }
  }

  /** A comment on the album (`imageId` null) or on one photo. Throws the served refusal. */
  async comment(body: string, imageId: string | null): Promise<void> {
    await postShareActivity(this.shareId, { body, image_id: imageId });
    await this.load();
  }

  liked(imageId: string): boolean {
    return imageId in this.#likes;
  }

  /** Likes the photo, or takes this session's like back. */
  async toggleLike(imageId: string): Promise<void> {
    const mine = this.#likes[imageId];
    if (mine !== undefined) {
      await deleteShareActivity(this.shareId, mine);
      const { [imageId]: _gone, ...rest } = this.#likes;
      this.#likes = rest;
    } else {
      const made = await postShareActivity(this.shareId, { image_id: imageId });
      if (made.activity_id) this.#likes = { ...this.#likes, [imageId]: made.activity_id };
    }
    await this.load();
  }

  async remove(activityId: string): Promise<void> {
    await deleteShareActivity(this.shareId, activityId);
    this.items = this.items.filter((i) => i.activity_id !== activityId);
  }

  forPhoto(imageId: string): ShareActivityItem[] {
    return this.items.filter((i) => i.image_id === imageId);
  }

  likeCount(imageId: string): number {
    return this.items.filter((i) => i.kind === 'like' && i.image_id === imageId).length;
  }
}

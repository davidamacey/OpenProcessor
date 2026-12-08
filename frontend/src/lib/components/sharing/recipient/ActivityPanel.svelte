<script lang="ts">
  /**
   * The activity of an album, or of one photo when `imageId` is given: comments (with their
   * author, as text), likes and photos added, each with its time, and a delete where the served
   * `can_delete` allows it. Comments are written here when the album's served flags let this
   * person comment and comments are on; otherwise the panel says they are off. A like is a
   * button on the photo's own panel.
   */
  import Button from '$components/ui/Button.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { describeActivity, type ActivityFeed } from '$lib/sharing/activityFeed.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import CommentComposer from './CommentComposer.svelte';

  interface Props {
    feed: ActivityFeed;
    /** The photo this panel is about; null is the whole album. */
    imageId?: string | null;
    /** The album's served `can_comment`. */
    canComment: boolean;
  }
  let { feed, imageId = null, canComment }: Props = $props();

  const items = $derived(imageId ? feed.forPhoto(imageId) : feed.items);
  let confirming = $state<string | null>(null);
  let busy = $state(false);

  async function remove(activityId: string): Promise<void> {
    busy = true;
    try {
      await feed.remove(activityId);
      confirming = null;
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  async function like(): Promise<void> {
    if (!imageId) return;
    try {
      await feed.toggleLike(imageId);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }
</script>

<section class="flex flex-col gap-3" aria-label="Activity" data-testid="activity-panel">
  {#if imageId && canComment}
    <div class="flex items-center gap-2">
      <Button
        size="sm"
        icon="favourite"
        aria-pressed={feed.liked(imageId)}
        onclick={() => void like()}
        data-testid="like-photo"
      >
        {feed.liked(imageId) ? 'Liked' : 'Like'}
      </Button>
      <span class="text-meta text-fg-2 tabular-nums" data-testid="like-count">
        {plural(feed.likeCount(imageId), 'like')}
      </span>
    </div>
  {/if}

  {#if feed.status === 'loading'}
    <Skeleton lines={3} />
  {:else if feed.status === 'failed'}
    <ErrorState
      title="The activity did not load"
      error={feed.error}
      onretry={() => void feed.load()}
    />
  {:else}
    {#if items.length === 0}
      <p class="text-body text-fg-2" data-testid="activity-empty">Nothing here yet.</p>
    {:else}
      <ul class="flex flex-col gap-3" data-testid="activity-list">
        {#each items as item (item.activity_id ?? `${item.kind}-${item.created_at}`)}
          <li class="flex gap-2" data-testid="activity-item" data-kind={item.kind}>
            {#if item.thumbnail_url && !imageId}
              <img
                src={resolveApiUrl(item.thumbnail_url)}
                alt=""
                class="size-10 shrink-0 rounded-chip bg-surface-2 object-cover"
              />
            {:else}
              <Icon
                name={item.kind === 'like' ? 'favourite' : 'message-circle'}
                size={16}
                class="mt-1 text-fg-3"
              />
            {/if}
            <div class="min-w-0 flex-1">
              <p class="text-meta text-fg-2">
                <span class="font-medium text-fg-1">{item.author.name}</span>
                <span class="tabular-nums"> · {formatInstant(item.created_at)}</span>
              </p>
              <p class="text-body break-words whitespace-pre-wrap text-fg-1">
                {item.kind === 'comment' ? item.body : describeActivity(item)}
              </p>
            </div>
            {#if item.can_delete && item.activity_id}
              {#if confirming === item.activity_id}
                <div class="flex shrink-0 items-start gap-1">
                  <Button
                    size="sm"
                    variant="danger"
                    loading={busy}
                    onclick={() => void remove(item.activity_id!)}
                    data-testid="activity-delete-confirm"
                  >
                    Delete
                  </Button>
                  <Button size="sm" variant="ghost" onclick={() => (confirming = null)}>
                    Keep
                  </Button>
                </div>
              {:else}
                <Button
                  size="sm"
                  variant="ghost"
                  icon="trash"
                  aria-label="Delete this {item.kind === 'comment' ? 'comment' : 'item'}"
                  onclick={() => (confirming = item.activity_id)}
                  data-testid="activity-delete"
                />
              {/if}
            {/if}
          </li>
        {/each}
      </ul>
    {/if}
    {#if !imageId && feed.hasMore}
      <InfiniteFooter
        compact
        shown={feed.items.length}
        total={0}
        capped={false}
        unknown
        noun="activity"
        loading={feed.moreBusy}
        error={feed.moreError}
        testid="activity-more"
        onmore={() => feed.more()}
      />
    {/if}
    {#if canComment && feed.commentsEnabled}
      <CommentComposer
        label={imageId ? 'Comment on this photo' : 'Comment on this album'}
        onsend={(body) => feed.comment(body, imageId)}
      />
    {:else if !feed.commentsEnabled}
      <p class="text-meta text-fg-2" data-testid="comments-off">
        Comments are off for this album.
      </p>
    {/if}
  {/if}
</section>

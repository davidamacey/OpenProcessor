<script lang="ts">
  /**
   * The two review queues of a loop. Verify shows each label the loop wrote with its class (Accept,
   * Correct, Reject, Skip); the blind audit never shows the class: the person names one, says none
   * fits, or skips. Answers go to the server in batches with the `served_at` it gave and the time
   * the person was actually looking (the clock stops while the tab is hidden).
   */
  import { onMount } from 'svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Kbd from '$components/ui/Kbd.svelte';
  import { AssistLoopReviewController } from '$lib/assistLoop/assistLoopReview.svelte';
  import { getThumbUrl } from '$lib/api_cropRead';
  import { formatCount } from '$lib/format/count';
  import type { AssistLoopController } from '$lib/assistLoop/assistLoopController.svelte';
  import type { ReviewQueue } from '$lib/types_assistLoop';

  interface Props {
    ctl: AssistLoopController;
    loopId: string;
    onclose: () => void;
    /** Replaced in tests. */
    makeReview?: (loopId: string, queue: ReviewQueue) => AssistLoopReviewController;
  }

  let {
    ctl,
    loopId,
    onclose,
    makeReview = (id, q) => new AssistLoopReviewController(id, q),
  }: Props = $props();

  const QUEUES: { id: ReviewQueue; label: string }[] = [
    { id: 'verify', label: 'Verify labels' },
    { id: 'blind_audit', label: 'Blind audit' },
  ];

  let review = $state<AssistLoopReviewController | null>(null);
  let picking = $state(false);
  let pickedClass = $state('');

  async function open(next: ReviewQueue) {
    await review?.flush();
    review?.dispose();
    picking = false;
    review = makeReview(loopId, next);
    await review.load();
  }

  async function close() {
    await review?.flush();
    review?.dispose();
    await ctl.loadReviewState();
    onclose();
  }

  onMount(() => {
    void open('verify');
    const onVisible = () => review?.setVisible(document.visibilityState === 'visible');
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      document.removeEventListener('visibilitychange', onVisible);
      void review?.flush();
      review?.dispose();
    };
  });

  function answer(decision: 'accept' | 'reject' | 'skip') {
    picking = false;
    review?.decide(decision);
  }

  function startCorrect() {
    pickedClass = '';
    picking = true;
  }

  function applyCorrect() {
    if (!pickedClass) return;
    review?.decide('correct', pickedClass);
    picking = false;
  }

  function onKey(e: KeyboardEvent) {
    const t = e.target as HTMLElement | null;
    if (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName)) return;
    if (e.ctrlKey || e.metaKey || e.altKey || !review?.current) return;
    if (e.key === 'Escape' && picking) picking = false;
    else if (e.key === 'a' && queue === 'verify') answer('accept');
    else if (e.key === 'c') startCorrect();
    else if (e.key === 'r') answer('reject');
    else if (e.key === 's') answer('skip');
    else return;
    e.preventDefault();
  }

  /** Keys act while focus is inside the section: a listener on it, never on the window. */
  function keys(node: HTMLElement) {
    node.addEventListener('keydown', onKey);
    return { destroy: () => node.removeEventListener('keydown', onKey) };
  }

  const queue = $derived(review?.queue ?? 'verify');
  const item = $derived(review?.current ?? null);
  const left = $derived(review?.pending ? review.pending[queue] : null);
</script>

<!-- Keys act while focus is inside this section: no new global keydown binding. -->
<section
  class="flex flex-col gap-3 text-meta"
  data-testid="loop-review"
  data-queue={queue}
  aria-label="Review the loop's labels"
  use:keys
>
  <div class="flex flex-wrap items-center gap-2">
    <div role="tablist" aria-label="Review queue" class="flex gap-1">
      {#each QUEUES as q (q.id)}
        <button
          type="button"
          role="tab"
          class="btn btn-sm"
          class:btn-primary={queue === q.id}
          aria-selected={queue === q.id}
          data-testid="review-tab-{q.id}"
          onclick={() => void open(q.id)}
        >
          {q.label}
          {#if ctl.reviewPending}
            <span class="tabular-nums">({formatCount(ctl.reviewPending[q.id])})</span>
          {/if}
        </button>
      {/each}
    </div>
    <button
      type="button"
      class="btn btn-sm ml-auto"
      data-testid="review-close"
      onclick={() => void close()}
    >
      Close the review
    </button>
  </div>

  <p class="text-fg-2" data-testid="review-hint">
    {#if queue === 'verify'}
      Each label below was written by the loop. Accept it, name another class, say no
      class fits, or skip.
    {:else}
      A blind check: the loop's class is not shown. Name the class you see, say none fits,
      or skip.
    {/if}
  </p>

  {#if review?.error}
    <p class="text-danger-text" role="alert" data-testid="review-error">{review.error}</p>
  {/if}

  {#if review?.loading && !item}
    <p class="text-fg-2" role="status">Loading</p>
  {:else if item && review}
    <div class="flex flex-col gap-3 sm:flex-row" data-testid="review-card">
      {#if item.thumbnail_url}
        <img
          src={getThumbUrl(item.thumbnail_url, 1024)}
          alt="Crop {item.crop_id}"
          width="384"
          height="384"
          class="h-96 w-96 max-w-full shrink-0 rounded bg-surface-2 object-contain"
        />
      {:else}
        <p
          class="flex h-96 w-96 max-w-full shrink-0 items-center justify-center rounded bg-surface-2 text-fg-2"
        >
          This crop is gone.
        </p>
      {/if}
      <div class="flex min-w-0 flex-col gap-2">
        {#if review.showsClass && item.proposed_class_name}
          <p class="text-body text-fg-1" data-testid="review-proposed">
            Proposed class: <strong>{item.proposed_class_name}</strong>
            {#if item.source}
              <span class="text-fg-3">
                ({item.source === 'direct'
                  ? "the VLM's own answer"
                  : 'written onto the cluster'})
              </span>
            {/if}
          </p>
        {/if}
        <div class="flex flex-wrap gap-2">
          {#if queue === 'verify'}
            <button
              type="button"
              class="btn btn-sm btn-primary"
              data-testid="review-accept"
              onclick={() => answer('accept')}
            >
              <Icon name="check" size={14} /> Accept <Kbd combo="a" />
            </button>
          {/if}
          <button
            type="button"
            class="btn btn-sm"
            data-testid="review-correct"
            onclick={startCorrect}
          >
            <Icon name="pencil" size={14} />
            {queue === 'verify' ? 'Correct' : 'Name the class'}
            <Kbd combo="c" />
          </button>
          <button
            type="button"
            class="btn btn-sm"
            data-testid="review-reject"
            onclick={() => answer('reject')}
          >
            <Icon name="ban" size={14} /> No class fits <Kbd combo="r" />
          </button>
          <button
            type="button"
            class="btn btn-sm"
            data-testid="review-skip"
            onclick={() => answer('skip')}
          >
            Skip <Kbd combo="s" />
          </button>
        </div>
        {#if picking}
          <div class="flex flex-wrap items-center gap-2" data-testid="review-picker">
            <label class="text-fg-2" for="review-class">Class</label>
            <select
              id="review-class"
              class="input input-sm"
              bind:value={pickedClass}
              data-testid="review-class-select"
            >
              <option value="" disabled>Choose a class</option>
              {#each review.classNames as name (name)}
                <option value={name}>{name}</option>
              {/each}
            </select>
            <button
              type="button"
              class="btn btn-sm btn-primary"
              disabled={!pickedClass}
              data-testid="review-apply"
              onclick={applyCorrect}
            >
              Apply
            </button>
            <button type="button" class="btn btn-sm" onclick={() => (picking = false)}>
              Cancel
            </button>
          </div>
        {/if}
      </div>
    </div>
  {:else if review?.done}
    <p class="text-body text-fg-1" role="status" data-testid="review-done">
      Nothing more waits in this queue.
    </p>
  {/if}

  {#if review}
    <p class="text-fg-3 tabular-nums" data-testid="review-count">
      {formatCount(review.decidedCount)} answers recorded{#if left !== null}; {formatCount(
          left,
        )}
        waited when the queue was opened{/if}.
    </p>
    {#if review.refusals.length > 0}
      <ul class="text-warn-text" data-testid="review-refusals">
        {#each review.refusals as r (r.itemId)}
          <li>{r.text} <code class="text-fg-3">{r.itemId}</code></li>
        {/each}
      </ul>
    {/if}
  {/if}
</section>

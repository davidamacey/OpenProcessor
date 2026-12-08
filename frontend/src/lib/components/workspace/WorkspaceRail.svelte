<script lang="ts">
  /**
   * The rail: the served review queues with their counts, then the classes
   * with theirs. Both lists are rendered as served, in the served order. A
   * drawer under `lg`.
   */
  import RailClasses from './RailClasses.svelte';
  import { withoutOpenVocab } from '$lib/itemFilter/itemFilterState.svelte';
  import type { WorkspaceController } from '$lib/workspace/workspaceController.svelte';
  import { reviewTabsVocabularyStore } from '$stores/reviewTabsVocabulary.svelte';

  let { ws }: { ws: WorkspaceController } = $props();

  // The counts follow the filter and the scope, not the queue (a queue's count under itself would
  // always be its own).
  const countQuery = $derived.by(() => {
    const { review_tab: _queue, ...rest } = ws.itemQuery(withoutOpenVocab);
    return rest;
  });
  $effect(() => {
    void reviewTabsVocabularyStore.load(countQuery);
  });

  // A queue that cannot fill is not served; one whose rows cannot be read yet is served as
  // unavailable and shows disabled with its reason.
  const queues = $derived(reviewTabsVocabularyStore.list);
  // The served first queue with work: where Review opens with no queue chosen.
  const defaultQueue = $derived(reviewTabsVocabularyStore.defaultTab);
</script>

<aside
  class="{ws.railOpen
    ? 'fixed inset-y-0 left-0 z-50 w-72 max-w-full'
    : 'hidden'} flex-col border-r border-line bg-surface-0 lg:static lg:z-auto lg:flex lg:w-64 lg:shrink-0"
  aria-label="Queues and classes"
  data-testid="workspace-rail"
>
  <div class="flex justify-end p-2 lg:hidden">
    <button type="button" class="btn" onclick={() => ws.toggleRail()}>Close</button>
  </div>
  <section aria-label="Queues" class="border-b border-line pb-2">
    <h2 class="p-3 text-meta font-semibold text-fg-2">Queues</h2>
    <ul>
      {#each queues as q (q.id)}
        {@const reason = reviewTabsVocabularyStore.unavailableReasonFor(q.id)}
        <li>
          <button
            type="button"
            class="flex min-h-9 w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-body {reason
              ? 'cursor-not-allowed text-fg-2 opacity-60'
              : 'hover:bg-surface-1'} {ws.url.queue === q.id && !reason
              ? 'bg-surface-2 text-white'
              : 'text-fg-2'} {q.id === defaultQueue ? 'font-semibold' : ''}"
            data-default-queue={q.id === defaultQueue ? 'true' : undefined}
            aria-current={ws.url.queue === q.id ? 'true' : undefined}
            aria-disabled={reason ? 'true' : undefined}
            aria-describedby={reason ? `queue-${q.id}-reason` : undefined}
            title={reason ?? q.description}
            data-testid="queue-{q.id}"
            onclick={() => {
              if (reason) return;
              ws.setQueue(ws.url.queue === q.id ? null : q.id);
              ws.closeRail();
            }}
          >
            <span class="truncate">{q.label}</span>
            <span class="text-meta text-fg-2 tabular-nums">
              {reviewTabsVocabularyStore.countTextFor(q.id) ?? ''}
            </span>
          </button>
          {#if reason}
            <p
              id="queue-{q.id}-reason"
              class="px-3 pb-1.5 text-meta text-fg-2"
              data-testid="queue-{q.id}-reason"
            >
              {reason}
            </p>
          {/if}
        </li>
      {/each}
    </ul>
  </section>
  <RailClasses {ws} />
</aside>

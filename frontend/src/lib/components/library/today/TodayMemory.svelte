<script lang="ts">
  /**
   * One memory on today's card: its cover, title and the sentence the server gives for why it is
   * shown today, as a link to the memory. Following the link also tells the server it was opened.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import type { TodayMemory } from '$contracts/ts/libraryWire';
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    item: TodayMemory;
    onopen: (memoryId: string) => void;
  }
  let { item, onopen }: Props = $props();
  const memory = $derived(item.memory);
</script>

<a
  href={resolve(
    libraryHref(`/library/memories/${encodeURIComponent(memory.memory_id)}`) as '/',
  )}
  class="group flex min-w-0 items-center gap-3 rounded-card focus-visible:outline-offset-2 touch:min-h-11"
  onclick={() => onopen(memory.memory_id)}
  data-testid="today-memory"
  data-memory-id={memory.memory_id}
>
  <div
    class="flex size-16 shrink-0 items-center justify-center overflow-hidden rounded-card bg-surface-2"
  >
    {#if memory.cover_url}
      <CoveredPicture
        src={memory.cover_url}
        boxes={memory.redact}
        pending={memory.redact_pending}
        class="size-full"
      />
    {:else}
      <Icon name="memories" size={24} class="text-fg-3" />
    {/if}
  </div>
  <div class="min-w-0">
    <p class="truncate text-body font-medium text-fg-1" title={memory.title}>
      {memory.title}
    </p>
    <p class="text-meta text-fg-2" data-testid="today-reason">{item.reason}</p>
  </div>
</a>
